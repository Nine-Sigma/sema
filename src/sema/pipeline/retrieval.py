from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sema.graph.queries import CypherQueries
from sema.log import logger
from sema.models.hierarchy_anchor import HierarchyAnchorConfig
from sema.models.constants import MATCH_TYPE_BOOST
from sema.models.context import SemanticCandidateSet
from sema.pipeline.closure_utils import closure_candidates
from sema.pipeline.dedup_utils import states_name
from sema.pipeline.term_expansion_utils import keep_asked_ancestry
from sema.pipeline.retrieval_utils import (
    _dedup_artifacts,
    _dedup_seeds,
    _expand_ancestry,
    _expand_alias_hit,
    _expand_joins,
    _expand_metrics,
    _expand_physical,
    _expand_property_hit,
    _expand_term_hit,
    _expand_values,
    _normalize_vector_hit,
    mark_properties_defining_question,
    merge_and_rank_candidates,
    read_forms,
    tokenize_query,
)


_VECTOR_INDEX_NAMES: tuple[str, ...] = (
    "entity_embedding_index",
    "property_embedding_index",
    "term_embedding_index",
    "alias_embedding_index",
    "metric_embedding_index",
)


@dataclass(frozen=True)
class RetrievalScope:
    """Layer scope for physical-mapping resolution (M6).

    Constrains ``resolve_physical_mapping`` so a shared entity name resolves to
    one layer's binding. Empty (both None) preserves the unscoped default.
    """

    model_role: str | None = None
    schema_name: str | None = None

    def is_active(self) -> bool:
        return self.model_role is not None or self.schema_name is not None


class RetrievalEngine:
    """Hybrid retrieval: vector + lexical + graph traversal."""

    def __init__(
        self,
        driver: Any,
        embedder: Any = None,
        *,
        embedder_model_name: str = "<configured embedder>",
        scope: RetrievalScope | None = None,
        hierarchy_anchor: HierarchyAnchorConfig | None = None,
    ) -> None:
        self._driver = driver
        self._embedder = embedder
        self._scope = scope or RetrievalScope()
        self.hierarchy_anchor = hierarchy_anchor or HierarchyAnchorConfig()
        if embedder is not None:
            from sema.graph.vector_index_utils import (
                assert_retrieval_dim_matches,
            )
            assert_retrieval_dim_matches(
                driver,
                embedder,
                list(_VECTOR_INDEX_NAMES),
                model_name=embedder_model_name,
            )

    def _run_query(self, query: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session() as session:
            results = session.run(query, **params)
            return [r.data() for r in results]

    def vector_search(
        self, question: str, top_k: int = 10
    ) -> list[dict[str, Any]]:
        """Search across all embedded node types."""
        if not self._embedder:
            return []

        if hasattr(self._embedder, "embed_documents"):
            embedding = self._embedder.embed_documents([question])[0]
        else:
            embedding = self._embedder.encode([question])[0]
        candidates = []

        for index in [
            "entity_embedding_index", "property_embedding_index",
            "term_embedding_index", "alias_embedding_index",
            "metric_embedding_index",
        ]:
            try:
                query = CypherQueries.vector_search(index, top_k)
                results = self._run_query(
                    query, embedding=list(embedding),
                )
                for r in results:
                    node = r.get("node", {})
                    candidates.append({
                        **node,
                        "score": r.get("score", 0.0),
                        "match_type": "vector",
                        "index": index,
                    })
            except Exception as e:
                logger.warning(f"Vector search on {index} failed: {e}")

        return candidates

    def expand_from_entities(
        self, entity_names: list[str]
    ) -> dict[str, Any]:
        """Expand matched entities via graph traversal."""
        physical = _expand_physical(self, entity_names)

        table_names = [
            r["table_name"] for r in physical if r.get("table_name")
        ]

        joins = _expand_joins(self, table_names)
        values = _expand_values(self, physical)
        metrics = _expand_metrics(self, entity_names)
        ancestry = _expand_ancestry(self, entity_names)

        return {
            "physical": physical,
            "joins": joins,
            "values": values,
            "ancestry": ancestry,
            "metrics": metrics,
        }

    def resolve_concept_for_source_term(
        self, code: str, source_vocabulary: str | None = None,
    ) -> list[dict[str, Any]]:
        """Cross the value bridge: a source term code → target concept rows.

        Each row carries the target concept code/label and the governed
        Column/Table (schema-qualified) to filter, reached by traversing
        MAPS_TO_CONCEPT.
        """
        try:
            return self._run_query(
                CypherQueries.resolve_concept_for_source_term(),
                code=code, source_vocabulary=source_vocabulary,
            )
        except Exception as e:
            logger.debug("resolve_concept_for_source_term({}): {}", code, e)
            return []

    def _index_to_node_type(self, index: str) -> str:
        """Map vector index name to node type."""
        mapping = {
            "entity_embedding_index": "entity",
            "property_embedding_index": "property",
            "term_embedding_index": "term",
            "alias_embedding_index": "alias",
            "metric_embedding_index": "metric",
        }
        for key, node_type in mapping.items():
            if key in index:
                return node_type
        return "unknown"

    def _lexical_search(
        self, question: str,
    ) -> list[dict[str, Any]]:
        """Keyword search across all node types."""
        tokens = tokenize_query(question)
        if not tokens:
            return []

        search_methods = [
            ("entity", CypherQueries.lexical_search_entities),
            ("property", CypherQueries.lexical_search_properties),
            ("term", CypherQueries.lexical_search_terms),
            ("alias", CypherQueries.lexical_search_aliases),
            ("metric", CypherQueries.lexical_search_metrics),
        ]
        hits: list[dict[str, Any]] = []
        for token in tokens:
            for node_type, query_fn in search_methods:
                try:
                    results = self._run_query(
                        query_fn(), token=token,
                    )
                    for r in results:
                        node = r.get("node", {})
                        hits.append({
                            **node,
                            "node_type": node_type,
                            "match_type": "lexical_exact",
                            "score": 1.0,
                            "confidence": node.get(
                                "confidence", 0.5
                            ),
                            "status": node.get(
                                "status", "auto"
                            ),
                        })
                except Exception as e:
                    logger.debug(
                        "Lexical search {} failed: {}",
                        node_type, type(e).__name__,
                    )
        return hits

    def _expand_entity_hits(
        self,
        entity_names: list[str],
    ) -> list[dict[str, Any]]:
        """Expand entity vector hits via graph traversal."""
        candidates: list[dict[str, Any]] = []
        expansion = self.expand_from_entities(entity_names)

        for r in expansion.get("physical", []):
            candidates.append({
                "type": "entity",
                "name": r.get("entity_name", entity_names[0]),
                "table": r["table_name"],
                "schema": r.get("schema_name", ""),
                "catalog": r.get("catalog", ""),
                "description": None,
                "confidence": 0.8,
                "source": "retrieval",
                "columns": r.get("columns", []),
                "status": "auto",
                "confidence_policy": "semantic",
                **read_forms(r),
            })

        for j in expansion.get("joins", []):
            candidates.append({
                "type": "join",
                **j,
                "status": j.get("status", "auto"),
                "confidence_policy": "structural",
            })

        parents = {c["table"]: c for c in candidates if c["type"] == "entity"}
        for v in expansion.get("values", []):
            parent = parents.get(v.get("table", ""), {})
            candidates.append({
                "type": "value",
                "property_name": v.get("property", ""),
                "column": v.get("column", ""),
                "table": v.get("table", ""),
                "schema": v.get("schema", ""),
                "catalog": v.get("catalog", ""),
                "code": v.get("code", ""),
                "label": v.get("label", ""),
                "status": parent.get("status", "auto"),
                "confidence": parent.get("confidence", 0.5),
                "confidence_policy": "semantic",
            })

        for m in expansion.get("metrics", []):
            candidates.append({"type": "metric", **m})

        return candidates

    def _dispatch_non_entity_hit(
        self, c: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Expand a single non-entity vector hit by its node type."""
        node_type = c.get("node_type", "")
        name = c.get("name", "")

        if node_type == "property" and name:
            return _expand_property_hit(self, c)
        if node_type == "term":
            return _expand_term_hit(self, c)
        if node_type == "alias":
            return _expand_alias_hit(self, c)
        if node_type == "metric" and name:
            return [{
                "type": "metric", "name": name,
                "score": c.get("final_score", 0.0),
                **{k: v for k, v in c.items()
                   if k not in ("name", "score", "final_score")},
            }]
        return []

    def retrieve(
        self, question: str, top_k: int = 10
    ) -> SemanticCandidateSet:
        """Full hybrid retrieval pipeline — type-aware."""
        # Phase 1: Search seeds (vector + lexical)
        vector_candidates = self.vector_search(question, top_k)
        for c in vector_candidates:
            c["node_type"] = self._index_to_node_type(
                c.get("index", "")
            )
        lexical_candidates = self._lexical_search(question)

        # Phase 2: Normalize, merge, rank, and dedup seeds
        all_seeds = vector_candidates + lexical_candidates
        ranked = merge_and_rank_candidates(all_seeds)
        deduped_seeds = _dedup_seeds(ranked)
        mark_properties_defining_question(question, deduped_seeds)

        # Phase 3: Type-aware expansion
        all_candidates: list[dict[str, Any]] = []
        entity_names: list[str] = []

        for c in deduped_seeds:
            if c.get("node_type") == "entity" and c.get("name"):
                entity_names.append(c["name"])
            else:
                all_candidates.extend(
                    self._dispatch_non_entity_hit(c)
                )

        if entity_names:
            all_candidates.extend(
                self._expand_entity_hits(entity_names)
            )

        # An anchor stays only when the question states its term, as ancestry does.
        all_candidates = [c for c in all_candidates if c.get("type") != "hierarchy_anchor"
                          or states_name(question, c.get("label") or "")]
        all_candidates.extend(closure_candidates(self, question, all_candidates))

        # Phase 4: Artifact deduplication
        all_candidates = keep_asked_ancestry(
            _dedup_artifacts(all_candidates), question,
        )

        return SemanticCandidateSet(
            query=question,
            candidates=all_candidates,
        )
