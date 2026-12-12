"""Term-hit expansion: vocabulary resolution, fan-out, ambiguity.

Term identity is {vocabulary_name, code}. When a hit's vocabulary is
unknown and its code exists in several vocabularies, one candidate is
emitted per vocabulary (capped), each expanded within its own
vocabulary, and every artifact carries its ambiguity group — retrieval
never silently picks among alternatives; downstream ranking (or a
council) selects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sema.graph.queries import CypherQueries
from sema.graph.term_identity_utils import UNSCOPED_VOCAB
from sema.log import logger
from sema.pipeline.dedup_utils import in_stable_order, states_name

if TYPE_CHECKING:
    from sema.pipeline.retrieval import RetrievalEngine

MAX_VOCABULARY_FANOUT = 3


@dataclass(frozen=True)
class VocabResolution:
    """Vocabularies a term hit may belong to.

    ``failed`` means the lookup itself errored: the caller must emit a
    bare term and never fall back to unscoped expansion, which would
    silently match every vocabulary sharing the code.
    """
    names: tuple[str, ...]
    failed: bool = False


def _expand_ancestry(
    engine: RetrievalEngine,
    names_or_codes: list[str],
    vocabulary_name: str | None = None,
) -> list[dict[str, Any]]:
    """Expand Term ancestry via PARENT_OF traversal.

    Accepts term codes with optional vocabulary scope.
    """
    ancestry: list[dict[str, Any]] = []
    for code in names_or_codes:
        try:
            results = in_stable_order(engine._run_query(
                CypherQueries.expand_ancestry(),
                code=code,
                vocabulary_name=vocabulary_name,
            ), "vocabulary_name", "code", "parent_code")
            ancestry.extend(results)
        except Exception:
            pass
    return ancestry


def keep_asked_ancestry(
    candidates: list[dict[str, Any]], question: str,
) -> list[dict[str, Any]]:
    """A term hit's ancestry stays only when the question names a concept of
    that chain, the hit term or one of its ancestors: a nearest-neighbour hit
    alone does not ask for its hierarchy."""
    chains: dict[str, list[str]] = {}
    for c in candidates:
        if c.get("type") == "term":
            chains.setdefault(c.get("code", ""), []).append(c.get("label", ""))
        elif c.get("type") == "ancestry":
            chains.setdefault(c.get("parent_code", ""), []).append(c.get("label", ""))
    asked = {
        code for code, labels in chains.items()
        if any(states_name(question, label) for label in labels)
    }
    return [
        c for c in candidates
        if c.get("type") != "ancestry" or c.get("parent_code") in asked
    ]


def _expand_term_hit(
    engine: RetrievalEngine, hit: dict[str, Any]
) -> list[dict[str, Any]]:
    """Expand a Term vector hit using graph edges.

    Emits one candidate per resolved vocabulary; on resolver failure
    only a bare term candidate, with no expansion.
    """
    code = hit.get("code", hit.get("name", ""))
    label = hit.get("label", "")
    resolution = _term_vocabularies(engine, hit, code)
    if resolution.failed:
        return [_term_candidate(hit, code, label, None)]

    results: list[dict[str, Any]] = []
    for vocab in resolution.names:
        results.extend(
            _expand_term_for_vocab(engine, hit, code, label, vocab)
        )
    if len(resolution.names) > 1:
        _mark_ambiguous(results, code)
    results.extend(
        _expand_source_term_bridge(
            engine, code,
            hit.get("status", "auto"), hit.get("confidence", 0.5),
        )
    )
    return results


def _expand_source_term_bridge(
    engine: RetrievalEngine,
    code: str,
    status: str,
    confidence: float,
) -> list[dict[str, Any]]:
    """Cross the value bridge: a SOURCE term → its target concept + column.

    Surfaces a ``value`` candidate carrying the target concept code and the
    governed target Column/Table, so a query phrased in source terms resolves
    to the concept_id to filter. ``source`` marks the trace as a bridge
    traversal (not a lexical concept-name match).
    """
    if not code:
        return []
    try:
        rows = in_stable_order(engine._run_query(
            CypherQueries.resolve_concept_for_source_term(),
            code=code, source_vocabulary=None,
        ), "concept_vocabulary", "concept_code", "catalog", "schema_name", "table_name",
            "column_name")
    except Exception:
        return []

    bridged: list[dict[str, Any]] = []
    for r in rows:
        col = r.get("column_name", "")
        table = r.get("table_name", "")
        if not col or not table:
            continue
        bridged.append({
            "type": "value",
            "property_name": col,
            "column": col,
            "table": table,
            "schema": r.get("schema_name", ""),
            "catalog": r.get("catalog", ""),
            "code": r.get("concept_code", ""),
            "label": r.get("concept_label", ""),
            "vocabulary": r.get("concept_vocabulary"),
            "bridged_from": code,
            "source": "retrieval_concept_bridge",
            "status": status,
            "confidence": confidence,
            "confidence_policy": "semantic",
        })
    return bridged


def _term_vocabularies(
    engine: RetrievalEngine, hit: dict[str, Any], code: str,
) -> VocabResolution:
    """Resolve a hit's candidate vocabularies, capped at the fan-out
    budget. Terms with no vocabulary live in the _unscoped namespace,
    so unresolved codes scope there instead of matching everywhere."""
    vocabulary_name = hit.get("vocabulary_name", "")
    if vocabulary_name:
        return VocabResolution(names=(vocabulary_name,))
    if not code:
        return VocabResolution(names=(UNSCOPED_VOCAB,))
    try:
        rows = engine._run_query(
            CypherQueries.find_vocabularies_for_term(), code=code,
        )
    except Exception as exc:
        logger.warning(
            "Vocabulary lookup failed for term code {!r}: {}",
            code, exc,
        )
        return VocabResolution(names=(), failed=True)

    names = tuple(
        r["vocabulary_name"] for r in rows if r.get("vocabulary_name")
    )
    if not names:
        return VocabResolution(names=(UNSCOPED_VOCAB,))
    if len(names) > MAX_VOCABULARY_FANOUT:
        logger.warning(
            "Term code {!r} exists in {} vocabularies; "
            "expanding only the first {}",
            code, len(names), MAX_VOCABULARY_FANOUT,
        )
        names = names[:MAX_VOCABULARY_FANOUT]
    return VocabResolution(names=names)


def _mark_ambiguous(
    artifacts: list[dict[str, Any]], group: str,
) -> None:
    for artifact in artifacts:
        artifact["ambiguous"] = True
        artifact["ambiguity_group"] = group


def _display_vocab(vocab: str | None) -> str | None:
    """Vocabulary as shown to consumers; the sentinel stays internal."""
    return vocab if vocab and vocab != UNSCOPED_VOCAB else None


def _term_candidate(
    hit: dict[str, Any], code: str, label: str, vocab: str | None,
) -> dict[str, Any]:
    candidate: dict[str, Any] = {
        "type": "term",
        "code": code,
        "label": label,
        "score": hit.get("final_score", 0.0),
        "source": "retrieval",
        "status": hit.get("status", "auto"),
        "confidence": hit.get("confidence", 0.5),
        "confidence_policy": "semantic",
    }
    display = _display_vocab(vocab)
    if display:
        candidate["vocabulary"] = display
    return candidate


def _expand_term_for_vocab(
    engine: RetrievalEngine,
    hit: dict[str, Any],
    code: str,
    label: str,
    vocab: str | None,
) -> list[dict[str, Any]]:
    """One term candidate plus its vocabulary-scoped expansions."""
    hit_confidence = hit.get("confidence", 0.5)
    hit_status = hit.get("status", "auto")
    results: list[dict[str, Any]] = [
        _term_candidate(hit, code, label, vocab)
    ]
    if not code:
        return results

    results.extend(
        _expand_term_governed_values(
            engine, code, hit_status, hit_confidence,
            vocabulary_name=vocab, label=label,
        )
    )

    display = _display_vocab(vocab)
    for a in _expand_ancestry(engine, [code], vocabulary_name=vocab):
        results.append({
            "type": "ancestry",
            "code": a.get("code", ""),
            "label": a.get("label", ""),
            "vocabulary": a.get("vocabulary_name", display),
            "parent_code": a.get("parent_code", code),
            "source": "retrieval_ancestry",
            "status": hit_status,
            "confidence": hit_confidence,
            "confidence_policy": "semantic",
        })
    results.extend(_expand_hierarchy_anchor(
        engine, code, vocab, hit_status, hit_confidence,
        score=hit.get("final_score", 0.0),
    ))
    return results


def _expand_hierarchy_anchor(
    engine: RetrievalEngine,
    code: str,
    vocabulary_name: str | None,
    status: str,
    confidence: float,
    *,
    score: float,
) -> list[dict[str, Any]]:
    """Walk down PARENT_OF from a matched term to the columns whose
    value-set members sit under it, directly or through a value bridge.
    Each anchor carries the score of the hit that found it."""
    bounds = engine.hierarchy_anchor
    try:
        rows = engine._run_query(
            CypherQueries.expand_hierarchy_anchor(bounds.max_depth),
            code=code,
            vocabulary_name=vocabulary_name,
            member_cap=bounds.member_cap,
        )
    except Exception as exc:
        logger.warning("Hierarchy anchor lookup failed for {!r}: {}", code, exc)
        return []

    return [
        {
            "type": "hierarchy_anchor",
            "code": r.get("anchor_code", code),
            "label": r.get("anchor_label") or "",
            "vocabulary": r.get("anchor_vocabulary") or _display_vocab(vocabulary_name),
            "table": r["table_name"],
            "column": r["column_name"],
            "schema": r.get("schema_name") or "",
            "member_count": r.get("member_count", 0),
            "member_codes": r.get("member_codes", []),
            "score": score,
            "source": "retrieval_hierarchy_anchor",
            "status": status,
            "confidence": confidence,
            "confidence_policy": "semantic",
        }
        for r in rows
        if r.get("table_name") and r.get("column_name")
    ]


def _expand_term_governed_values(
    engine: RetrievalEngine,
    code: str,
    status: str,
    confidence: float,
    vocabulary_name: str | None = None,
    label: str = "",
) -> list[dict[str, Any]]:
    """Traverse Term→MEMBER_OF→ValueSet←HAS_VALUE_SET←Column.

    Filters by vocabulary: codes are unique only within a vocabulary,
    so an unscoped match can cross vocabularies.
    """
    try:
        vs_results = in_stable_order(engine._run_query(
            CypherQueries.find_value_sets_for_term(),
            code=code,
            vocabulary_name=vocabulary_name or None,
        ), "catalog", "schema_name", "table_name", "column_name")
    except Exception:
        return []

    display = _display_vocab(vocabulary_name)
    values: list[dict[str, Any]] = []
    for vs in vs_results:
        col = vs.get("column_name", "")
        table = vs.get("table_name", "")
        if not col or not table:
            continue
        entry: dict[str, Any] = {
            "type": "value",
            "property_name": col,
            "column": col,
            "table": table,
            "schema": vs.get("schema_name", ""),
            "catalog": vs.get("catalog", ""),
            "code": code,
            "label": label,
            "source": "retrieval_term_expansion",
            "status": status,
            "confidence": confidence,
            "confidence_policy": "semantic",
        }
        if display:
            entry["vocabulary"] = display
        values.append(entry)
    return values
