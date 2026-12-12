"""Deduplication, ranking, and normalization helpers for retrieval.

Extracted from retrieval_utils.py to keep files under 400 lines.
"""
from __future__ import annotations

import json
import re
from types import MappingProxyType
from typing import Any

from sema.models.constants import MATCH_TYPE_BOOST

_STOP_WORDS: frozenset[str] = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all",
    "can", "her", "was", "one", "our", "out", "has", "have",
    "what", "who", "how", "when", "where", "which", "with",
    "that", "this", "from", "they", "been", "will", "each",
    "make", "like", "most", "many", "some",
})

_TOKEN_SPLIT_RE = re.compile(r"[\s\-_/.,;:!?()'\"\u2018\u2019\u201c\u201d]+")


def merge_and_rank_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank candidates using multi-signal scoring.

    Excludes DEPRECATED nodes from results.
    """
    active = [
        c for c in candidates
        if c.get("status", "ACTIVE") != "DEPRECATED"
    ]
    for c in active:
        base_score = c.get("score", 0.5)
        confidence = c.get("confidence", 0.5)
        match_boost = MATCH_TYPE_BOOST.get(
            c.get("match_type", "vector"), 0.0
        )
        c["final_score"] = (
            base_score * 0.4
            + confidence * 0.3
            + match_boost
            + 0.3
        )
    return sorted(active, key=_seed_order_key)


def _seed_order_key(seed: dict[str, Any]) -> tuple[Any, ...]:
    """Score first; ties fall to the node's identity and MERGE key, which every build writes
    the same, never to the order an index or a lexical read returned the hits in."""
    merge_key = tuple(str(seed.get(k) or "") for k in (
        "name", "entity_name", "vocabulary_name", "code", "target_key", "text"))
    return (-seed["final_score"], _seed_identity_key(seed), merge_key)


def in_stable_order(rows: list[dict[str, Any]], *fields: str) -> list[dict[str, Any]]:
    """Graph rows sorted on values every build writes the same: Neo4j returns and collects
    rows in no specified order."""
    return sorted(rows, key=lambda row: tuple(str(row.get(f) or "") for f in fields))


def physical_row_in_order(row: dict[str, Any]) -> dict[str, Any]:
    """A physical mapping row with its columns, their label sources and its shared entities
    in name order; a column has no ordinal. A relation with no catalog names it ""."""
    columns = sorted(
        row.get("columns", []), key=lambda c: (c.get("column") or "", c.get("property") or ""),
    )
    ordered = {
        **row, "catalog": row.get("catalog") or "",
        "columns": [_labels_in_order(c) for c in columns],
    }
    if row.get("shared_entities"):
        ordered["shared_entities"] = sorted(
            (_least_owner(s) for s in row["shared_entities"]), key=_shared_entity_key)
    return ordered


def physical_row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """A relation's MERGE key, then the edge's own values for two edges to one relation; the
    owner edge first, as it carries the entity's identity."""
    relation = tuple(str(row.get(f) or "") for f in ("catalog", "schema_name", "table_name"))
    edge = tuple(str(row.get(f) or "") for f in (
        "key_columns", "verification", "identity", "null_key_rows"))
    return (*relation, row.get("owner") is not True, *edge)


def _least_owner(shared: dict[str, Any]) -> dict[str, Any]:
    owners = in_stable_order(shared.get("owners") or [], "catalog", "schema", "table")
    return {**shared, "owner": owners[0] if owners else None}


def _shared_entity_key(shared: dict[str, Any]) -> tuple[str, ...]:
    """Name, then the rendered values: a target and a source layer each write a node of one name."""
    owner = shared.get("owner") or {}
    return (
        *(str(shared.get(f) or "") for f in ("entity", "key_columns", "identity")),
        *(str(owner.get(f) or "") for f in ("catalog", "schema", "table")),
    )


def _labels_in_order(column: dict[str, Any]) -> dict[str, Any]:
    if not column.get("labels"):
        return column
    labels = [
        {**label, "via": sorted(label["via"], key=str)} if label.get("via") else label
        for label in column["labels"]
    ]
    return {**column, "labels": in_stable_order(labels, "catalog", "schema", "table", "column")}


def tokenize_query(query: str) -> list[str]:
    """Tokenize a query for lexical search.

    Lowercase, split on whitespace/punctuation, drop stop words
    and tokens shorter than 3 characters.
    """
    raw_tokens = _TOKEN_SPLIT_RE.split(query.lower().strip())
    return [
        t for t in raw_tokens
        if len(t) >= 3 and t not in _STOP_WORDS
    ]


def states_name(question: str, name: str) -> bool:
    """The question holds ``name`` as a phrase, its words in order; a plural on
    either side's word does not matter."""
    words, asked = _words(name), _words(question)
    span = len(words)
    return span > 0 and any(
        all(map(_same_word, asked[i:i + span], words))
        for i in range(len(asked) - span + 1)
    )


def _words(text: str) -> list[str]:
    return [w for w in _TOKEN_SPLIT_RE.split(text.lower()) if w]


def _same_word(a: str, b: str) -> bool:
    return a == b or a in _plurals(b) or b in _plurals(a)


def _plurals(word: str) -> set[str]:
    """English plural forms of a singular of three letters or more."""
    if len(word) < 3:
        return set()
    forms = {word + "s"}
    if word.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(word + "es")
    if word.endswith("y") and word[-2] not in "aeiou":
        forms.add(word[:-1] + "ies")
    return forms


def normalize_vector_hit(
    hit: dict[str, Any], node_type: str,
) -> dict[str, Any]:
    """Normalize a raw vector search hit into a SeedHit shape."""
    return {
        **hit,
        "node_type": node_type,
        "match_type": hit.get("match_type", "vector"),
        "score": hit.get("score", 0.0),
        "confidence": hit.get("confidence", 0.5),
        "status": hit.get("status", "auto"),
    }


def dedup_seeds(
    seeds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate seed hits by graph-node identity.

    Uses scoped identity when present, falls back to
    (node_type, normalized_name) for Properties and others.
    Keeps the highest-ranked hit per identity.
    """
    seen: dict[tuple[str, ...], dict[str, Any]] = {}
    for seed in seeds:
        key = _seed_identity_key(seed)
        existing = seen.get(key)
        if existing is None or seed.get(
            "final_score", 0.0
        ) > existing.get("final_score", 0.0):
            seen[key] = seed
    return list(seen.values())


def _seed_identity_key(
    seed: dict[str, Any],
) -> tuple[str, ...]:
    """Build a hashable identity key for a seed hit."""
    node_type = seed.get("node_type", "")

    ds_id = seed.get("datasource_id", "")
    if node_type == "property" and ds_id:
        ck = seed.get("column_key", "")
        if ck:
            return (node_type, ds_id, ck)

    if node_type == "term":
        vocab = seed.get("vocabulary_name", "")
        code = seed.get("code", seed.get("name", ""))
        if vocab and code:
            return (node_type, vocab, code)
        return (node_type, code.lower())

    if node_type == "alias":
        tk = seed.get("target_key", "")
        text = seed.get("text", seed.get("name", ""))
        if tk:
            return (node_type, tk, text.lower())
        return (node_type, text.lower())

    name = seed.get("name", "").lower()
    return (node_type, name)


def dedup_artifacts(
    artifacts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate expanded artifacts by type-specific keys.

    Keeps the highest-confidence artifact per identity.
    """
    # Imported here: context_utils imports this module.
    from sema.pipeline.context_utils import _is_term_hit

    seen: dict[tuple[str, ...], dict[str, Any]] = {}
    term_hits: set[tuple[str, ...]] = set()
    for art in artifacts:
        key = _artifact_identity_key(art)
        if art.get("type") == "value" and _is_term_hit(art):
            term_hits.add(key)
        existing = seen.get(key)
        if existing is None or art.get(
            "confidence", 0.0
        ) > existing.get("confidence", 0.0):
            seen[key] = art
    # A term hit's code stays known as one when a more confident expansion of it wins.
    return [{**art, "term_hit": True} if key in term_hits else art for key, art in seen.items()]


def _artifact_identity_key(
    art: dict[str, Any],
) -> tuple[str, ...]:
    """Build a hashable identity for an expanded artifact."""
    art_type = art.get("type", "")

    if art_type == "entity":
        on_table = (art_type, art.get("catalog", ""), art.get("schema", ""), art.get("table", ""))
        # An entity the identity step placed is a fact of its own beside L2's on the table.
        return (*on_table, art.get("name", "")) if art.get("key_columns") else on_table
    if art_type == "property":
        return (
            art_type,
            art.get("entity_name", ""),
            art.get("name", ""),
            art.get("physical_column", art.get("column", "")),
        )
    if art_type == "value":
        return (
            art_type,
            *(art.get(k) or "" for k in ("catalog", "schema", "table", "column", "code")),
        )
    if art_type == "closure":
        relation = (art.get("catalog", ""), art.get("schema", ""), art.get("table", ""))
        return (art_type, *relation, art.get("name", ""), *art.get("depends_on", []))
    if art_type == "join":
        return _join_identity_key(art)
    if art_type == "metric":
        return (art_type, art.get("name", ""))
    if art_type == "term":
        # Term identity is {vocabulary, code}: a Gender "M" and a
        # State "M" are alternatives, not duplicates.
        return (
            art_type,
            art.get("vocabulary", ""),
            art.get("code") or art.get("label", ""),
        )
    if art_type == "hierarchy_anchor":
        return (
            art_type,
            art.get("vocabulary") or "",
            art.get("code", ""),
            art.get("schema", ""),
            art.get("table", ""),
            art.get("column", ""),
        )
    if art_type == "ancestry":
        return (
            art_type,
            art.get("vocabulary", ""),
            art.get("code", ""),
            art.get("parent_code", ""),
        )
    return (art_type, art.get("text", art.get("name", "")))


def _join_identity_key(art: dict[str, Any]) -> tuple[str, ...]:
    return (
        "join",
        art.get("from_table", ""),
        art.get("to_table", ""),
        # Predicates name tables bare: a join's twin in another schema differs only here.
        *sorted(".".join(e.get(k) or "" for k in ("catalog", "schema", "table"))
                for e in art.get("endpoints") or []),
        _serialize_join_shape(art),
    )


def _serialize_join_shape(art: dict[str, Any]) -> str:
    """Deterministic hashable string for join identity."""
    snippet = art.get("sql_snippet")
    if snippet:
        return str(snippet)
    preds = art.get("join_predicates")
    if preds is None:
        return ""
    if isinstance(preds, str):
        return preds
    return json.dumps(preds, sort_keys=True, default=str)
