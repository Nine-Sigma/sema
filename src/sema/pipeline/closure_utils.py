"""The closed context: every table the context names is a table it admits.

Retrieval emits, beside its hits, the table of each matched term or anchor hit, the lookup
relation of each verified label and the shortest chain of stored joins between two hit
tables. A label relation or a bridge is a `closure` candidate that names the tables it
depends on; pruning admits it after the entity cap, only when the cap kept those tables, and
then drops every join, value list, anchor, label and shared entity naming a table it did not
admit.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from sema.graph.queries import CypherQueries
from sema.models.assertions import VERIFIED
from sema.models.context import SemanticCandidateSet
from sema.pipeline.context_utils import _apply_visibility_policy
from sema.pipeline.dedup_utils import in_stable_order, states_name
from sema.pipeline.retrieval_utils import _expand_physical, read_forms

if TYPE_CHECKING:
    from sema.pipeline.retrieval import RetrievalEngine

Relation = tuple[str, str, str]  # catalog, schema, table
Cache = dict[Relation, list[dict[str, Any]]]
Parents = dict[Relation, tuple[Relation, dict[str, Any]] | None]
Adjacency = dict[Relation, list[tuple[Relation, dict[str, Any]]]]


def closure_candidates(
    engine: RetrievalEngine, question: str, candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The tables matched term and anchor hits admit, then the label relations and bridges
    of every hit table."""
    cache: Cache = {}
    admitted = [
        {**row, "type": "entity", "source": "retrieval_term_admission",
         "status": c.get("status", "auto"), "confidence": c.get("confidence", 0.5),
         "confidence_policy": "semantic"}
        for c in candidates if _matched(question, c)
        for row in _relation_rows(engine, _relation(c), [c.get("column", "")], cache)
    ]
    hits = [c for c in [*candidates, *admitted] if c.get("type") == "entity"]
    return [*admitted, *_label_relations(engine, hits, cache), *_bridges(engine, hits, cache)]


def close_context(
    candidate_set: SemanticCandidateSet, entity_candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], SemanticCandidateSet]:
    """The capped entity candidates with the closures their tables admit, each with only the
    labels and shared entities of admitted tables; and the candidates without a join, a
    value list or an anchor that names a table outside them."""
    kept = {_qualified(_relation(c)) for c in entity_candidates}
    admitted = [*entity_candidates, *_closures_admitted(candidate_set.candidates, kept)]
    relations = {_relation(c) for c in admitted}
    closed = [c for c in candidate_set.candidates if _names_kept(c, relations)]
    return (
        [_closed_entity(c, relations) for c in admitted],
        SemanticCandidateSet(query=candidate_set.query, candidates=closed),
    )


def _matched(question: str, candidate: dict[str, Any]) -> bool:
    """A term's value or an anchor whose label the question states; a nearest hit alone
    does not ask for its table."""
    hit = candidate.get("type") == "hierarchy_anchor" or (
        candidate.get("source") == "retrieval_term_expansion"
    )
    return hit and bool(candidate.get("table")) and states_name(
        question, candidate.get("label") or "",
    )


def _relation(c: dict[str, Any]) -> Relation:
    return (c.get("catalog") or "", c.get("schema") or "", c.get("table") or "")


def _qualified(relation: Relation) -> str:
    return ".".join(relation)


def _same(a: Relation, b: Relation) -> bool:
    """One relation, where a qualifier one side does not carry matches any."""
    return a[2] == b[2] and all(not x or not y or x == y for x, y in zip(a[:2], b[:2]))


def _kept(relation: Relation, relations: set[Relation]) -> bool:
    return any(_same(relation, r) for r in relations)


def _relation_rows(
    engine: RetrievalEngine, relation: Relation, columns: list[str], cache: Cache,
) -> list[dict[str, Any]]:
    """The relation's entity candidates, read by its qualified name; a relation no entity
    is placed on still enters, with the columns the hit names."""
    if relation not in cache:
        cache[relation] = _read_relation(engine, relation) or [{
            "name": "", "catalog": relation[0], "schema": relation[1], "table": relation[2],
            "description": None, "columns": [{"column": c} for c in columns if c],
        }]
    return cache[relation]


def _read_relation(engine: RetrievalEngine, relation: Relation) -> list[dict[str, Any]]:
    catalog, schema, table = relation
    names = in_stable_order(engine._run_query(
        CypherQueries.entities_on_table(),
        catalog=catalog or None, schema_name=schema, table_name=table,
    ), "entity_name")
    rows = _expand_physical(engine, [n["entity_name"] for n in names if n.get("entity_name")])
    return [
        {"name": r["entity_name"], "catalog": r.get("catalog") or "",
         "schema": r.get("schema_name") or "", "table": r.get("table_name") or "",
         "description": None, "columns": r.get("columns", []), **read_forms(r)}
        for r in rows
        if _same(relation, (r.get("catalog") or "", r.get("schema_name") or "",
                            r.get("table_name") or ""))
    ]


def _label_relations(
    engine: RetrievalEngine, hits: list[dict[str, Any]], cache: Cache,
) -> list[dict[str, Any]]:
    return [
        {**row, "type": "closure", "depends_on": [_qualified(_relation(hit))],
         "source": "retrieval_label_relation",
         **{k: hit.get(k) for k in ("status", "confidence", "confidence_policy")}}
        for hit in hits
        for relation, column in _verified_labels(hit)
        for row in _relation_rows(engine, relation, [column], cache)
    ]


def _verified_labels(hit: dict[str, Any]) -> list[tuple[Relation, str]]:
    """Each verified label of the hit's columns that lives in another relation."""
    labels = [
        ((lb.get("catalog") or "", lb.get("schema") or "", lb.get("table") or ""),
         lb.get("column") or "")
        for col in hit.get("columns", []) for lb in col.get("labels") or []
        if lb.get("verification") == VERIFIED
    ]
    return [(r, c) for r, c in labels if r[2] and r != _relation(hit)]


def _bridges(
    engine: RetrievalEngine, hits: list[dict[str, Any]], cache: Cache,
) -> list[dict[str, Any]]:
    """The shortest chain of visible stored joins between each two hit tables. The walk
    ends when every hit table is reached or no stored join extends it."""
    starts = sorted({_relation(h) for h in hits})
    adjacency: Adjacency = {}
    bridged: list[dict[str, Any]] = []
    for i, start in enumerate(starts):
        ends = starts[i + 1:]
        parents = _walk(engine, start, set(ends), adjacency)
        for end in (e for e in ends if e in parents):
            bridged += _chain(engine, start, end, parents, cache)
    return bridged


def _walk(
    engine: RetrievalEngine, start: Relation, targets: set[Relation], adjacency: Adjacency,
) -> Parents:
    parents: Parents = {start: None}
    frontier = [start]
    while frontier and not targets <= parents.keys():
        _read_joins(engine, [t for t in frontier if t not in adjacency], adjacency)
        frontier = _step(frontier, adjacency, parents)
    return parents


def _step(frontier: list[Relation], adjacency: Adjacency, parents: Parents) -> list[Relation]:
    reached: list[Relation] = []
    for table in frontier:
        for neighbour, join in adjacency[table]:
            if neighbour not in parents:
                parents[neighbour] = (table, join)
                reached.append(neighbour)
    return reached


def _read_joins(engine: RetrievalEngine, tables: list[Relation], adjacency: Adjacency) -> None:
    """The visible stored joins of ``tables``. A join names its tables bare, so the read
    matches by name and the join's endpoints say which relation it uses."""
    for table in tables:
        adjacency[table] = []
    if not tables:
        return
    rows = in_stable_order(engine._run_query(
        CypherQueries.find_join_paths(), table_names=sorted({t[2] for t in tables}),
    ), "name", "source_schema")
    for row in rows:
        join = {"type": "join", **row, "status": row.get("status", "auto"),
                "confidence_policy": "structural"}
        ends = sorted(set(_join_tables(join)))
        if len(ends) != 2 or not _apply_visibility_policy([join], consumer=""):
            continue
        for here, there in (ends, ends[::-1]):
            if here in adjacency and (there, join) not in adjacency[here]:
                adjacency[here].append((there, join))


def _chain(
    engine: RetrievalEngine, start: Relation, end: Relation, parents: Parents, cache: Cache,
) -> list[dict[str, Any]]:
    """The chain's joins, and each table between its two ends as a closure of both."""
    joins: list[dict[str, Any]] = []
    between: list[Relation] = []
    step = parents[end]
    while step is not None:
        table, join = step
        joins.append(join)
        between.append(table)
        step = parents[table]
    base = {
        "type": "closure", "depends_on": [_qualified(start), _qualified(end)],
        "source": "retrieval_bridge", "status": "auto", "confidence_policy": "structural",
        "confidence": min(j.get("confidence", 0.5) for j in joins),
    }
    closures = [
        {**row, **base}
        for relation in between[:-1] for row in _relation_rows(engine, relation, [], cache)
    ]
    return [*joins, *closures]


def _join_tables(join: dict[str, Any]) -> list[Relation]:
    """The relations a join uses: its `USES` endpoints, else the names its predicates hold."""
    if join.get("endpoints"):
        return [_relation(e) for e in join["endpoints"]]
    raw = join.get("join_predicates") or []
    try:
        predicates = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return []
    names = [p.get(side) or "" for p in predicates if isinstance(p, dict)
             for side in ("left_table", "right_table")]
    return [_split(n) for n in names if n]


def _split(name: str) -> Relation:
    parts = ["", "", *name.split(".")][-3:]
    return (parts[0], parts[1], parts[2])


def _closures_admitted(
    candidates: list[dict[str, Any]], kept: set[str],
) -> list[dict[str, Any]]:
    """Each closure whose tables the cap kept, once per relation and entity, unless the cap
    kept its relation already."""
    admitted: dict[tuple[str, str], dict[str, Any]] = {}
    for c in candidates:
        table = _qualified(_relation(c))
        if c.get("type") != "closure" or table in kept or not set(c["depends_on"]) <= kept:
            continue
        admitted.setdefault((table, c.get("name", "")), c)
    return list(admitted.values())


def _names_kept(c: dict[str, Any], relations: set[Relation]) -> bool:
    if c.get("type") == "join":
        return all(_kept(r, relations) for r in _join_tables(c))
    if c.get("type") in ("value", "hierarchy_anchor"):
        return _kept(_relation(c), relations)
    return True


def _closed_entity(c: dict[str, Any], relations: set[Relation]) -> dict[str, Any]:
    columns = [
        {**col, "labels": [lb for lb in col["labels"] if _kept(_relation(lb), relations)]}
        if col.get("labels") else col
        for col in c.get("columns", [])
    ]
    shared = [
        s for s in c.get("shared_entities") or []
        if s.get("owner") and _kept(_relation(s["owner"]), relations)
    ]
    return {**c, "columns": columns, "shared_entities": shared}
