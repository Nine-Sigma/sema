"""Done-when 1.1: every table the context names is a table the context admits.

Retrieval runs over a neutral stand-in graph, then `prune_to_sco` builds the context. The
stand-in stores what the writers store: a join names its tables bare in its predicates and
reaches its tables through `USES` edges; a label, a value set, an anchor and a shared entity
name their relations. No model is called.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.graph.queries import CypherQueries
from sema.models.assertions import PROVEN, UNVERIFIED, VERIFIED
from sema.models.context import SemanticContextObject
from sema.models.hierarchy_anchor import HierarchyAnchorConfig
from sema.pipeline.context import prune_to_sco
from sema.pipeline.retrieval import RetrievalEngine

pytestmark = pytest.mark.unit

CATALOG = "cat"
Place = tuple[str, str, str]  # schema, table, column
Relation = tuple[str, str]  # schema, table


@dataclass(frozen=True)
class Table:
    schema: str
    name: str
    entity: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class Join:
    left: Place
    right: Place
    confidence: float = 0.9


@dataclass(frozen=True)
class Term:
    code: str
    label: str
    members: tuple[Place, ...] = ()
    under: tuple[tuple[Place, tuple[str, ...]], ...] = ()  # columns its descendants are in


@dataclass(frozen=True)
class Prop:
    name: str
    entity: str
    place: Place
    description: str


@dataclass
class Graph:
    tables: tuple[Table, ...]
    joins: tuple[Join, ...] = ()
    labels: dict[Place, tuple[Place, str]] = field(default_factory=dict)
    terms: tuple[Term, ...] = ()
    props: tuple[Prop, ...] = ()
    definitions: dict[Place, str] = field(default_factory=dict)
    shared: dict[Relation, tuple[tuple[str, Relation], ...]] = field(default_factory=dict)
    codes: dict[Place, tuple[str, ...]] = field(default_factory=dict)
    catalog: str | None = CATALOG
    asked: list[str] = field(default_factory=list)

    def _entities(self, token: str) -> list[dict[str, Any]]:
        names = sorted({t.entity for t in self.tables if token in t.entity.lower()})
        return [{"node": {"name": n, "confidence": 0.9, "status": "auto"}} for n in names]

    def _props(self, token: str) -> list[dict[str, Any]]:
        return [{"node": {"name": p.name, "entity_name": p.entity, "description": p.description,
                          "confidence": 0.9, "status": "auto"}}
                for p in self.props if token in p.name.lower()]

    def _terms(self, token: str) -> list[dict[str, Any]]:
        return [{"node": {"code": t.code, "label": t.label, "vocabulary_name": "handling",
                          "confidence": 0.9, "status": "auto"}}
                for t in self.terms if token in t.label.lower()]

    def _column(self, table: Table, column: str) -> dict[str, Any]:
        place = (table.schema, table.name, column)
        prop = next((p.name for p in self.props if p.place == place), column)
        labels = []
        if place in self.labels:
            (schema, name, named), grade = self.labels[place]
            via = [{"left_table": table.name, "left_column": column,
                    "right_table": name, "right_column": column}]
            labels.append({"catalog": self.catalog, "schema": schema, "table": name,
                           "column": named, "verification": grade, "via": [json.dumps(via)]})
        coded = place in self.codes
        return {"property": prop, "column": column, "data_type": "string",
                "semantic_type": "categorical" if coded else "free_text",
                "definition": self.definitions.get(place), "labels": labels}

    def _physical(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"table_name": t.name, "schema_name": t.schema, "catalog": self.catalog,
                 "columns": [self._column(t, c) for c in t.columns], "owner": True,
                 "shared_entities": [
                     {"entity": entity, "key_columns": ["id"], "verification": PROVEN,
                      "owners": [{"catalog": self.catalog, "schema": o[0], "table": o[1]}]}
                     for entity, o in self.shared.get((t.schema, t.name), ())]}
                for t in self.tables if t.entity == p["entity_name"]]

    def _on_table(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"entity_name": t.entity} for t in self.tables
                if (t.schema, t.name) == (p["schema_name"], p["table_name"])
                and p.get("catalog") in (None, self.catalog)]

    def _joins(self, query: str, p: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for i, j in enumerate(self.joins):
            pred = {"left_table": j.left[1], "left_column": j.left[2],
                    "right_table": j.right[1], "right_column": j.right[2]}
            ends = [{"catalog": self.catalog, "schema": s, "table": t}
                    for s, t, _ in (j.left, j.right)]
            row = {"id": f"j{i}", "name": f"j{i}", "join_predicates": json.dumps([pred]),
                   "hop_count": 1, "cardinality_hint": None, "sql_snippet": None,
                   "confidence": j.confidence, "source_schema": j.left[0]}
            if "AS endpoints" in query:
                row["endpoints"] = ends
            rows += [row for e in ends if e["table"] in p["table_names"]]
        return rows

    def _value_sets(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"value_set_name": f"{c}_values", "column_name": c, "table_name": t,
                 "schema_name": s, "catalog": self.catalog}
                for term in self.terms if term.code == p["code"] for s, t, c in term.members]

    def _anchors(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"anchor_code": term.code, "anchor_label": term.label,
                 "anchor_vocabulary": "handling", "column_name": c, "table_name": t,
                 "schema_name": s, "member_count": len(codes), "member_codes": list(codes)}
                for term in self.terms if term.code == p["code"]
                for (s, t, c), codes in term.under]

    def _members(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        place = (p["schema_name"], p["table_name"], p["column_name"])
        return [{"code": c, "label": c.title(), "vocabulary_name": "codes"}
                for c in self.codes.get(place, ())]

    def run_query(self, query: str, **p: Any) -> list[dict[str, Any]]:
        self.asked.append(query)
        q = CypherQueries
        token_reads = {q.lexical_search_entities(): self._entities,
                       q.lexical_search_properties(): self._props,
                       q.lexical_search_terms(): self._terms}
        if query in token_reads:
            return token_reads[query](p["token"])
        if query == q.find_join_paths():
            return self._joins(query, p)
        reads = {
            q.resolve_physical_mapping(): self._physical,
            q.find_value_sets_for_term(): self._value_sets,
            q.expand_hierarchy_anchor(HierarchyAnchorConfig().max_depth): self._anchors,
            q.find_value_set_members_by_column(): self._members,
        }
        # A read the tree under test does not have yet answers nothing.
        if hasattr(q, "entities_on_table"):
            reads[q.entities_on_table()] = self._on_table
        answer = reads.get(query)
        return answer(p) if answer else []


def workshop() -> Graph:
    """Crates on pallets at docks; lookups, decoys and a second schema with the same names."""
    t = Table
    return Graph(
        tables=(
            t("main", "crate", "Crate", ("crate_id", "pallet_id", "kind_code", "grade_code")),
            t("main", "pallet", "Pallet", ("pallet_id", "dock_id")),
            t("main", "dock", "Dock", ("dock_id", "yard_id", "status")),
            t("main", "yard", "Yard", ("yard_id", "zone_code")),
            t("main", "ramp", "Ramp", ("ramp_id", "crate_id", "dock_id")),
            t("main", "gate", "Gate", ("gate_id", "crate_id", "yard_id")),
            t("main", "kind_lookup", "Kind", ("kind_code", "kind_name")),
            t("side", "kind_lookup", "Kind", ("kind_code", "kind_name")),
            t("main", "grade_lookup", "Grade", ("grade_code", "grade_name")),
            t("main", "zone_lookup", "Zone", ("zone_code", "zone_name")),
            t("side", "dock", "Berth", ("dock_id", "state")),
            t("main", "bin", "Bin", ("bin_id", "handling_code")),
            t("side", "bin", "Hopper", ("bin_id", "handling_code")),
            t("main", "cask", "Cask", ("cask_id", "glass_code")),
            t("main", "locker", "Locker", ("locker_id", "cold_code")),
            t("side", "locker", "Cooler", ("locker_id", "cold_code")),
            t("main", "churn", "Churn", ("churn_id", "dairy_code")),
            t("main", "strip_record", "Strip Record", ("strip_id", "seal_state")),
            t("main", "wrap_record", "Wrap Record", ("wrap_id", "seal_colour")),
        ),
        joins=(
            Join(("main", "crate", "pallet_id"), ("main", "pallet", "pallet_id")),
            Join(("main", "pallet", "dock_id"), ("main", "dock", "dock_id")),
            Join(("main", "dock", "yard_id"), ("main", "yard", "yard_id")),
            Join(("main", "ramp", "crate_id"), ("main", "crate", "crate_id"), 0.3),
            Join(("main", "ramp", "dock_id"), ("main", "dock", "dock_id")),
            Join(("main", "gate", "crate_id"), ("main", "crate", "crate_id")),
            Join(("main", "gate", "yard_id"), ("main", "yard", "yard_id")),
            Join(("main", "crate", "crate_id"), ("side", "dock", "dock_id")),
            Join(("main", "crate", "kind_code"), ("main", "kind_lookup", "kind_code")),
        ),
        labels={
            ("main", "crate", "kind_code"): (("main", "kind_lookup", "kind_name"), VERIFIED),
            ("main", "crate", "grade_code"): (("main", "grade_lookup", "grade_name"), UNVERIFIED),
            ("main", "yard", "zone_code"): (("main", "zone_lookup", "zone_name"), VERIFIED),
        },
        terms=(
            Term("FR", "Fragile", members=(("main", "bin", "handling_code"),)),
            Term("FG", "Fragile Glass", members=(("main", "cask", "glass_code"),
                                                 ("side", "bin", "handling_code"))),
            Term("PER", "Perishable", under=((("main", "locker", "cold_code"), ("CH", "FZ")),)),
            Term("PD", "Perishable Dairy", under=((("main", "churn", "dairy_code"), ("MK",)),
                                                  (("side", "locker", "cold_code"), ("MK",)))),
        ),
        props=(
            Prop("Seal Status", "Strip Record", ("main", "strip_record", "seal_state"),
                 "Recorded at closing."),
            Prop("Seal Colour", "Wrap Record", ("main", "wrap_record", "seal_colour"),
                 "Recorded at closing."),
        ),
        definitions={("main", "strip_record", "seal_state"): "Whether the tamper strip holds.",
                     ("main", "wrap_record", "seal_colour"): "The shade of the band."},
        shared={("main", "crate"): (("Pallet", ("main", "pallet")), ("Yard", ("main", "yard")),
                                    ("Berth", ("side", "dock")))},
    )


def context(graph: Graph, question: str, **prune: Any) -> SemanticContextObject:
    engine = RetrievalEngine(driver=MagicMock())
    engine._run_query = graph.run_query  # type: ignore[method-assign]
    return prune_to_sco(engine.retrieve(question), **prune)


def assets(sco: SemanticContextObject) -> set[Relation]:
    return {(a.schema, a.table) for a in sco.physical_assets}


def joined(sco: SemanticContextObject) -> set[tuple[str, str, str, str]]:
    return {(p.left_table, p.left_column, p.right_table, p.right_column)
            for j in sco.join_paths for p in j.join_predicates}


def assert_closed(sco: SemanticContextObject) -> None:
    """Every table a join, a value list, an anchor, a label or a shared entity names is listed."""
    tables = {a.table for a in sco.physical_assets}
    qualified = {f"{a.catalog}.{a.schema}.{a.table}" for a in sco.physical_assets}
    named = {p.left_table for j in sco.join_paths for p in j.join_predicates}
    named |= {p.right_table for j in sco.join_paths for p in j.join_predicates}
    named |= {v.table for v in sco.governed_values}
    named |= {lb.table for e in sco.entities for p in e.properties for lb in p.labels}
    assert named <= tables, named - tables
    assert {(h.schema_name, h.table) for h in sco.hierarchy_anchors} <= assets(sco)
    owners = {s.owner_table for a in sco.physical_assets for s in a.shared_entities}
    assert owners <= qualified, owners - qualified


PAIR_QUESTION = "List the crate and dock pairs"


@pytest.mark.parametrize(("question", "admitted", "left_out"), [
    ("Which seal shows tamper?", ("main", "strip_record"), ("main", "wrap_record")),
    ("Which items are fragile?", ("main", "bin"), ("main", "cask")),
    ("Which goods are perishable?", ("main", "locker"), ("main", "churn")),
], ids=["property by its column's definition", "term", "anchor"])
def test_a_table_reached_only_through_a_matched_hit_is_admitted(
    question: str, admitted: Relation, left_out: Relation,
) -> None:
    sco = context(workshop(), question)

    assert admitted in assets(sco), assets(sco)
    assert left_out not in assets(sco), assets(sco)
    assert_closed(sco)


def test_a_property_matched_by_its_description_admits_its_table() -> None:
    graph = workshop()
    graph.props = (Prop("Seal Note", "Strip Record", ("main", "strip_record", "strip_id"),
                        "Says whether the tamper strip is whole."),)

    assert ("main", "strip_record") in assets(context(graph, "Which seal shows tamper?"))


def test_an_unstated_term_admits_nothing_and_its_values_go_with_it() -> None:
    sco = context(workshop(), "Which items are fragile?")

    values = {(v.table, v.column): [x["code"] for x in v.values] for v in sco.governed_values}
    assert values == {("bin", "handling_code"): ["FR"]}, values
    assert ("side", "bin") not in assets(sco)


def test_an_unstated_anchor_and_an_anchor_in_a_second_schema_are_dropped() -> None:
    sco = context(workshop(), "Which goods are perishable?")

    anchors = [(h.code, h.schema_name, h.table) for h in sco.hierarchy_anchors]
    assert anchors == [("PER", "main", "locker")], anchors
    assert ("side", "locker") not in assets(sco)


def test_a_verified_label_admits_its_relation_and_an_unverified_one_admits_nothing() -> None:
    sco = context(workshop(), PAIR_QUESTION)

    assert ("main", "kind_lookup") in assets(sco), assets(sco)
    assert ("side", "kind_lookup") not in assets(sco)
    assert ("main", "grade_lookup") not in assets(sco)
    assert_closed(sco)


def test_a_bridge_between_two_admitted_tables_is_admitted_and_nothing_beside_it() -> None:
    sco = context(workshop(), PAIR_QUESTION)

    assert assets(sco) == {("main", "crate"), ("main", "dock"), ("main", "pallet"),
                           ("main", "kind_lookup")}, assets(sco)
    assert joined(sco) == {("crate", "pallet_id", "pallet", "pallet_id"),
                           ("pallet", "dock_id", "dock", "dock_id"),
                           ("crate", "kind_code", "kind_lookup", "kind_code")}, joined(sco)
    assert_closed(sco)


def test_a_bridge_takes_the_shortest_visible_chain_never_one_over_a_dropped_join() -> None:
    graph = workshop()
    graph.joins = tuple(j for j in graph.joins if "pallet" not in (j.left[1], j.right[1]))

    sco = context(graph, PAIR_QUESTION)

    assert {("main", "gate"), ("main", "yard")} <= assets(sco), assets(sco)
    assert ("main", "ramp") not in assets(sco)
    assert_closed(sco)


def test_a_join_to_a_same_named_table_in_a_second_schema_is_dropped() -> None:
    sco = context(workshop(), PAIR_QUESTION)

    assert ("crate", "crate_id", "dock", "dock_id") not in joined(sco)


def test_a_more_confident_twin_of_a_join_in_a_second_schema_leaves_the_join() -> None:
    graph = workshop()
    graph.tables += (Table("side", "crate", "Box", ("crate_id", "kind_code")),)
    graph.joins += (Join(("side", "crate", "kind_code"), ("side", "kind_lookup", "kind_code"),
                         0.95),)

    sco = context(graph, PAIR_QUESTION)

    assert ("crate", "kind_code", "kind_lookup", "kind_code") in joined(sco), joined(sco)
    assert ("side", "crate") not in assets(sco)
    assert_closed(sco)


def test_a_table_with_no_catalog_reached_by_its_entity_and_a_term_is_listed_once() -> None:
    graph = workshop()
    graph.catalog = None

    sco = context(graph, "Which bin items are fragile?")

    tables = [(a.schema, a.table) for a in sco.physical_assets]
    assert tables.count(("main", "bin")) == 1, tables


def test_a_shared_entity_stays_only_when_its_owner_is_admitted() -> None:
    sco = context(workshop(), PAIR_QUESTION)

    [crate] = [a for a in sco.physical_assets if a.table == "crate"]
    assert [s.entity for s in crate.shared_entities] == ["Pallet"]


def test_with_the_cap_full_kept_tables_still_close_and_a_cut_table_brings_nothing() -> None:
    sco = context(workshop(), "List the crate, dock and yard rows", max_entities=2)

    assert assets(sco) == {("main", "crate"), ("main", "dock"), ("main", "pallet"),
                           ("main", "kind_lookup")}, assets(sco)
    assert_closed(sco)


def test_a_graph_with_no_term_label_or_join_gives_the_context_it_gives_today() -> None:
    graph = Graph(
        tables=(Table("main", "crate", "Crate", ("crate_id", "kind_code")),
                Table("main", "dock", "Dock", ("dock_id",))),
        codes={("main", "crate", "kind_code"): ("A", "B")},
    )

    sco = context(graph, PAIR_QUESTION)

    assert sco.model_dump_json() == TODAY
    assert not [q for q in graph.asked if "ENTITY_ON_TABLE" in q and "$table_name" in q]


TODAY = (
    '{"entities":[{"name":"Crate","description":null,"physical_table":"cat.main.crate","prope'
    'rties":[{"name":"crate_id","semantic_type":"free_text","physical_column":"crate_id","phy'
    'sical_table":"cat.main.crate","description":null,"vocabulary":null,"provenance":{"source'
    '":"retrieval","confidence":0.8,"assertion_ids":[]}},{"name":"kind_code","semantic_type":'
    '"categorical","physical_column":"kind_code","physical_table":"cat.main.crate","descripti'
    'on":null,"vocabulary":null,"provenance":{"source":"retrieval","confidence":0.8,"assertio'
    'n_ids":[]}}],"provenance":{"source":"retrieval","confidence":0.8,"assertion_ids":[]}},{"'
    'name":"Dock","description":null,"physical_table":"cat.main.dock","properties":[{"name":"'
    'dock_id","semantic_type":"free_text","physical_column":"dock_id","physical_table":"cat.m'
    'ain.dock","description":null,"vocabulary":null,"provenance":{"source":"retrieval","confi'
    'dence":0.8,"assertion_ids":[]}}],"provenance":{"source":"retrieval","confidence":0.8,"as'
    'sertion_ids":[]}}],"metrics":[],"transformations":[],"physical_assets":[{"catalog":"cat"'
    ',"schema":"main","table":"crate","columns":["crate_id","kind_code"]},{"catalog":"cat","s'
    'chema":"main","table":"dock","columns":["dock_id"]}],"join_paths":[],"governed_values":['
    '{"property_name":"kind_code","column":"kind_code","table":"crate","values":[{"code":"A",'
    '"label":"A"},{"code":"B","label":"B"}],"vocabulary":null,"ambiguous":false}],"ancestry":'
    '[],"consumer":"nl2sql","retrieval_rationale":null}'
)
