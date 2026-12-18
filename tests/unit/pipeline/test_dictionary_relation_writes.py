"""Build writes an approved spec's hierarchy as PARENT_OF and its source-to-standard map as
MAPS_TO_CONCEPT, beside the code-list members the coded-column step writes.

The step runs over the declared-join fixture in DuckDB with its dictionary, extended by a
concept list with a three-level hierarchy and a value-mapping relation that maps the tray
code list's codes to standard concepts. Only the graph is a stand-in (`StepGraph`). The
anchor query's three joins (PARENT_OF, MAPS_TO_CONCEPT, MEMBER_OF) are closed on the written
keys by the anchor fixture graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from sema.log import logger

from sema.graph.queries import CypherQueries
from sema.graph.term_identity_utils import term_namespace
from sema.ingest.duckdb_staging import Staging
from sema.pipeline.coded_columns import run_coded_columns
from tests.support.connector_fixture_declared import (
    DECLARED_DICTIONARY_SCHEMA,
    declared_spec,
    prepare_declared_step,
)
from tests.support.connector_fixture_identity import IDENTITY_SCHEMA
from tests.support.connector_fixture_identity_runs import STEP_RUN_ID, StepRun, run_step
from tests.unit.test_hierarchy_anchor_expansion import FixtureGraph

pytestmark = pytest.mark.unit

SYSTEM = "fixdecl"
CONCEPTS = (("STD_ROOT", None), ("STD_MID", "STD_ROOT"), ("STD_A", "STD_MID"),
            ("STD_B", "STD_MID"), ("TRAY_KIND", None))
MAPS = (("TRAY_KIND", "TK1", "STD_A", "Reviewed"), ("TRAY_KIND", "TK2", "STD_B", "Reviewed"),
        ("TRAY_KIND", "TK3", "STD_A", "Pending"))


def _extended_spec() -> dict[str, Any]:
    spec = declared_spec()
    source = spec["concept_source"]
    land = DECLARED_DICTIONARY_SCHEMA
    source["scheme"] = {"qualified_name": "Fixture Standard", "description": "the standard"}
    source["concepts"] = {"relation": f"{land}.std_concepts", "group_by": "code",
                          "roles": {"concept_id": "code", "name": "label"}}
    source["hierarchy"] = {"parent_column": "parent_code"}
    source["value_mappings"] = {
        "relation": f"{land}.tray_maps",
        "roles": {"concept_id": "concept", "source_value": "given", "code": "standard",
                  "status": "status"},
        "approved_statuses": ["Reviewed"],
    }
    source["code_lists"][0]["concept"] = {"concept_id": "TRAY_KIND", "name": "Tray kind"}
    return spec


def _rows(rows: tuple[tuple[str | None, ...], ...]) -> str:
    return ", ".join("(" + ", ".join("NULL" if v is None else f"'{v}'" for v in row) + ")"
                     for row in rows)


def _extend_dictionary(prepared: StepRun) -> None:
    land = DECLARED_DICTIONARY_SCHEMA
    with Staging(str(prepared.dictionary.staging), schemas=()) as staging:
        staging.execute(f"CREATE TABLE {land}.std_concepts "
                        "(code VARCHAR, label VARCHAR, parent_code VARCHAR)")
        staging.execute(f"INSERT INTO {land}.std_concepts VALUES "
                        + _rows(tuple((c, c.lower(), p) for c, p in CONCEPTS)))
        staging.execute(f"CREATE TABLE {land}.tray_maps "
                        "(concept VARCHAR, given VARCHAR, standard VARCHAR, status VARCHAR)")
        staging.execute(f"INSERT INTO {land}.tray_maps VALUES " + _rows(MAPS))
    prepared.dictionary.spec.write_text(yaml.safe_dump(_extended_spec(), sort_keys=False),
                                        encoding="utf-8")


def _coded_step(prepared: StepRun) -> None:
    run_coded_columns(prepared.graph, prepared.connector, prepared.config,  # type: ignore[arg-type]
                      [IDENTITY_SCHEMA], STEP_RUN_ID)


@pytest.fixture(scope="module")
def coded(tmp_path_factory: pytest.TempPathFactory) -> StepRun:
    prepared = prepare_declared_step(tmp_path_factory.mktemp("hierarchy"))
    _extend_dictionary(prepared)
    return run_step(prepared, _coded_step)


HELD_VOCABULARY = "tray_stock_tray_kind_values"


@pytest.fixture(scope="module")
def held(tmp_path_factory: pytest.TempPathFactory) -> StepRun:
    """TK1 already sits in the tray column's value set under another vocabulary, as a decoded
    value an earlier step wrote; the coded-column step keeps that member's key."""
    prepared = prepare_declared_step(tmp_path_factory.mktemp("held"))
    _extend_dictionary(prepared)
    tray = prepared.refs[("tray_stock", "tray_kind")]
    prepared.graph.members.setdefault(tray, set()).add((HELD_VOCABULARY, "TK1"))
    return run_step(prepared, _coded_step)


def _parent_of(step: StepRun) -> set[tuple[tuple[str, str], tuple[str, str]]]:
    return {
        ((term_namespace(kw["vocabulary_name"]), kw["parent_code"]),
         (term_namespace(kw["vocabulary_name"]), kw["child_code"]))
        for name, _, kw in step.built().writes if name == "add_term_hierarchy"
        if kw["source_schema"] == IDENTITY_SCHEMA
    }


def _maps_to(step: StepRun) -> set[tuple[tuple[str, str], tuple[str, str]]]:
    return {
        ((params["sv"], params["sc"]), (params["cv"], params["cc"]))
        for name, args, params in step.built().writes
        if name == "_run" and "MAPS_TO_CONCEPT" in args[0]
        if params["ss"] == IDENTITY_SCHEMA
    }


def _hierarchy_terms(step: StepRun) -> list[tuple[str, dict[str, Any]]]:
    return [
        (args[0], params) for name, args, params in step.built().writes
        if name == "_run" and "embeddable" in args[0] and params["source_schema"] == IDENTITY_SCHEMA
    ]


def test_a_hierarchy_node_is_created_unembedded_and_an_existing_term_is_left_as_it_is(
    coded: StepRun,
) -> None:
    cyphers = {cypher for cypher, _ in _hierarchy_terms(coded)}

    assert cyphers, "no hierarchy Term written"
    for cypher in cyphers:
        head, _, created = cypher.partition("ON CREATE SET")
        assert "SET" not in head and " SET " not in created
        assert "t.embeddable = false" in created
    assert not [kw for name, _, kw in coded.built().writes
                if name == "upsert_term" and kw.get("source") == "dictionary_hierarchy"]


def test_a_three_level_hierarchy_is_written_as_parent_of_in_its_own_namespace(
    coded: StepRun,
) -> None:
    assert _parent_of(coded) == {
        ((SYSTEM, "STD_ROOT"), (SYSTEM, "STD_MID")),
        ((SYSTEM, "STD_MID"), (SYSTEM, "STD_A")),
        ((SYSTEM, "STD_MID"), (SYSTEM, "STD_B")),
    }


def test_each_hierarchy_term_carries_its_concept_name_at_the_parent_of_keys(
    coded: StepRun,
) -> None:
    labeled = {
        (term_namespace(kw["vocabulary_name"]), kw["code"]): kw["label"]
        for _, kw in _hierarchy_terms(coded)
    }
    endpoints = {key for edge in _parent_of(coded) for key in edge}
    assert labeled == {(SYSTEM, code): code.lower() for code in ("STD_ROOT", "STD_MID",
                                                                 "STD_A", "STD_B")}
    assert set(labeled) == endpoints


def test_an_approved_map_is_written_from_the_code_list_members_as_written(
    coded: StepRun,
) -> None:
    tray = coded.refs[("tray_stock", "tray_kind")]
    assert coded.built().edges[tray]["verification"] == "verified"
    members = coded.built().members[tray]
    maps = _maps_to(coded)
    assert maps == {(("tray_kinds", "TK1"), (SYSTEM, "STD_A")),
                    (("tray_kinds", "TK2"), (SYSTEM, "STD_B"))}
    assert {source for source, _ in maps} <= members


def _tray_anchor_rows(step: StepRun) -> list[tuple[str, str, list[str]]]:
    """The anchor query from the hierarchy's root, over the written keys and the tray column."""
    graph = FixtureGraph()
    graph.labels[(SYSTEM, "STD_ROOT")] = "std_root"
    graph.parent_of = _parent_of(step)
    graph.maps_to = _maps_to(step)
    tray = step.refs[("tray_stock", "tray_kind")]
    graph.value_sets[("tray_stock", "tray_kind")] = step.built().members[tray]
    rows = graph.anchor_rows(CypherQueries.expand_hierarchy_anchor(3),
                             {"code": "STD_ROOT", "vocabulary_name": SYSTEM, "member_cap": 10})
    return [(r["table_name"], r["column_name"], r["member_codes"]) for r in rows]


def test_the_anchor_query_reaches_the_tray_column_through_the_written_keys(
    coded: StepRun,
) -> None:
    assert _tray_anchor_rows(coded) == [("tray_stock", "tray_kind", ["TK1", "TK2"])]


def test_a_map_starts_at_the_member_key_the_value_set_already_holds(held: StepRun) -> None:
    tray = held.refs[("tray_stock", "tray_kind")]
    members = held.built().members[tray]
    assert (HELD_VOCABULARY, "TK1") in members

    maps = _maps_to(held)
    assert ((HELD_VOCABULARY, "TK1"), (SYSTEM, "STD_A")) in maps
    assert {source for source, _ in maps} <= set().union(*held.built().members.values())
    assert _tray_anchor_rows(held) == [("tray_stock", "tray_kind", ["TK1", "TK2"])]


def test_a_dictionary_without_hierarchy_or_map_writes_neither(
    tmp_path: Path,
) -> None:
    plain = run_step(prepare_declared_step(tmp_path), _coded_step)
    assert _parent_of(plain) == set() and _maps_to(plain) == set()


def test_a_build_with_the_gate_off_writes_nothing_and_names_the_skipped_writes(
    tmp_path: Path,
) -> None:
    prepared = prepare_declared_step(tmp_path)
    _extend_dictionary(prepared)
    prepared.config = prepared.config.model_copy(update={"enable_fk_detection": False})
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(message.record["message"]),
                      level="WARNING")
    try:
        gated = run_step(prepared, _coded_step)
    finally:
        logger.remove(sink)

    assert gated.built().writes == [] and gated.built().members == {}
    (warning,) = warnings
    assert "enable_fk_detection" in warning
    assert "PARENT_OF" in warning and "MAPS_TO_CONCEPT" in warning


CODE_MAP = (("TK1", "STD_A", "maps to"), ("TK2", "STD_B", "maps to"),
            ("STD_MID", "STD_ROOT", "maps to"))
# A mappings section with mixed SSSOM predicates: only its exact rows are maps.
MIXED_MAP = (("TK1", "STD_A", "skos:exactMatch"), ("TK2", "STD_B", "skos:broadMatch"))


def _code_mapped_spec(exact: list[str] | None) -> dict[str, Any]:
    spec = _extended_spec()
    source = spec["concept_source"]
    del source["value_mappings"]
    source["mappings"] = {
        "relation": f"{DECLARED_DICTIONARY_SCHEMA}.code_map",
        "roles": {"subject_id": "source_code", "predicate_id": "relationship",
                  "object_id": "target_id"},
        **({"exact_predicates": exact} if exact is not None else {}),
    }
    source["shape"] = [{"section": "mappings", "template": "code_map"}]
    return spec


def _mapped_step(
    directory: Path, rows: tuple[tuple[str, str, str], ...], exact: list[str] | None,
) -> tuple[StepRun, list[str]]:
    """The map comes from a map relation, not the value-mapping section."""
    prepared = prepare_declared_step(directory)
    _extend_dictionary(prepared)
    with Staging(str(prepared.dictionary.staging), schemas=()) as staging:
        staging.execute(f"CREATE TABLE {DECLARED_DICTIONARY_SCHEMA}.code_map "
                        "(source_code VARCHAR, target_id VARCHAR, relationship VARCHAR)")
        staging.execute(f"INSERT INTO {DECLARED_DICTIONARY_SCHEMA}.code_map VALUES "
                        + _rows(rows))
    prepared.dictionary.spec.write_text(
        yaml.safe_dump(_code_mapped_spec(exact), sort_keys=False), encoding="utf-8")
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(message.record["message"]))
    try:
        return run_step(prepared, _coded_step), messages
    finally:
        logger.remove(sink)


@pytest.fixture(scope="module")
def code_mapped(tmp_path_factory: pytest.TempPathFactory) -> tuple[StepRun, list[str]]:
    """A code_map spec, as assembled: its one predicate is its exact predicate. Two code-list
    codes, and one row whose subject is a concept, which carries no member key."""
    return _mapped_step(tmp_path_factory.mktemp("code_map"), CODE_MAP, ["maps to"])


def test_a_code_map_is_written_from_the_code_list_members_to_the_hierarchy_terms(
    code_mapped: tuple[StepRun, list[str]],
) -> None:
    step, messages = code_mapped
    maps = _maps_to(step)
    assert maps == {(("tray_kinds", "TK1"), (SYSTEM, "STD_A")),
                    (("tray_kinds", "TK2"), (SYSTEM, "STD_B"))}
    assert {source for source, _ in maps} <= step.built().members[
        step.refs[("tray_stock", "tray_kind")]]
    assert {target for _, target in maps} <= {key for edge in _parent_of(step) for key in edge}
    assert _tray_anchor_rows(step) == [("tray_stock", "tray_kind", ["TK1", "TK2"])]
    assert [m for m in messages if "1 of 3" in m and "MAPS_TO_CONCEPT" in m]


def test_a_mixed_predicate_map_writes_only_its_exact_rows(tmp_path: Path) -> None:
    step, messages = _mapped_step(tmp_path, MIXED_MAP, None)

    assert _maps_to(step) == {(("tray_kinds", "TK1"), (SYSTEM, "STD_A"))}
    assert [m for m in messages if "1 of 2" in m and "exact" in m]


def test_a_code_map_whose_predicate_was_withheld_warns_that_it_writes_no_edge(
    tmp_path: Path,
) -> None:
    step, _ = _mapped_step(tmp_path, CODE_MAP, None)
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(message.record["message"]),
                      level="WARNING")
    try:
        from sema.pipeline.dictionary_import_utils import read_dictionary

        read_dictionary(str(step.dictionary.spec), str(step.dictionary.staging))
    finally:
        logger.remove(sink)

    assert _maps_to(step) == set()
    assert [w for w in warnings if "withheld" in w and "0 code_map edges" in w]
