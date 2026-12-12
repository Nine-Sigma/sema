"""F1: column and dataset definitions from the dictionary reach the graph and the context.

The build step runs over the declared-join fixture in DuckDB with the fixture's dictionary; only
the graph is a stand-in (`StepGraph`). An entity resolves to a relation through an accepted
declared join or a relation of its own name, and one that resolves to none places nothing. The
context half runs the core query path over a stand-in graph. No model is called.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.engine.declared_join_utils import DictionaryEntity
from sema.graph.queries import CypherQueries
from sema.models.assertions import AssertionPredicate
from sema.models.context import AncestryTerm, GovernedValue, ResolvedMetric, SemanticContextObject
from sema.pipeline.dictionary_import_utils import Dictionary
from tests.support.connector_fixture_declared import (
    ACCEPTED,
    DICTIONARY_ENTRIES,
    prepare_declared_step,
)
from tests.support.connector_fixture_identity import IDENTITY_SCHEMA
from tests.support.connector_fixture_identity_runs import (
    STEP_RUN_ID,
    StepGraph,
    StepRun,
    run_step,
)
from tests.unit.pipeline.test_identity_context import (
    PROVENANCE,
    QUESTION,
    MappingGraph,
    context,
    fqn,
    identity_sco,
    mapping_row,
)

pytestmark = pytest.mark.unit

# The relations an accepted declared join binds one entity to.
BOUND = {*ACCEPTED, "crate_head"}


def _no_model(*_: Any, **__: Any) -> Any:
    pytest.fail("the definitions step asked for a model client")


def _step(graph: Any, connector: Any, config: Any) -> Any:
    from sema.pipeline.definitions import run_definitions

    with patch("sema.pipeline.build.LLMClientFactory.create", _no_model):
        return run_definitions(graph, connector, config, [IDENTITY_SCHEMA], STEP_RUN_ID)


def _written(graph: StepGraph, node: str) -> dict[tuple[str, str], str]:
    """Each definition the step set on a column (`c`) or a relation (`t`), by its names."""
    return {
        (d["table"], d.get("column", "")): d["text"]
        for _, (cypher, *_rest), params in graph.writes if f"SET {node}.definition = " in cypher
        for d in params["definitions"]
    }


@pytest.fixture(scope="module")
def declared(tmp_path_factory: pytest.TempPathFactory) -> tuple[StepRun, dict[str, Any]]:
    prepared, returned = prepare_declared_step(tmp_path_factory.mktemp("definitions")), {}
    run_step(prepared, lambda step: returned.update(
        counts=_step(step.graph, step.connector, step.config)))
    return prepared, returned


def test_a_bound_entitys_definitions_land_on_its_columns(
    declared: tuple[StepRun, dict[str, Any]],
) -> None:
    prepared, returned = declared

    columns = _written(prepared.built(), "c")

    assert columns[("crate_head", "crate_no")] == "the crate_no of the record"
    assert columns[("crate_line", "line_qty")] == "the line_qty of the record"
    described = {
        a.subject_ref: a.payload["value"] for a in prepared.graph.assertions
        if a.predicate == AssertionPredicate.HAS_DESCRIPTION
    }
    assert described == {prepared.refs[key]: text for key, text in columns.items()}
    assert returned["counts"].columns == len(columns)


def test_a_definition_whose_entity_resolves_to_no_relation_lands_on_no_column(
    declared: tuple[StepRun, dict[str, Any]],
) -> None:
    """An entity in no accepted join, and one that two joins bind to two relations; the tie
    decoy holds every column name of the bound relation."""
    prepared, returned = declared

    columns = _written(prepared.built(), "c")

    assert {table for table, _ in columns} == BOUND
    unresolved = sum(len(e.properties) for e in DICTIONARY_ENTRIES if e.relation not in BOUND)
    # One more: the bound relation holds no column of the misspelled property's name.
    assert ("crate_head", "crate_class") not in columns
    assert returned["counts"].unplaced == unresolved + 1


def test_a_card_that_only_repeats_the_source_name_defines_no_relation(
    declared: tuple[StepRun, dict[str, Any]],
) -> None:
    prepared, returned = declared

    assert _written(prepared.built(), "t") == {}
    assert returned["counts"].tables == 0


def test_with_no_dictionary_the_step_writes_nothing_and_reads_no_warehouse(
    declared: tuple[StepRun, dict[str, Any]],
) -> None:
    prepared, _ = declared
    graph, connector = StepGraph(list(prepared.graph.columns), []), MagicMock()
    config = prepared.config.model_copy(update={"concept_spec": None, "concept_staging": None})

    counts = _step(graph, connector, config)

    assert (counts.columns, counts.tables, counts.unplaced) == (0, 0, 0)
    assert graph.writes == [] and graph.assertions == []
    assert connector.mock_calls == []


def test_an_entity_named_as_a_relation_defines_it_and_its_columns(
    declared: tuple[StepRun, dict[str, Any]],
) -> None:
    prepared, _ = declared
    graph, connector = StepGraph(list(prepared.graph.columns), []), MagicMock()
    dictionary = Dictionary("neutral", (), {}, {}, [], entities=(
        DictionaryEntity("neutral.tray_stock", ("tray_no", "tray_kind"),
                         (("tray_kind", "the kind of tray"),), "trays held in stock"),
        DictionaryEntity("neutral.tray_shelf", ("tray_kind",),
                         (("tray_kind", "the kind a shelf takes"),), "shelves of trays"),
    ))

    with patch("sema.pipeline.definitions.read_dictionary", return_value=dictionary):
        counts = _step(graph, connector, prepared.config)

    assert _written(graph, "c") == {("tray_stock", "tray_kind"): "the kind of tray"}
    assert _written(graph, "t") == {("tray_stock", ""): "trays held in stock"}
    assert (counts.columns, counts.tables, counts.unplaced) == (1, 1, 2)
    column_ref = prepared.refs[("tray_stock", "tray_kind")]
    assert sorted(a.subject_ref for a in graph.assertions) == [
        column_ref.rsplit("/", 1)[0], column_ref]
    assert connector.mock_calls == []


def test_the_import_keeps_each_definition_and_no_card_that_repeats_the_source_name() -> None:
    from sema.pipeline.dictionary_import_utils import _entity_record

    entities, _, _ = _entity_record([
        {"qualified_name": "neutral.shelf", "context_card": {"description": "one row per shelf"},
         "properties": [{"name": "shelf_no", "definition": "the number on the shelf"},
                        {"name": "bay"}, {"name": "tier", "definition": "  "}]},
        {"qualified_name": "neutral.tray_shelf", "properties": [],
         "context_card": {"description": "Tray Shelf", "curated_synonyms": ["Tray Shelf"]}},
    ])

    assert entities[0].properties == ("shelf_no", "bay", "tier")
    assert entities[0].definitions == (("shelf_no", "the number on the shelf"),)
    assert [e.description for e in entities] == ["one row per shelf", None]


def _defined_row() -> dict[str, Any]:
    row = mapping_row("hull_rev", table_definition="one row per revision\nof a hull")
    row["columns"] = [
        {**c, "definition": "the band of paint,\n by colour"} if c["column"] == "paint_band" else c
        for c in row["columns"]
    ]
    return row


def test_definitions_in_the_graph_reach_the_context_on_one_line_each() -> None:
    text = "\n".join(context(MappingGraph({"Hull": [_defined_row()]}, ["Hull"]), QUESTION))

    assert "paint_band (type: string; definition: the band of paint, by colour)" in text
    assert f"TABLE DEFINITIONS:\n  {fqn('hull_rev')}: one row per revision of a hull" in text


def test_a_graph_with_no_definition_renders_no_definition() -> None:
    graph = MappingGraph({"Hull": [mapping_row("hull_rev")]}, ["Hull"])

    text = "\n".join(context(graph, QUESTION))

    assert "definition" not in text.lower()


def test_the_read_names_the_properties_the_step_writes_under_the_keys_the_context_reads() -> None:
    query = CypherQueries.resolve_physical_mapping()

    assert "definition: c.definition" in query
    assert "t.definition AS table_definition" in query


def _budget_sco(defined: bool) -> SemanticContextObject:
    """Every section the prompt cuts today, with more governed values than the first cut
    keeps; `defined` adds one column definition and one relation definition."""
    sco = identity_sco().model_copy(deep=True)
    sco.entities[0].description = "a hull under revision"
    sco.governed_values = [GovernedValue(
        property_name="rig type", column="rig_type", table="hull_rev",
        values=[{"code": f"R{n}", "label": f"rig {n}"} for n in range(7)],
    )]
    sco.metrics = [ResolvedMetric(name="hull count", formula="COUNT(DISTINCT hull_no)",
                                  provenance=PROVENANCE)]
    sco.ancestry = [AncestryTerm(code="R1", label="rig 1", parent_code="R0")]
    if defined:
        sco.entities[0].properties[0].description = "the kind of rig the hull carries"
        sco.physical_assets[0].definition = "one row per revision of a hull"
    return sco


def test_an_over_budget_prompt_drops_the_definitions_before_any_other_section() -> None:
    question, roomy = "Which hull?", 10**6
    bare = build_sql_prompt(_budget_sco(defined=False), question, max_chars=roomy)
    full = build_sql_prompt(_budget_sco(defined=True), question, max_chars=roomy)
    assert "definition: the kind of rig the hull carries" in full
    assert "TABLE DEFINITIONS:" in full and len(full) > len(bare)

    cut = build_sql_prompt(_budget_sco(defined=True), question, max_chars=len(full) - 1)

    assert cut == bare
    for kept in ("ENTITY CONTEXT:", "'R6' (rig 6)", "METRIC DEFINITIONS:", "TERM HIERARCHY:",
                 "label: rig_kind.rig_title", "KEYS AND ENTITIES:", "DIALECT NOTES"):
        assert kept in cut, kept
