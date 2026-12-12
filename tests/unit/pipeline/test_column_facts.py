"""F2: two column facts counted on the data reach the graph and the context, with no model.

(a) Each column's NULL share and each numeric-typed column's zero share, from one statement per
relation. (b) Each numeric column that holds one value on every row of an entity, for each
stated entity key that several rows of the relation share, from one statement per relation and
key. The step runs over neutral relations in DuckDB through the real connector; the graph is a
stand-in that also answers the key read. Every expected number is derived from the rows here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.graph.queries import CypherQueries
from sema.models.config import BuildConfig, DuckDBConfig
from sema.models.context import SemanticContextObject
from sema.models.extraction import ExtractedColumn
from tests.support.connector_fixture_identity import (
    IDENTITY_CATALOG,
    IDENTITY_SCHEMA,
    IdentityTable,
    write_identity_database,
)
from tests.support.connector_fixture_identity_runs import StepGraph, fixture_connector
from tests.unit.pipeline.test_definitions import _budget_sco
from tests.unit.pipeline.test_identity_context import (
    QUESTION,
    MappingGraph,
    context,
    mapping_row,
    table_line,
)

pytestmark = pytest.mark.unit

_INT, _TEXT = "INTEGER", "VARCHAR"
# Several lines per parcel. The fee repeats on every line of a parcel and the weight does not;
# one parcel's bonus is a value on one line and NULL on the other; two lines have no parcel
# and differ in fee. The note is text that spells a zero.
PARCEL_LINE = IdentityTable(
    "parcel_line",
    (("line_no", _INT), ("parcel_no", _INT), ("parcel_fee", _INT), ("line_weight", _INT),
     ("line_bonus", _INT), ("line_note", _TEXT)),
    ((1, 1, 40, 0, 5, "0"), (2, 1, 40, 3, None, None), (3, 2, 55, 0, 7, "ok"),
     (4, 2, 55, 4, 7, None), (5, 3, 60, 2, 9, "0"), (6, None, 70, 1, 1, "x"),
     (7, None, 80, 0, 1, "y")),
)
# One row per depot; two rows have no depot and hold one capacity.
DEPOT = IdentityTable(
    "depot", (("depot_no", _INT), ("depot_cap", _INT), ("depot_zone", _TEXT)),
    ((1, 10, "N"), (2, 20, "S"), (3, 30, "N"), (None, 50, "S"), (None, 50, "N")),
)
# No entity key is discovered on the first; the second's is graded open.
CRATE_LOG = IdentityTable("crate_log", (("log_no", _INT), ("crate_tare", _INT)),
                          ((1, 0), (2, 5)))
BIN_SHELF = IdentityTable("bin_shelf", (("shelf_no", _INT), ("bin_no", _INT), ("bin_cap", _INT)),
                          ((1, 1, 9), (2, 1, 9), (3, 2, 4)))
RELATIONS = (PARCEL_LINE, DEPOT, CRATE_LOG, BIN_SHELF)


def _key(table: str, entity: str, column: str, verification: str) -> dict[str, Any]:
    return {"schema": IDENTITY_SCHEMA, "table": table, "entity": entity,
            "key_columns": [column], "verification": verification}


# Two entities share one key of one relation: one statement decides both.
KEYS = [
    _key("parcel_line", "Shipment", "parcel_no", "supported"),
    _key("parcel_line", "Parcel", "parcel_no", "proven"),
    _key("depot", "Depot", "depot_no", "proven"),
    _key("bin_shelf", "Bin", "bin_no", "open"),
]


@dataclass
class KeyedGraph(StepGraph):
    """Answers the entity key read from `keys`."""

    keys: list[dict[str, Any]] = field(default_factory=list)

    def _run_read(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        if "key_schemas" in params:
            return list(self.keys)
        return super()._run_read(cypher, **params)


@dataclass
class Run:
    graph: KeyedGraph
    statements: list[str]
    counts: Any

    def facts(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Each column's written facts, by relation and column."""
        return {
            (f["table"], f["column"]): f
            for _, (cypher, *_rest), params in self.graph.writes
            if "SET c.null_share = f.null_share, c.zero_share = f.zero_share, "
               "c.constant_per = f.constant_per" in cypher
            for f in params["facts"]
        }

    def grouped(self) -> list[str]:
        return [sql for sql in self.statements if "GROUP BY" in sql]


def _no_model(*_: Any, **__: Any) -> Any:
    pytest.fail("the column facts step asked for a model client")


def _as_read(columns: list[ExtractedColumn]) -> list[ExtractedColumn]:
    return columns


def _run(directory: Path, keys: list[dict[str, Any]],
         times_out: Callable[[str], bool] = lambda _: False,
         alter: Callable[[list[ExtractedColumn]], list[ExtractedColumn]] = _as_read,
         **config: Any) -> Run:
    """`alter` changes the graph's columns, each read from the warehouse and given a ref."""
    from sema.pipeline.column_facts import run_column_facts

    database = write_identity_database(directory, RELATIONS)
    reader = fixture_connector(database)
    try:
        columns = alter([
            replace(c, ref=f"ref/{c.table_name}/{c.name}") for table in RELATIONS
            for c in reader.extract_columns_dto(IDENTITY_CATALOG, IDENTITY_SCHEMA, table.name)
        ])
    finally:
        reader.close()
    statements: list[str] = []
    connector = fixture_connector(database, lambda sql: bool(statements.append(sql)) or
                                  times_out(sql))
    graph = KeyedGraph(columns, [], keys=keys)
    settings = BuildConfig(source="duckdb", catalog=IDENTITY_CATALOG, schemas=[IDENTITY_SCHEMA],
                           duckdb=DuckDBConfig(path=str(database)), skip_embeddings=True, **config)
    try:
        with patch("sema.pipeline.build.LLMClientFactory.create", _no_model):
            counts = run_column_facts(graph, connector, settings,  # type: ignore[arg-type]
                                      [IDENTITY_SCHEMA], "run-1")
    finally:
        connector.close()
    return Run(graph, statements, counts)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return _run(tmp_path_factory.mktemp("column_facts"), KEYS)


def _share(table: IdentityTable, column: str, hit: Callable[[Any], bool]) -> float:
    values = [row[table.column_names.index(column)] for row in table.rows]
    return sum(hit(v) for v in values) / len(values)


def test_each_column_gets_its_null_share_and_each_numeric_column_its_zero_share(
    run: Run,
) -> None:
    facts = run.facts()

    for table in RELATIONS:
        for column, kind in table.columns:
            fact = facts[(table.name, column)]
            assert fact["null_share"] == _share(table, column, lambda v: v is None), column
            zeros = _share(table, column, lambda v: v == 0) if kind == _INT else None
            assert fact["zero_share"] == zeros, column
    assert facts[("parcel_line", "line_weight")]["zero_share"] == 3 / 7


def test_a_text_column_gets_a_null_share_and_no_zero_comparison(run: Run) -> None:
    fact = run.facts()[("parcel_line", "line_note")]

    assert (fact["null_share"], fact["zero_share"]) == (2 / 7, None)
    assert any('"line_weight" = 0' in sql for sql in run.statements)
    assert not any('"line_note" = 0' in sql for sql in run.statements)


def test_a_numeric_column_that_repeats_on_every_row_of_an_entity_names_each_entity(
    run: Run,
) -> None:
    """Only the fee: the weight differs within a parcel, the bonus is a value beside a NULL in
    one parcel, and the lines with no parcel belong to none."""
    constant = {column: fact["constant_per"] for (table, column), fact in run.facts().items()
                if table == "parcel_line"}

    assert constant.pop("parcel_fee") == ["Parcel", "Shipment"]
    assert set(constant.values()) == {None}, constant


def test_a_relation_with_one_row_per_key_gets_no_note(run: Run) -> None:
    """The two rows with no depot hold one capacity; they are rows of no depot."""
    assert {f["constant_per"] for (table, _), f in run.facts().items() if table == "depot"} == {
        None}
    assert sum('"depot"' in sql for sql in run.grouped()) == 1


@pytest.mark.parametrize("relation", ["crate_log", "bin_shelf"])
def test_a_relation_with_no_stated_key_gets_no_statement_for_it(run: Run, relation: str) -> None:
    assert not any(f'"{relation}"' in sql for sql in run.grouped())
    assert {f["constant_per"] for (table, _), f in run.facts().items() if table == relation} == {
        None}


def test_each_count_is_issued_once_one_per_relation_and_one_per_relation_and_key(
    run: Run,
) -> None:
    assert len(run.statements) == len(set(run.statements)) == len(RELATIONS) + 2
    assert len(run.grouped()) == 2
    assert (run.counts.columns, run.counts.constant, run.counts.undecided) == (
        sum(len(t.columns) for t in RELATIONS), 1, 0)


def test_an_undecided_relation_scan_writes_no_fact_for_the_relation(tmp_path: Path) -> None:
    run = _run(tmp_path, KEYS, lambda sql: '"depot"' in sql)

    assert not [key for key in run.facts() if key[0] == "depot"]
    assert ("parcel_line", "parcel_fee") in run.facts()
    assert not any('"depot"' in sql for sql in run.grouped())
    assert run.counts.undecided == 1


def test_an_undecided_key_scan_writes_no_note(tmp_path: Path) -> None:
    run = _run(tmp_path, KEYS, lambda sql: "GROUP BY" in sql and '"parcel_line"' in sql)

    fact = run.facts()[("parcel_line", "parcel_fee")]
    assert (fact["null_share"], fact["constant_per"]) == (0.0, None)
    assert run.counts.undecided == 1


def test_a_column_node_with_no_ref_is_counted_in_no_statement(tmp_path: Path) -> None:
    """A node another write merged for a column the warehouse does not hold: naming it would
    fail the relation's one statement."""
    def with_stub(columns: list[ExtractedColumn]) -> list[ExtractedColumn]:
        (fee,) = [c for c in columns if c.name == "parcel_fee"]
        stub = replace(fee, name="parcel_stub", ref=None,
                       data_type=None)  # type: ignore[arg-type]
        return [stub, *columns]

    run = _run(tmp_path, KEYS, alter=with_stub)

    assert ("parcel_line", "parcel_stub") not in run.facts()
    assert not any("parcel_stub" in sql for sql in run.statements)
    assert run.facts()[("parcel_line", "parcel_fee")]["constant_per"] == ["Parcel", "Shipment"]
    assert run.counts.undecided == 0


def test_a_column_with_no_type_gets_a_null_share_and_no_zero_comparison(tmp_path: Path) -> None:
    def untyped(columns: list[ExtractedColumn]) -> list[ExtractedColumn]:
        return [replace(c, data_type=None) if c.name == "depot_no"  # type: ignore[arg-type]
                else c for c in columns]

    run = _run(tmp_path, KEYS, alter=untyped)

    fact = run.facts()[("depot", "depot_no")]
    assert (fact["null_share"], fact["zero_share"]) == (2 / 5, None)
    assert not any('"depot_no" = 0' in sql for sql in run.statements)
    assert run.facts()[("depot", "depot_cap")]["zero_share"] == 0.0
    assert run.counts.undecided == 0


def test_with_no_key_and_no_dictionary_the_step_counts_each_relation_once_and_no_more(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, [], concept_spec=None)

    assert len(run.statements) == len(RELATIONS) and run.grouped() == []
    assert {f["constant_per"] for f in run.facts().values()} == {None}
    assert run.facts()[("crate_log", "crate_tare")]["zero_share"] == 0.5


def test_with_data_reads_off_or_no_relation_the_step_reads_and_writes_nothing(
    run: Run,
) -> None:
    from sema.pipeline.column_facts import run_column_facts

    settings = BuildConfig(source="duckdb", catalog=IDENTITY_CATALOG, schemas=[IDENTITY_SCHEMA])
    cases = [
        (KeyedGraph(list(run.graph.columns), [], keys=KEYS),
         settings.model_copy(update={"enable_fk_detection": False})),
        (KeyedGraph([], [], keys=KEYS), settings),
    ]
    for graph, config in cases:
        connector = MagicMock()

        counts = run_column_facts(graph, connector, config,  # type: ignore[arg-type]
                                  [IDENTITY_SCHEMA], "run-1")

        assert (counts.columns, counts.constant, counts.undecided) == (0, 0, 0)
        assert graph.writes == [] and connector.mock_calls == []


def test_the_reads_name_what_the_writes_set() -> None:
    mapping = CypherQueries.resolve_physical_mapping()
    keys = CypherQueries.keyed_entity_edges()

    assert ("null_share: c.null_share, zero_share: c.zero_share, "
            "constant_per: c.constant_per") in mapping
    assert "r.key_columns AS key_columns" in keys and "r.verification AS verification" in keys
    assert "e.name AS entity" in keys and "$key_schemas" in keys


def _counted_row(**facts: dict[str, Any]) -> dict[str, Any]:
    row = mapping_row("hull_rev")
    row["columns"] = [{**c, **facts.get(c["column"], {})} for c in row["columns"]]
    return row


def test_facts_in_the_graph_reach_their_column_as_notes() -> None:
    row = _counted_row(
        hull_no={"null_share": 0.0, "zero_share": 0.43, "constant_per": ["Hull"]},
        rev_no={"null_share": 0.14, "zero_share": 0.0},
        keel_class={"null_share": 0.001}, paint_band={"null_share": 0.999},
    )

    line = table_line(context(MappingGraph({"Hull": [row]}, ["Hull"]), QUESTION), "hull_rev")

    assert ("hull_no (type: string; 0 in 43% of rows; one value per Hull, repeated on each of "
            "its rows)" in line)
    assert "rev_no (type: string; NULL in 14% of rows)" in line
    assert "keel_class (type: string; NULL in under 1% of rows)" in line
    assert "paint_band (type: string; NULL in over 99% of rows)" in line


def test_a_share_of_zero_renders_no_note() -> None:
    row = _counted_row(hull_no={"null_share": 0.0, "zero_share": 0.0})

    line = table_line(context(MappingGraph({"Hull": [row]}, ["Hull"]), QUESTION), "hull_rev")

    assert "(" not in line.replace(" (type: string)", "")


def _prompt(defined: bool, counted: bool, max_chars: int = 10**6) -> str:
    sco: SemanticContextObject = _budget_sco(defined)
    if counted:
        rig_type = sco.entities[0].properties[0]
        rig_type.null_share, rig_type.zero_share, rig_type.constant_per = 0.25, 0.5, ["Hull"]
    return build_sql_prompt(sco, "Which hull?", max_chars=max_chars)


def test_an_over_budget_prompt_drops_definitions_then_the_facts_then_any_other_section() -> None:
    full, counted, bare = _prompt(True, True), _prompt(False, True), _prompt(False, False)
    assert "NULL in 25% of rows; 0 in 50% of rows; one value per Hull" in counted
    assert len(full) > len(counted) > len(bare)

    assert _prompt(True, True, max_chars=len(full) - 1) == counted
    assert _prompt(True, True, max_chars=len(counted) - 1) == bare
    for kept in ("ENTITY CONTEXT:", "'R6' (rig 6)", "METRIC DEFINITIONS:", "TERM HIERARCHY:",
                 "label: rig_kind.rig_title", "KEYS AND ENTITIES:", "DIALECT NOTES"):
        assert kept in bare, kept
