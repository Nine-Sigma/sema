"""Equal-name joins on full containment, null-aware uniqueness and cardinality (unit P2-08 core).

The routing and the Join Judge are in `test_join_judge.py`; here a lone survivor on its table pair
needs no Judge, a both-repeating one is admitted only on a mocked `join`.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pytest

from sema.connectors.duckdb import DuckDBConnector
from sema.engine.join_detector import TIER_1, TIER_2, JoinDetector
from sema.engine.warehouse_lookup import (
    RelationEvidence,
    WarehouseContainment,
    WarehouseProfileLookup,
    WarehouseValues,
)
from sema.graph.join_materializer_utils import normalize_fk_to_assertion
from sema.llm_client import LLMClient
from sema.log import logger
from sema.models.assertions import Assertion, AssertionPredicate, AssertionStatus
from sema.models.config import BuildConfig, DuckDBConfig
from sema.models.extraction import ExtractedColumn
from sema.pipeline.orchestrate_utils import run_fk_detection

pytestmark = pytest.mark.unit


def _schema() -> str:
    return "main"


def _col(table: str, name: str = "shared_ref") -> ExtractedColumn:
    return ExtractedColumn(
        name=name, table_name=table, catalog="g", schema=_schema(), data_type="VARCHAR",
        ref=f"duckdb://x/g/{_schema()}/{table}/{name}", semantic_type=None,
    )


class FakeEvidence:
    """`RelationEvidence.contained` keyed by (referencing table, owner table), and
    `RelationEvidence.null_rows` keyed by table; every read is recorded."""

    def __init__(
        self, counts: dict[tuple[str, str], tuple[int, int] | None],
        nulls: dict[str, int | None] | None = None,
    ) -> None:
        self.counts, self.nulls = counts, nulls or {}
        self.contained_calls: list[tuple[str, str]] = []
        self.null_calls: list[tuple[str, tuple[str, ...]]] = []

    def contained(
        self, relation: tuple[str, str], columns: Any, owner: tuple[str, str], owner_columns: Any,
    ) -> tuple[int, int] | None:
        assert list(columns) == ["shared_ref"] and list(owner_columns) == ["shared_ref"]
        self.contained_calls.append((relation[1], owner[1]))
        return self.counts.get((relation[1], owner[1]))

    def null_rows(self, relation: tuple[str, str], columns: Any) -> int | None:
        self.null_calls.append((relation[1], tuple(columns)))
        return self.nulls.get(relation[1], 0)


def _judge(verdict: str) -> Any:
    from sema.engine.join_judge import JoinJudge

    client = MagicMock()
    client.invoke.side_effect = lambda prompt, schema, **kw: schema.model_validate({"verdicts": [
        {"column": "shared_ref", "verdict": verdict, "reason": "the counts and names"}]})
    return JoinJudge(client)


def _detect(
    profiles: dict[str, tuple[int, int]], evidence: FakeEvidence, **kwargs: Any,
) -> list[Any]:
    return JoinDetector().detect(
        columns=[_col("alpha"), _col("beta")], source_schema=_schema(),
        profiles={(_schema(), t, "shared_ref"): s for t, s in profiles.items()},
        contained=evidence.contained, null_rows=evidence.null_rows, **kwargs,
    )


def _shape(out: list[Any]) -> list[tuple[str, str, int, float, str | None]]:
    return [(f.candidate.pk_table, f.candidate.fk_table, f.tier, f.confidence, f.cardinality)
            for f in out]


def _unique_alpha() -> dict[str, tuple[int, int]]:
    return {"alpha": (800, 800), "beta": (700, 4000)}


def _both_repeat() -> dict[str, tuple[int, int]]:
    return {"alpha": (700, 2000), "beta": (650, 3000)}


def test_a_unique_referenced_side_joins_at_the_floor_of_full_containment() -> None:
    evidence = FakeEvidence({("beta", "alpha"): (700, 574), ("alpha", "beta"): (800, 800)})
    assert _shape(_detect(_unique_alpha(), evidence)) == [
        ("alpha", "beta", 1, TIER_1, "one_to_many")]


def test_a_unique_side_with_nulls_is_unique_over_its_non_null_rows() -> None:
    evidence = FakeEvidence(
        {("beta", "alpha"): (700, 650), ("alpha", "beta"): (800, 650)}, nulls={"alpha": 200})
    out = _detect({"alpha": (800, 1000), "beta": (700, 4000)}, evidence)
    assert _shape(out) == [("alpha", "beta", 1, TIER_1, "one_to_many")]
    reads = [table for table, _ in evidence.null_calls]
    assert sorted(set(reads)) == ["alpha", "beta"] and len(reads) == 2


def test_a_unique_referenced_side_below_the_floor_joins_nothing() -> None:
    evidence = FakeEvidence({("beta", "alpha"): (700, 546), ("alpha", "beta"): (800, 800)})
    assert _detect(_unique_alpha(), evidence) == []


def test_no_full_containment_answer_joins_nothing_even_with_a_contained_sample() -> None:
    covered = {"sampler": lambda key: {"v1", "v2"}, "containment": lambda key, values: 2}
    assert _detect(_unique_alpha(), FakeEvidence({}), **covered) == []


def test_an_all_null_column_joins_nothing() -> None:
    referencing = FakeEvidence({("beta", "alpha"): (0, 0), ("alpha", "beta"): (800, 0)},
                               nulls={"beta": 4000})
    assert _detect({"alpha": (800, 800), "beta": (0, 4000)}, referencing) == []
    referenced = FakeEvidence({("beta", "alpha"): (700, 0), ("alpha", "beta"): (0, 0)},
                              nulls={"alpha": 800})
    assert _detect({"alpha": (0, 800), "beta": (700, 4000)}, referenced) == []


def test_two_repeating_columns_join_once_in_the_better_contained_direction() -> None:
    evidence = FakeEvidence({("alpha", "beta"): (700, 665), ("beta", "alpha"): (650, 560)})
    out = _detect(_both_repeat(), evidence, judge=_judge("join"))
    assert _shape(out) == [("beta", "alpha", 2, TIER_2, "many_to_many")]
    assert sorted(set(evidence.contained_calls)) == [("alpha", "beta"), ("beta", "alpha")]


def test_two_repeating_columns_with_no_judge_join_nothing() -> None:
    evidence = FakeEvidence({("alpha", "beta"): (700, 665), ("beta", "alpha"): (650, 560)})
    assert _detect(_both_repeat(), evidence) == []
    assert _detect(_both_repeat(), evidence, judge=_judge("reject")) == []
    assert _shape(_detect(_both_repeat(), evidence, judge=_judge("join")))[0][2] == 2


def test_on_a_tie_the_alphabetically_first_table_is_on_the_left() -> None:
    evidence = FakeEvidence({("alpha", "beta"): (700, 700), ("beta", "alpha"): (650, 650)})
    out = _detect(_both_repeat(), evidence, judge=_judge("join"))
    assert _shape(out) == [("alpha", "beta", 2, TIER_2, "many_to_many")]


def test_a_repeating_pair_below_the_floor_or_of_code_list_size_joins_nothing() -> None:
    low = FakeEvidence({("alpha", "beta"): (700, 553), ("beta", "alpha"): (650, 513)})
    assert _detect(_both_repeat(), low, judge=_judge("join")) == []
    small = FakeEvidence({("alpha", "beta"): (40, 40), ("beta", "alpha"): (650, 40)})
    assert _detect({"alpha": (40, 2000), "beta": (650, 3000)}, small, judge=_judge("join")) == []


def test_a_repeating_pair_with_one_undecided_read_joins_nothing() -> None:
    evidence = FakeEvidence({("alpha", "beta"): (700, 700), ("beta", "alpha"): None})
    assert _detect(_both_repeat(), evidence, judge=_judge("join")) == []


def test_a_pair_with_one_unique_side_keeps_that_side_referenced() -> None:
    evidence = FakeEvidence({("alpha", "beta"): (700, 630), ("beta", "alpha"): (900, 700)})
    out = _detect({"alpha": (700, 2000), "beta": (900, 900)}, evidence)
    assert _shape(out) == [("beta", "alpha", 1, TIER_1, "one_to_many")]


def test_the_detector_states_the_cardinality_in_the_join_payload() -> None:
    from sema.engine.join_detector import to_fk_assertion

    evidence = FakeEvidence({("beta", "alpha"): (700, 650), ("alpha", "beta"): (800, 650)})
    out = _detect(_unique_alpha(), evidence)
    assert to_fk_assertion(out[0], run_id="r-1").payload["cardinality"] == "one_to_many"


def test_the_cardinality_survives_the_payload_the_materializer_reads() -> None:
    payload = {"pk_table": "alpha", "pk_column": "shared_ref", "fk_table": "beta",
               "fk_column": "shared_ref", "tier": 2, "cardinality": "many_to_many"}
    stated = Assertion(
        id="a-1", subject_ref=_col("beta").ref or "", predicate=AssertionPredicate.FK_TO,
        payload=payload, object_ref=_col("alpha").ref, source="fk_detector", confidence=TIER_2,
        status=AssertionStatus.AUTO, run_id="r-1", observed_at=datetime.now(timezone.utc),
    )
    assert normalize_fk_to_assertion(stated).payload["cardinality"] == "many_to_many"


@contextmanager
def _warnings() -> Iterator[list[str]]:
    lines: list[str] = []
    handler = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        yield lines
    finally:
        logger.remove(handler)


def _refusing(failing: str) -> Any:
    def query(sql: str) -> list[tuple[Any, ...]]:
        if failing in sql:
            raise RuntimeError("read refused by secret-detail")
        return [(10,)]
    return query


def _assert_one_typed_warning(lines: list[str]) -> None:
    assert len(lines) == 1, lines
    assert "alpha" in lines[0] and "RuntimeError" in lines[0]
    assert "secret-detail" not in lines[0] and "SELECT" not in lines[0].upper()


@pytest.mark.parametrize("failing", ["COUNT(*)", "COUNT(DISTINCT"])
def test_a_failed_profile_read_logs_the_address_and_type_only(failing: str) -> None:
    with _warnings() as lines:
        assert WarehouseProfileLookup(_refusing(failing), "g")((_schema(), "alpha", "x")) is None
    _assert_one_typed_warning(lines)


def test_a_failed_containment_read_logs_the_address_and_type_only() -> None:
    with _warnings() as lines:
        check = WarehouseContainment(_refusing("SELECT"), "g")
        assert check((_schema(), "alpha", "x"), frozenset({"v1"})) is None
    _assert_one_typed_warning(lines)


def test_a_failed_value_count_logs_the_address_and_type_only() -> None:
    with _warnings() as lines:
        assert WarehouseValues(_refusing("SELECT"), "g").counts((_schema(), "alpha", "x")) is None
    _assert_one_typed_warning(lines)


def test_an_undecided_count_logs_the_address_and_type_only() -> None:
    connector = MagicMock(sql_dialect=None)
    connector.execute_query_with_columns.side_effect = RuntimeError("read refused by secret-detail")
    with _warnings() as lines:
        assert RelationEvidence(connector, "g").rows((_schema(), "alpha")) is None
    _assert_one_typed_warning(lines)


def _duckdb_case(tmp_path: Any) -> tuple[MagicMock, DuckDBConnector, BuildConfig]:
    path = str(tmp_path / "g.duckdb")
    con = duckdb.connect(path)
    con.execute("create table parent as select case when i % 10 = 0 then null else 'T'||i end "
                "as load_tag, 'P'||(i % 600) as person_ref from range(1000) r(i)")
    con.execute("create table child as select case when i % 1000 < 950 then 'T'||(i % 1000) "
                "else 'X'||(i % 1000) end as load_tag, 'P'||(i % 600) as person_ref "
                "from range(2000) r(i)")
    con.close()
    rows = [{"name": c.name, "table_name": c.table_name, "catalog": "g",
             "schema_name": _schema(), "data_type": "VARCHAR", "ref": c.ref,
             "semantic_type": None}
            for t in ("parent", "child") for c in (_col(t, "load_tag"), _col(t, "person_ref"))]
    loader = MagicMock()
    loader._run_read.return_value = rows
    config = BuildConfig(catalog="g", schemas=[_schema()], enable_fk_detection=True)
    return loader, DuckDBConnector(DuckDBConfig(path=path)), config


def _found(assertions: list[Assertion]) -> list[tuple[str, str, str]]:
    return sorted((a.payload["pk_table"], a.payload["pk_column"], a.payload["cardinality"])
                  for a in assertions)


def test_run_fk_detection_with_no_client_admits_the_null_aware_unique_join(tmp_path: Any) -> None:
    loader, connector, config = _duckdb_case(tmp_path)
    found = run_fk_detection(loader, connector, config, [_schema()], run_id="r-1")
    assert _found(found.get(_schema(), [])) == [("parent", "load_tag", "one_to_many")]


def test_run_fk_detection_asks_the_judge_once_for_the_pair(tmp_path: Any) -> None:
    loader, connector, config = _duckdb_case(tmp_path)
    reply = json.dumps({"verdicts": [
        {"column": c, "verdict": "join", "reason": "same values"}
        for c in ("load_tag", "person_ref")]})
    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema, **kw: MagicMock(**{
        "invoke.return_value": {"parsed": schema.model_validate_json(reply), "raw": None}})
    client = LLMClient(llm, retry_max_attempts=1, use_structured_output="true")
    found = run_fk_detection(loader, connector, config, [_schema()], run_id="r-1", client=client)
    assert _found(found[_schema()]) == [("child", "person_ref", "many_to_many"),
                                        ("parent", "load_tag", "one_to_many")]
    assert llm.with_structured_output.call_count == 1
