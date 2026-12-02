"""The one-row check: a statement that reads a relation holding several rows per entity,
without reducing it to one row per entity key, is sent back once with a conditional hint.

Every case runs under two dialects, one of which has no QUALIFY clause.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer, SQLPlan
from sema.consumers.nl2sql.one_row import one_row_rejections
from sema.models.context import (
    PhysicalAsset,
    Provenance,
    ResolvedEntity,
    SemanticContextObject,
)
from sema.models.target.identity import EntityIdentity, ResolvedAttribute, ResolutionRule

pytestmark = pytest.mark.unit

DIALECTS = ["duckdb", "postgres"]
EVENTS, SCANS = "fixcat.shop.shipment_event", "fixcat.shop.parcel_scan"
COUNT_ROWS = "SELECT count(*) FROM shop.shipment_event"
SUM_ROWS = "SELECT sum(weight_kg) FROM shop.shipment_event"
UNLISTED = "SELECT nope FROM shop.shipment_event"
LATEST = ResolvedAttribute(column="status", rule=ResolutionRule.MAX_BY, by="recorded_at")


def _entity(name: str = "shipment", table: str = EVENTS, key: str = "shipment_id", *,
            identity: bool = True, ordered: bool = False) -> ResolvedEntity:  # fmt: skip
    rules = EntityIdentity(key_columns=(key,), attributes=(LATEST,) if ordered else ())
    return ResolvedEntity(name=name, physical_table=table, key_columns=[key],
                          provenance=Provenance(source="test", confidence=1.0),
                          identity=rules if identity else None)  # fmt: skip


def _sco(*entities: ResolvedEntity) -> SemanticContextObject:
    return SemanticContextObject(consumer="nl2sql", entities=list(entities), physical_assets=[
        PhysicalAsset(catalog="fixcat", schema="shop", table="shipment_event",
                      columns=["shipment_id", "status", "weight_kg", "recorded_at"])])


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql", [
    COUNT_ROWS,
    "SELECT status, count(shipment_id) FROM shipment_event GROUP BY status",
    "SELECT shipment_id, status FROM fixcat.shop.shipment_event",
])
def test_reading_the_relation_without_one_row_per_key_is_refused(dialect: str, sql: str) -> None:
    [message] = one_row_rejections(sql, [_entity()], dialect)
    assert EVENTS in message and "shipment_id" in message


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql", [
    "SELECT count(DISTINCT shipment_id) FROM shop.shipment_event",
    "SELECT shipment_id, max(weight_kg) FROM shop.shipment_event GROUP BY shipment_id",
    "SELECT DISTINCT shipment_id FROM shop.shipment_event",
    "SELECT count(*) FROM (SELECT shipment_id, row_number() OVER (PARTITION BY shipment_id "
    "ORDER BY recorded_at DESC) AS pick FROM shop.shipment_event) AS ranked WHERE pick = 1",
    "SELECT count(*) FROM shop.depot",
    "SELECT count(*) FROM archive.shipment_event",
    "SELECT count(*) FROM other.shop.shipment_event",
    "SELECT FROM WHERE (((",
])
def test_one_row_per_key_other_relations_and_unparsable_pass(dialect: str, sql: str) -> None:
    assert one_row_rejections(sql, [_entity()], dialect) == []


@pytest.mark.parametrize("sql", [
    "SELECT * FROM shop.shipment_event QUALIFY row_number() OVER "
    "(PARTITION BY shipment_id ORDER BY recorded_at DESC) = 1",
    "SELECT arg_max(status, recorded_at) FROM shop.shipment_event",
])
def test_a_dialect_with_its_own_one_row_forms_passes_them(sql: str) -> None:
    assert one_row_rejections(sql, [_entity()], "duckdb") == []


@pytest.mark.parametrize("dialect", DIALECTS)
def test_with_no_entity_identity_nothing_is_refused_and_no_call_is_added(dialect: str) -> None:
    assert one_row_rejections(COUNT_ROWS, [_entity(identity=False)], dialect) == []
    assert one_row_rejections(COUNT_ROWS, [], dialect) == []
    llm = _llm(COUNT_ROWS)
    plan = _plan(llm, dialect, _sco(_entity(identity=False)))
    assert (plan.valid, plan.attempts, llm.invoke.call_count) == (True, 1, 1)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_the_remedy_is_named_only_for_counting_or_listing_the_entity(dialect: str) -> None:
    [message] = one_row_rejections(SUM_ROWS, [_entity()], dialect)
    assert "Only if the question counts or lists shipment" in message
    assert "send the same statement again" in message


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_key_with_no_ordering_rule_is_never_offered_a_row_pick(dialect: str) -> None:
    [message] = one_row_rejections(COUNT_ROWS, [_entity()], dialect)
    assert "count distinct shipment_id or group by shipment_id" in message
    assert not any(word in message.upper() for word in ("ROW_NUMBER", "QUALIFY", "ORDER BY"))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_discovered_ordering_rule_offers_the_pick_it_orders(dialect: str) -> None:
    [message] = one_row_rejections(COUNT_ROWS, [_entity(ordered=True)], dialect)
    assert ("ROW_NUMBER() OVER (PARTITION BY shipment_id ORDER BY recorded_at DESC)"
            in message)
    assert "count distinct shipment_id" in message and "QUALIFY" not in message.upper()


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_refusal_names_only_the_relation_read_whole_and_its_own_key(dialect: str) -> None:
    sql = ("SELECT e.shipment_id, count(*) FROM shop.shipment_event e JOIN shop.parcel_scan p "
           "ON p.shipment_id = e.shipment_id GROUP BY e.shipment_id")
    entities = [_entity(ordered=True), _entity("parcel", SCANS, "parcel_id")]
    [message] = one_row_rejections(sql, entities, dialect)
    assert SCANS in message and "parcel_id" in message
    assert "shipment" not in message and "recorded_at" not in message


def _llm(*statements: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.side_effect = [MagicMock(content=s) for s in statements]
    return llm


def _plan(llm: MagicMock, dialect: str, sco: SemanticContextObject | None = None,
          runtime: Any = None, **consumer: Any) -> SQLPlan:  # fmt: skip
    return NL2SQLConsumer(dialect=dialect, **consumer).plan(
        ConsumerRequest(question="total weight?", operation="plan"), sco or _sco(_entity()),
        ConsumerDeps(llm=llm, sql_runtime=runtime))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_sum_over_rows_sent_again_unchanged_is_accepted(dialect: str) -> None:
    llm, runtime = _llm(SUM_ROWS, SUM_ROWS), MagicMock()
    plan = _plan(llm, dialect, runtime=runtime)
    assert (plan.valid, plan.sql, plan.attempts) == (True, SUM_ROWS, 2)
    assert [a.step for a in plan.history] == ["one_row", None]
    repair = str(llm.invoke.call_args_list[1].args[0])
    assert SUM_ROWS in repair and plan.history[0].errors[0] in repair
    assert "Please fix" not in repair
    runtime.explain.assert_called_once_with(SUM_ROWS)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_the_check_never_fires_on_the_last_attempt(dialect: str) -> None:
    plan = _plan(_llm(UNLISTED, UNLISTED, COUNT_ROWS), dialect)
    assert (plan.valid, plan.sql) == (True, COUNT_ROWS)
    assert [a.step for a in plan.history] == ["validation", "validation", None]
    alone = _llm(COUNT_ROWS)
    plan = _plan(alone, dialect, max_repairs=0)
    assert (plan.valid, plan.attempts, alone.invoke.call_count) == (True, 1, 1)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_the_check_fires_once_for_a_question(dialect: str) -> None:
    other = "SELECT status, count(*) FROM shop.shipment_event GROUP BY status"
    plan = _plan(_llm(COUNT_ROWS, other), dialect)
    assert (plan.valid, plan.sql) == (True, other)
    assert [a.step for a in plan.history] == ["one_row", None]
