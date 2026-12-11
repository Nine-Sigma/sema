"""Unit L2d, gate item 1: an owner edge's identity reaches the context only when it is
`proven` and its relation holds no share of another relation's entity on columns within its
key; a share reaches it only when `proven`. The read rows come from the grain fixture and run
through retrieval and `prune_to_sco`, the query path's own reader.
"""

from __future__ import annotations

from typing import Any

import pytest

from sema.models.context import SemanticContextObject
from sema.pipeline.context import prune_to_sco
from sema.pipeline.retrieval import RetrievalEngine
from tests.support.connector_fixture_context import CaseEmbedder
from tests.support.connector_fixture_grain import (
    OWNERS,
    SUPPORTED_SHARE,
    fqn,
    identity,
    read_rows,
)
from tests.unit.pipeline.test_identity_context import MappingGraph

pytestmark = pytest.mark.unit

WITHHELD = ("Event Trail", "Pump Trail", "Linked Plan")


def sco(rows: dict[str, list[dict[str, Any]]], hits: list[str] | None = None,
        ) -> SemanticContextObject:
    graph = MappingGraph(rows, hits or list(rows))
    retrieved = RetrievalEngine(driver=graph, embedder=CaseEmbedder()).retrieve("Which plan?")
    return prune_to_sco(retrieved)


def entity(context: SemanticContextObject, name: str) -> Any:
    (found,) = [e for e in context.entities if e.name == name]
    return found


def asset(context: SemanticContextObject, table: str) -> Any:
    (found,) = [a for a in context.physical_assets if a.table == table]
    return found


def notes(context: SemanticContextObject) -> dict[tuple[str, str], list[str]]:
    return {(p.physical_table, p.physical_column): p.constant_per
            for e in context.entities for p in e.properties if p.constant_per}


def test_the_root_identity_is_stated_with_its_rule() -> None:
    root = entity(sco(read_rows()), "Plan")

    assert root.key_columns == ["plan_no"]
    assert root.identity == identity("Plan")
    assert root.identity is not None and root.identity.attributes


@pytest.mark.parametrize("name", WITHHELD)
def test_a_grouping_or_an_embedded_key_states_no_identity(name: str) -> None:
    withheld = entity(sco(read_rows()), name)

    assert withheld.identity is None
    assert withheld.key_columns == [] and withheld.null_key_rows is None


def test_no_column_note_names_a_withheld_entity() -> None:
    found = notes(sco(read_rows()))

    assert found, "the fixture holds column notes"
    assert not {e for named in found.values() for e in named} & set(WITHHELD), found
    assert found[(fqn("plan_rev"), "site_no")] == ["Plan"]


def test_a_proven_share_stays() -> None:
    context = sco(read_rows())

    assert [s.entity for s in asset(context, "hoist_job").shared_entities] == ["Hoist"]
    assert notes(context)[(fqn("hoist_job"), "bay_no")] == ["Hoist"]


def test_a_supported_share_goes() -> None:
    context = sco(read_rows(SUPPORTED_SHARE))

    assert asset(context, "hoist_job").shared_entities == []
    assert (fqn("hoist_job"), "bay_no") not in notes(context)


def test_proven_edges_with_no_shares_give_todays_context() -> None:
    rows = read_rows()
    context = sco(rows, ["Plan", "Hoist"])

    for name in ("Plan", "Hoist"):
        table, key, _, _ = OWNERS[name]
        (owner,) = [r for r in rows[name] if r["owner"]]
        stated = entity(context, name)
        assert stated.key_columns == list(key)
        assert stated.identity == identity(name)
        assert stated.null_key_rows == owner["null_key_rows"]
        assert asset(context, table).key_columns == owner["table_key_columns"]
        assert {p.physical_column: p.constant_per for p in stated.properties} == {
            c["column"]: c["constant_per"] or [] for c in owner["columns"]}
