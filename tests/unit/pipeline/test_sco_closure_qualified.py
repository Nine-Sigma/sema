"""Done-when 1.1 by qualified name: a twin in a second schema and a table with no catalog.

The cases run over the neutral stand-in graph of `test_sco_closure`. No model is called.
"""

from __future__ import annotations

from typing import Any

import pytest

from sema.graph.queries import CypherQueries
from tests.unit.pipeline.test_sco_closure import (
    PAIR_QUESTION,
    Join,
    Table,
    assert_closed,
    assets,
    context,
    joined,
    workshop,
)

pytestmark = pytest.mark.unit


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


def test_a_table_with_no_catalog_reached_by_an_alias_is_listed_once() -> None:
    graph = workshop()
    graph.catalog = None
    answer = graph.run_query
    alias = {"text": "receptacle", "target_name": "Bin", "confidence": 0.9, "status": "auto"}

    def run_query(query: str, **p: Any) -> list[dict[str, Any]]:
        if query == CypherQueries.lexical_search_aliases():
            return [{"node": alias}] if p["token"] == "receptacle" else []
        if query == CypherQueries.dereference_alias():
            return [{"target_name": "Bin", "target_labels": ["Entity"]}]
        return answer(query, **p)

    graph.run_query = run_query  # type: ignore[method-assign]
    sco = context(graph, "Which receptacle items are fragile?")

    tables = [(a.schema, a.table) for a in sco.physical_assets]
    assert tables.count(("main", "bin")) == 1, tables
