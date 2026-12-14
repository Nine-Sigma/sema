"""Unit P3a, node S: one dialect seam between the builders and the warehouse.

Builders write DuckDB SQL for every provider. ``RelationProvider(..., dialect=...)`` takes the
warehouse dialect from ``connector.sql_dialect``; ``quote`` uses ``quote_ident`` for every
provider; ``query`` transpiles a warehouse statement ``read="duckdb"`` to that dialect, and a
staging statement runs as written. The transpiled warehouse SQL keeps the parse tree of the
backtick SQL at ab64e21 (``p3a_frozen_env``, ``p3a_frozen_more_env``), apart from the
reviewed differences listed there. ``check_hierarchy`` and ``check_paths`` are rewritten by
B1 and only parse here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import sqlglot
from sqlglot import exp

from sema.binding.importer_utils import select_sql
from sema.intake.land.relations import RelationProvider
from tests.unit.intake.p3a_env import (
    REWRITTEN,
    STAGING_REF,
    WAREHOUSE_REF,
    Recorder,
    ledger_statements,
    make_ledger,
    make_stages,
    recursive_distinct_unions,
    staging_mock,
    statements,
    tools_for,
)
from tests.unit.intake import p3a_frozen_env as frozen
from tests.unit.intake.p3a_frozen_more_env import (
    MORE_REVIEWED_SQL,
    MORE_STAGING_SQL,
    MORE_WAREHOUSE_SQL,
)
from tests.unit.intake.warehouse_env import CATALOG, SCHEMA, FakeConnector, schema_metadata

pytestmark = pytest.mark.unit

ODD_IDENTIFIERS = ['we"ird', "we`ird", 'mixed`"both']
WAREHOUSE_SQL = {**frozen.WAREHOUSE_SQL, **MORE_WAREHOUSE_SQL}
STAGING_SQL = {**frozen.STAGING_SQL, **MORE_STAGING_SQL}
REVIEWED_SQL = {**frozen.REVIEWED_SQL, **MORE_REVIEWED_SQL}


def _warehouse(dialect: str, recorder: Recorder) -> Any:
    provider: Any = RelationProvider
    return provider(warehouse=recorder, staging=None, dialect=dialect)


def _trees(statements_: list[str]) -> list[exp.Expression]:
    return [sqlglot.parse_one(sql, read="databricks") for sql in statements_]


def _identifiers(sql: str, dialect: str) -> list[str]:
    return [i.name for i in sqlglot.parse_one(sql, read=dialect).find_all(exp.Identifier)]


# parse trees


@pytest.mark.parametrize("name", sorted(WAREHOUSE_SQL))
def test_warehouse_sql_keeps_the_base_parse_tree(name: str) -> None:
    recorder = Recorder()
    issued = statements(_warehouse("databricks", recorder), WAREHOUSE_REF, recorder)[name]

    expected = REVIEWED_SQL[name][0] if name in REVIEWED_SQL else WAREHOUSE_SQL[name]
    assert _trees(issued) == _trees(expected), issued


def test_every_reviewed_difference_names_a_frozen_scenario_and_a_reason() -> None:
    assert set(REVIEWED_SQL) <= set(WAREHOUSE_SQL)
    assert all(reason for _, reason in REVIEWED_SQL.values())


def test_every_warehouse_statement_parses_with_no_recursive_distinct_union() -> None:
    recorder = Recorder()
    issued = statements(_warehouse("databricks", recorder), WAREHOUSE_REF, recorder)

    assert set(issued) - REWRITTEN == set(WAREHOUSE_SQL)
    found = {n: u for n, s in issued.items() if (u := [
        x for sql in s for x in recursive_distinct_unions(sql, "databricks")])}
    assert found == {}


# staging


@pytest.mark.parametrize("name", sorted(set(STAGING_SQL) - {"list_relations", "fill_down_sql"}))
def test_staging_sql_is_unchanged(name: str) -> None:
    recorder = Recorder()
    provider = RelationProvider(warehouse=None, staging=staging_mock(recorder))

    assert statements(provider, STAGING_REF, recorder)[name] == STAGING_SQL[name]


def test_staging_runs_as_written_beside_a_warehouse_dialect() -> None:
    recorder = Recorder()
    build: Any = RelationProvider
    provider = build(warehouse=MagicMock(), staging=staging_mock(recorder), dialect="databricks")

    issued = statements(provider, STAGING_REF, recorder)

    assert {n: s for n, s in issued.items() if n in STAGING_SQL} == {
        n: s for n, s in STAGING_SQL.items() if n in issued
    }


def test_staging_listing_and_fill_down_are_unchanged() -> None:
    from sema.binding.spec_sections import RelationRef
    from sema.intake.structure.views.fill_down_utils import fill_down_sql

    recorder = Recorder(respond=lambda sql: [("items", None)] if "duckdb_tables" in sql
                        else [(5,)])
    provider = RelationProvider(warehouse=None, staging=staging_mock(recorder))
    tools_for(provider, STAGING_REF).list_relations("staging", "land")
    view = RelationRef(provider="staging", name="land.items_filled")

    assert recorder.issued == STAGING_SQL["list_relations"]
    assert [fill_down_sql(provider, STAGING_REF, view, ["label", "rank"])] == STAGING_SQL[
        "fill_down_sql"
    ]


# quoting


def test_quote_uses_quote_ident_for_every_provider() -> None:
    provider = RelationProvider(warehouse=Recorder(), staging=MagicMock())

    assert provider.quote(WAREHOUSE_REF, "a`b") == '"a`b"'
    assert provider.quote(STAGING_REF, 'a"b') == '"a""b"'


@pytest.mark.parametrize("identifier", ODD_IDENTIFIERS)
def test_an_odd_identifier_reaches_the_warehouse_correctly_quoted(identifier: str) -> None:
    recorder = Recorder(respond=lambda sql: [(1,)])
    provider = _warehouse("databricks", recorder)

    provider.query(WAREHOUSE_REF)(select_sql(provider, WAREHOUSE_REF, [identifier]))
    tools_for(provider, WAREHOUSE_REF).count_distinct(WAREHOUSE_REF, [identifier])

    for sql in recorder.issued:
        assert _identifiers(sql, "databricks").count(identifier) >= 1, sql


def test_a_provider_with_no_dialect_runs_warehouse_sql_as_written() -> None:
    recorder = Recorder(respond=lambda sql: [])
    provider = RelationProvider(warehouse=recorder, staging=None)

    provider.query(WAREHOUSE_REF)('SELECT "a" FROM "sch"."items"')

    assert recorder.issued == ['SELECT "a" FROM "sch"."items"']


# postgres


def test_every_statement_renders_and_parses_for_postgres() -> None:
    recorder = Recorder()
    issued = statements(_warehouse("postgres", recorder), WAREHOUSE_REF, recorder)

    for name, sqls in issued.items():
        for sql in sqls:
            assert "`" not in sql, name
            sqlglot.parse_one(sql, read="postgres")
            assert recursive_distinct_unions(sql, "postgres") == [], name


# the ledger and the memo


def test_the_ledger_records_the_statement_that_runs(tmp_path: Path) -> None:
    recorder = Recorder(respond=lambda sql: [(5,)])
    ledger = make_ledger(tmp_path)

    tools_for(_warehouse("databricks", recorder), WAREHOUSE_REF, ledger=ledger).count_rows(
        WAREHOUSE_REF
    )

    assert recorder.issued == ["SELECT COUNT(*) FROM `sch`.`items`"]
    assert ledger_statements(ledger) == recorder.issued


def test_the_memo_keys_on_the_duckdb_text(tmp_path: Path) -> None:
    recorder = Recorder(respond=lambda sql: [(5,)])
    memo: dict[Any, Any] = {}
    tools = tools_for(_warehouse("databricks", recorder), WAREHOUSE_REF,
                      ledger=make_ledger(tmp_path), memo=memo)

    tools.count_rows(WAREHOUSE_REF)

    assert list(memo) == [("warehouse", 'SELECT COUNT(*) FROM "sch"."items"')]


# the constructors take the connector's dialect


def test_stages_give_the_provider_the_connector_dialect(tmp_path: Path) -> None:
    stages = make_stages(tmp_path, warehouse=MagicMock(sql_dialect="databricks"))

    assert stages.provider.dialect == "databricks"
    stages.close()


def test_warehouse_land_gives_the_provider_the_connector_dialect(tmp_path: Path) -> None:
    from sema.intake.land.loaders.warehouse import land_warehouse

    connector = FakeConnector(schema_metadata(), query=lambda sql: [(3,)])
    connector.sql_dialect = "postgres"

    land_warehouse(connector, catalog=CATALOG, schema=SCHEMA, ledger=make_ledger(tmp_path))

    assert connector.queries
    assert not [sql for sql in connector.queries if "`" in sql]
