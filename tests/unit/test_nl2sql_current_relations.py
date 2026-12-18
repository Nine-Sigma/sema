"""Unit L2d, 2.2: current relations. A root whose rows are versions of an entity compiles to
`cur_<root>`, the greatest-version row of each key; a child joined to it on the key and the
version compiles to `cur_<child>`, its rows at that version. A statement that reads one gets
its definition inlined before validation. Every expected row is derived from the grain
fixture's rows in Python, and every compiled relation runs on its DuckDB file.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pytest
import sqlglot

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer
from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.consumers.nl2sql.validation import validate_sql_against_sco
from sema.models.context import JoinPath, JoinPredicate, SemanticContextObject
from showcase.ontology_query_benchmark.core_s_provider import without_denied
from tests.support.connector_fixture_grain import (
    CHILD_JOINS,
    DENIED_V,
    GRAIN,
    fqn,
    identity,
    key_groups,
    read_rows,
    write_grain_database,
)
from tests.unit.pipeline.test_grain_gate import sco as read_sco

pytestmark = pytest.mark.unit

DIALECT = "duckdb"
MODULE = "sema.consumers.nl2sql.current_relations"
ROOT, CHILD = "cur_sail_rev", "cur_sail_seam"
DENIED = "sail_cloth"


def _current() -> Any:
    return importlib.import_module(MODULE)


def grain_sco(denied: str | None = None) -> SemanticContextObject:
    """Every entity of the fixture, with each child's join path to the root."""
    paths = [JoinPath(from_table="sail_rev", to_table=child, confidence=0.9, join_predicates=[
        JoinPredicate(left_table="sail_rev", left_column=root_column, right_table=child,
                      right_column=child_column) for root_column, child_column in pairs])
        for child, pairs in CHILD_JOINS.items()]
    context = read_sco(read_rows()).model_copy(update={"join_paths": paths})
    return without_denied(context, lambda c: c == denied) if denied else context


def names(context: SemanticContextObject) -> list[str]:
    return sorted(r.name for r in _current().current_relations(context))


def run(database: Path, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    with duckdb.connect(str(database), read_only=True) as con:
        cursor = con.execute(sql)
        return [d[0] for d in cursor.description], sorted(cursor.fetchall())


def listed(context: SemanticContextObject, table: str) -> list[str]:
    (asset,) = [a for a in context.physical_assets if a.table == table]
    return list(asset.columns)


def latest_rows(
    table: str, key: tuple[str, ...], by: str,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {k: max(held, key=lambda r: r[by]) for k, held in key_groups(table, key).items()}


def inlined(context: SemanticContextObject, sql: str) -> str:
    current = _current()
    return str(current.inline(sql, current.current_relations(context), DIALECT))


def test_the_root_and_its_version_scoped_child_compile_and_nothing_else() -> None:
    assert names(grain_sco()) == sorted([ROOT, CHILD])


def test_the_root_relation_holds_the_greatest_version_row_of_each_key(tmp_path: Path) -> None:
    context = grain_sco(denied=DENIED)
    database = write_grain_database(tmp_path)

    columns, rows = run(database, inlined(context, f"SELECT * FROM {ROOT}"))

    kept = listed(context, "sail_rev")
    expected = sorted(tuple(r[c] for c in kept)
                      for r in latest_rows("sail_rev", ("sail_no",), "rev_no").values())
    assert DENIED not in kept and set(kept) == set(GRAIN["sail_rev"].column_names) - {DENIED}
    assert (columns, rows) == (kept, expected)


def test_the_child_relation_holds_its_rows_at_the_current_version(tmp_path: Path) -> None:
    context, database = grain_sco(), write_grain_database(tmp_path)
    current = {(k[0], r["rev_no"])
               for k, r in latest_rows("sail_rev", ("sail_no",), "rev_no").items()}

    columns, rows = run(database, inlined(context, f"SELECT * FROM {CHILD}"))

    kept = listed(context, "sail_seam")
    named = [dict(zip(GRAIN["sail_seam"].column_names, row, strict=True))
             for row in GRAIN["sail_seam"].rows]
    expected = sorted(tuple(r[c] for c in kept) for r in named
                      if (r["sail_no"], r["rev_no"]) in current)
    assert columns == kept
    assert rows == expected
    assert 2 not in {row[kept.index("sail_no")] for row in rows}, "the older-version decoy"


def test_a_one_row_entity_with_no_version_stays_and_a_null_beside_a_version_goes(
    tmp_path: Path,
) -> None:
    database = write_grain_database(tmp_path)
    with duckdb.connect(str(database)) as con:
        for table in ("sail_seam", "sail_rev"):  # the copy drops the key, so NULL can go in
            con.execute(f"CREATE TABLE yard.held AS SELECT * FROM yard.{table}")
            con.execute(f"DROP TABLE yard.{table}")
            con.execute(f"ALTER TABLE yard.held RENAME TO {table}")
        con.execute("INSERT INTO yard.sail_rev VALUES (4, NULL, 'luff', 40), (5, 1, 'luff', 50), "
                    "(5, NULL, 'clew', 50)")
        con.execute("INSERT INTO yard.sail_seam VALUES (6, 4, NULL, 9), (7, 5, NULL, 9), "
                    "(8, 5, 1, 3)")
    context = grain_sco()

    root = run(database, inlined(context, f"SELECT sail_no, rev_no FROM {ROOT} "
                                          "WHERE sail_no > 3"))
    child = run(database, inlined(context, f"SELECT seam_no FROM {CHILD} WHERE sail_no > 3"))

    assert root[1] == [(4, None), (5, 1)]
    assert child[1] == [(6,), (8,)]
    for relation in _current().current_relations(context):
        sqlglot.parse_one(relation.query.sql(dialect="databricks"), read="databricks")


@pytest.mark.parametrize("denied", [DENIED_V, "sail_no"])
def test_a_denied_key_or_version_compiles_nothing(denied: str) -> None:
    assert names(grain_sco(denied=denied)) == []


def test_a_statement_that_reads_a_current_relation_is_inlined_valid_and_runs(
    tmp_path: Path,
) -> None:
    context = grain_sco()
    sql = (f"SELECT r.sail_no, COUNT(*) AS n FROM {ROOT} AS r JOIN {CHILD} AS c "
           "ON c.sail_no = r.sail_no GROUP BY r.sail_no")

    whole = inlined(context, sql)

    assert whole.upper().startswith("WITH") and whole != sql
    assert validate_sql_against_sco(whole, context, dialect=DIALECT) == []
    assert run(write_grain_database(tmp_path), whole)[1] == [(1, 2), (3, 1)]
    assert inlined(context, whole) == whole


def test_a_model_cte_that_reads_a_current_relation_comes_after_it(tmp_path: Path) -> None:
    sql = f"WITH t AS (SELECT sail_no FROM {ROOT}) SELECT COUNT(*) FROM t"

    whole = inlined(grain_sco(), sql)

    assert run(write_grain_database(tmp_path), whole)[1] == [(3,)]


@pytest.mark.parametrize("sql", [
    f"WITH {ROOT} AS (SELECT sail_no FROM fixident.yard.sail_rev) SELECT * FROM {ROOT}",
    "SELECT sail_no FROM fixident.yard.sail_rev",
    f"SELECT sail_no FROM fixident.yard.{ROOT}",
    "SELECT FROM WHERE (",
])
def test_a_statement_that_reads_no_relation_of_ours_stays_as_written(sql: str) -> None:
    assert inlined(grain_sco(), sql) == sql


def test_a_nested_cte_of_the_same_name_leaves_the_outer_read_inlined(tmp_path: Path) -> None:
    inner = f"WITH {ROOT} AS (SELECT 1 AS sail_no) SELECT sail_no FROM {ROOT}"
    sql = f"SELECT * FROM {ROOT} WHERE sail_no IN ({inner})"

    whole = inlined(grain_sco(), sql)

    database = write_grain_database(tmp_path)
    one = run(database, inlined(grain_sco(), f"SELECT * FROM {ROOT} WHERE sail_no = 1"))
    assert whole != sql and len(one[1]) == 1
    assert run(database, whole) == one


def test_a_stored_table_of_the_same_name_compiles_nothing() -> None:
    context = grain_sco()
    clash = context.physical_assets[0].model_copy(update={"table": ROOT})

    assert ROOT not in names(context.model_copy(
        update={"physical_assets": [*context.physical_assets, clash]}))


@pytest.mark.parametrize("max_chars", [10**9, 4000, 1])
def test_the_prompt_lists_each_relation_beside_its_raw_table_at_every_cut(max_chars: int) -> None:
    prompt = build_sql_prompt(grain_sco(), "Which sail?", dialect=DIALECT, max_chars=max_chars)

    lines = {line.strip().split(":", 1)[0]: line for line in prompt.splitlines()}
    assert fqn("sail_rev") in lines[ROOT] and fqn("sail_seam") in lines[CHILD]
    assert f"{CHILD}.sail_no = {ROOT}.sail_no" in lines[CHILD]


@pytest.mark.parametrize("dialect", ["duckdb", "databricks"])
def test_the_prompt_prefers_each_relation_and_reads_it_by_its_bare_name(dialect: str) -> None:
    exception = ", except for CURRENT RELATIONS, which are read by their bare name"
    prompt = build_sql_prompt(grain_sco(), "Which sail?", dialect=dialect)
    plain = build_sql_prompt(grain_sco(denied=DENIED_V), "Which sail?", dialect=dialect)

    qualified = [line for line in prompt.splitlines() if "catalog.schema.table" in line]
    assert "Each has the same columns as its raw table." in prompt
    assert "Unless the question asks for history across versions, read the cur_* relation by " \
        "its bare name instead of the raw table." in prompt
    assert len(qualified) == 2 and all(line.endswith(exception) for line in qualified)
    assert "bare name" not in plain and "except for" not in plain


def test_a_context_with_no_root_renders_no_relation_and_plans_as_written() -> None:
    context = grain_sco(denied=DENIED_V)
    sql = "SELECT sail_no FROM fixident.yard.sail_rev"
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=sql)

    plan = NL2SQLConsumer(dialect=DIALECT).plan(
        ConsumerRequest(question="Which sail?", operation="plan"), context,
        ConsumerDeps(llm=llm))

    assert "cur_" not in "\n".join(render_sections(context, DIALECT))
    assert (plan.sql, [a.step for a in plan.history]) == (sql, [None])


def test_the_consumer_plans_the_inlined_statement_and_never_a_one_row_step() -> None:
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=f"SELECT COUNT(*) FROM {CHILD}")

    plan = NL2SQLConsumer(dialect=DIALECT).plan(
        ConsumerRequest(question="How many lines?", operation="plan"), grain_sco(),
        ConsumerDeps(llm=llm))

    assert plan.valid and plan.sql.upper().startswith("WITH")
    assert [a.step for a in plan.history] == [None]
    assert importlib.util.find_spec("sema.consumers.nl2sql.one_row") is None


def test_the_module_imports_nothing_from_the_prompt_or_the_consumer() -> None:
    path = Path(importlib.util.find_spec(MODULE).origin or "")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}

    assert not [m for m in imported if ".prompting" in m or m.endswith(".consumer")]


def share_line(context: SemanticContextObject) -> str:
    """The keys section's line for the child's share of the root's entity, which here carries
    the root's rule."""
    (asset,) = [a for a in context.physical_assets if a.table == "sail_seam"]
    shared = [s.model_copy(update={"identity": identity("Sail")}) for s in asset.shared_entities]
    assets = [a.model_copy(update={"shared_entities": shared}) if a is asset else a
              for a in context.physical_assets]
    lines = render_sections(context.model_copy(update={"physical_assets": assets}), DIALECT)
    (found,) = [line for line in lines if line.strip().startswith(f"{fqn('sail_seam')}: rows")]
    return found


@pytest.mark.parametrize(("null_key_rows", "picks"), [(None, False), (1, True)])
def test_a_share_line_drops_its_row_pick_only_where_its_root_compiled(
    null_key_rows: int | None, picks: bool,
) -> None:
    context = grain_sco()
    entities = [e.model_copy(update={"null_key_rows": null_key_rows}) if e.name == "Sail" else e
                for e in context.entities]

    line = share_line(context.model_copy(update={"entities": entities}))

    assert ("picks one row" in line) is picks


@pytest.mark.parametrize(("null_key_rows", "picks"), [(None, False), (1, True)])
def test_an_entity_line_drops_its_row_pick_only_where_its_root_compiled(
    null_key_rows: int | None, picks: bool,
) -> None:
    context = grain_sco()
    entities = [e.model_copy(update={"null_key_rows": null_key_rows}) if e.name == "Sail" else e
                for e in context.entities]

    lines = render_sections(context.model_copy(update={"entities": entities}), DIALECT)

    (line,) = [x for x in lines if x.strip().startswith(f"{fqn('sail_rev')}: several rows")]
    assert ("picks one row" in line) is picks
