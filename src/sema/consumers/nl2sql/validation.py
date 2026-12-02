"""SQL validation against SCO-provided assets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope

if TYPE_CHECKING:
    from sema.models.context import SemanticContextObject


def validate_sql_against_sco(
    sql: str,
    sco: SemanticContextObject,
    dialect: str = "databricks",
) -> list[str]:
    """Validate SQL references against SCO physical assets.

    Returns list of error strings. Empty list means valid.
    Checks (table, column) pairs instead of flat sets.
    """
    try:
        parsed = sqlglot.parse_one(sql, dialect=dialect)
    except SqlglotError as e:
        return [f"SQL syntax error: {e}"]
    # A second statement parses to a block, which is not a query either.
    if not isinstance(parsed, exp.Query):
        return ["Not a query: write exactly one SELECT statement."]

    allowed_tables, allowed_columns = _build_allowed_sets(sco)
    return _check_references(parsed, allowed_tables, allowed_columns)


def _build_allowed_sets(
    sco: SemanticContextObject,
) -> tuple[set[str], set[tuple[str, str]]]:
    """Build allowed table names and (table, column) pairs."""
    allowed_tables: set[str] = set()
    allowed_columns: set[tuple[str, str]] = set()

    for asset in sco.physical_assets:
        fqn = f"{asset.catalog}.{asset.schema}.{asset.table}"
        allowed_tables.add(fqn.lower())
        allowed_tables.add(asset.table.lower())
        allowed_tables.add(
            f"{asset.schema}.{asset.table}".lower()
        )

        for col in asset.columns:
            allowed_columns.add((fqn.lower(), col.lower()))
            allowed_columns.add((asset.table.lower(), col.lower()))

    return allowed_tables, allowed_columns


def _check_references(
    parsed: exp.Query,
    allowed_tables: set[str],
    allowed_columns: set[tuple[str, str]],
) -> list[str]:
    """Check table and column references against allowed sets."""
    errors: list[str] = []
    scopes = traverse_scope(parsed)
    _check_table_references(scopes, allowed_tables, errors)
    _check_qualified_columns(scopes, allowed_columns, errors)
    _check_bare_columns(parsed, allowed_columns, errors)
    # A correlated column is seen from its own scope and from the one around it.
    return list(dict.fromkeys(errors))


def _check_table_references(
    scopes: list[Scope],
    allowed_tables: set[str],
    errors: list[str],
) -> None:
    """Every stored table a scope reads; a CTE or a derived table is not one."""
    tables = [
        source for scope in scopes
        for source in scope.sources.values() if isinstance(source, exp.Table)
    ]
    for table in tables:
        table_name = table.name.lower()
        fqn = _build_table_fqn(table)
        if fqn not in allowed_tables and table_name not in allowed_tables:
            closest = _closest_matches(
                table_name, allowed_tables, n=3,
            )
            hint = f" Did you mean: {', '.join(closest)}?" if closest else ""
            errors.append(f"Unknown table: {table.name}.{hint}")


def _check_qualified_columns(
    scopes: list[Scope],
    allowed_columns: set[tuple[str, str]],
    errors: list[str],
) -> None:
    """A qualifier is resolved to what it names in its scope: a stored table's
    columns are checked on that table, a CTE's or a derived table's are its own."""
    all_col_names = {col for _, col in allowed_columns}
    for scope in scopes:
        for column in scope.columns:
            col_name = column.name.lower()
            if not column.table or col_name == "*":
                continue
            found, source = _source(scope, column.table.lower())
            if found and not isinstance(source, exp.Table):
                continue
            table = source.name.lower() if found else column.table.lower()
            if (table, col_name) not in allowed_columns:
                _add_column_error(
                    column, table, col_name,
                    allowed_columns, all_col_names, errors,
                )


def _source(scope: Scope | None, qualifier: str) -> tuple[bool, Any]:
    """What a qualifier names, looked up outward for a correlated subquery."""
    while scope is not None:
        for name, source in scope.sources.items():
            if name.lower() == qualifier:
                return True, source
        scope = scope.parent
    return False, None


def _check_bare_columns(
    parsed: exp.Query,
    allowed_columns: set[tuple[str, str]],
    errors: list[str],
) -> None:
    """An unqualified name is a listed column or a name the statement defines."""
    known = {col for _, col in allowed_columns} | _defined_names(parsed)
    for column in parsed.find_all(exp.Column):
        col_name = column.name.lower()
        if column.table or col_name == "*" or col_name in known:
            continue
        closest = _closest_matches(col_name, known, n=3)
        hint = (
            f" Did you mean: {', '.join(closest)}?"
            if closest else ""
        )
        errors.append(f"Unknown column: {column.name}.{hint}")


def _defined_names(parsed: exp.Query) -> set[str]:
    """Output aliases, and the names a table alias gives a table and its columns."""
    names = {alias.alias.lower() for alias in parsed.find_all(exp.Alias)}
    for table_alias in parsed.find_all(exp.TableAlias):
        names.add(table_alias.name.lower())
        names.update(c.name.lower() for c in table_alias.columns)
    return names


def _add_column_error(
    column: exp.Column,
    table_ctx: str,
    col_name: str,
    allowed_columns: set[tuple[str, str]],
    all_col_names: set[str],
    errors: list[str],
) -> None:
    """Add a specific error for a column on the wrong table."""
    tables_with_col = [
        t for t, c in allowed_columns if c == col_name
    ]
    if tables_with_col:
        errors.append(
            f"Column {column.name} not found on table "
            f"{table_ctx}. Found on: "
            f"{', '.join(sorted(set(tables_with_col)))}"
        )
    else:
        closest = _closest_matches(col_name, all_col_names, n=3)
        hint = (
            f" Did you mean: {', '.join(closest)}?"
            if closest else ""
        )
        errors.append(f"Unknown column: {column.name}.{hint}")


def _build_table_fqn(table: exp.Table) -> str:
    """Build a fully qualified table name from AST node."""
    parts: list[str] = []
    if table.catalog:
        parts.append(table.catalog.lower())
    if table.db:
        parts.append(table.db.lower())
    parts.append(table.name.lower())
    return ".".join(parts)


def _closest_matches(
    target: str, candidates: set[str], n: int = 3,
) -> list[str]:
    """Return top-n closest matches by simple edit distance."""
    scored = [
        (c, _simple_distance(target, c)) for c in candidates
    ]
    scored.sort(key=lambda x: x[1])
    return [c for c, _ in scored[:n]]


def _simple_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for j in range(1, len(b) + 1):
        curr = [j] + [0] * len(a)
        for i in range(1, len(a) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[i] = min(
                curr[i - 1] + 1,
                prev[i] + 1,
                prev[i - 1] + cost,
            )
        prev = curr
    return prev[len(a)]
