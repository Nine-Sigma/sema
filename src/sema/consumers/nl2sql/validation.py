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
    # A second statement parses to a block, which is not a query either; a query that
    # holds INTO, or a statement that changes data or a schema, is not a read.
    writes = parsed.find(exp.Into, exp.DML, exp.DDL) is not None
    if not isinstance(parsed, exp.Query) or writes:
        return ["Not a read-only query: write exactly one SELECT statement."]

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
    for scope in scopes:
        _check_scope_columns(scope, allowed_columns, errors)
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


def _check_scope_columns(
    scope: Scope,
    allowed_columns: set[tuple[str, str]],
    errors: list[str],
) -> None:
    """Each column written in a scope is resolved against what that scope reads. A bare
    name is a listed column, an output of a CTE or derived table the scope reads, or, in
    the clauses that may name one, an output of the scope's own select."""
    listed = {col for _, col in allowed_columns}
    derived = _derived_outputs(scope, allowed_columns)
    for column in scope.find_all(exp.Column):
        name = column.name.lower()
        if name == "*":
            continue
        if column.table:
            _check_qualified_column(scope, column, allowed_columns, listed, errors)
        elif not (name in listed or name in derived or _names_own_output(scope, column)):
            closest = _closest_matches(name, listed | derived, n=3)
            hint = f" Did you mean: {', '.join(closest)}?" if closest else ""
            errors.append(f"Unknown column: {column.name}.{hint}")


def _check_qualified_column(
    scope: Scope,
    column: exp.Column,
    allowed_columns: set[tuple[str, str]],
    listed: set[str],
    errors: list[str],
) -> None:
    """A stored table's column is checked on that table; a CTE's or a derived table's
    must be one of its outputs."""
    name, qualifier = column.name.lower(), column.table.lower()
    source = _sources(scope).get(qualifier)
    if isinstance(source, Scope):
        outputs = _outputs(source, allowed_columns, frozenset())
        known = outputs is None or name in outputs
    else:
        qualifier = source.name.lower() if isinstance(source, exp.Table) else qualifier
        known = (qualifier, name) in allowed_columns
    if not known:
        _add_column_error(column, qualifier, name, allowed_columns, listed, errors)


def _sources(scope: Scope | None) -> dict[str, Any]:
    """What each qualifier names, the nearest scope first: a correlated subquery also
    reads the sources of the scopes around it."""
    found: dict[str, Any] = {}
    while scope is not None:
        for name, source in scope.sources.items():
            found.setdefault(name.lower(), source)
        scope = scope.parent
    return found


def _derived_outputs(scope: Scope, allowed_columns: set[tuple[str, str]]) -> set[str]:
    """The outputs of every CTE and derived table the scope reads."""
    names: set[str] = set()
    for source in _sources(scope).values():
        if isinstance(source, Scope):
            names |= _outputs(source, allowed_columns, frozenset()) or set()
    return names


def _outputs(
    source: Any, allowed_columns: set[tuple[str, str]], seen: frozenset[int],
) -> set[str] | None:
    """A source's output names: a stored table's listed columns; a query's alias column
    list, else its named outputs, where a star stands for the outputs of what the query
    reads. A source that names none gives those of the queries it wraps, and none at all
    when it wraps no query: a table function's outputs cannot be known."""
    if isinstance(source, exp.Table):
        return {col for table, col in allowed_columns if table == source.name.lower()}
    # A recursive CTE reads itself.
    if not isinstance(source, Scope) or id(source) in seen:
        return set()
    holder = source.expression.parent
    renamed = {n.lower() for n in (holder.alias_column_names if holder is not None else [])}
    if renamed:
        return renamed
    names = _named_outputs(source)
    if names and "*" not in names:
        return names
    first = source
    while first.union_scopes:
        first = first.union_scopes[0]
    read = [_outputs(s, allowed_columns, seen | {id(source)})
            for s in first.sources.values() if names or isinstance(s, Scope)]
    known = [outputs for outputs in read if outputs is not None]
    if not read or len(known) < len(read):
        return None
    return (names - {"*"}).union(*known)


def _names_own_output(scope: Scope, column: exp.Column) -> bool:
    """An output alias is a name only in the GROUP BY, HAVING, QUALIFY and ORDER BY of the
    select that defines it."""
    clauses = (exp.Group, exp.Having, exp.Qualify, exp.Order)
    clause = column.find_ancestor(*clauses)
    # A window's own ORDER BY may sit inside one of the select's clauses.
    while clause is not None and clause.parent is not scope.expression:
        clause = clause.find_ancestor(*clauses)
    return clause is not None and column.name.lower() in _named_outputs(scope)


def _named_outputs(scope: Scope) -> set[str]:
    """The output names of a scope's query; a set operation's are its first branch's."""
    names: list[str] = getattr(scope.expression, "named_selects", [])
    return {n.lower() for n in names}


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
    scored.sort(key=lambda x: (x[1], x[0]))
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
