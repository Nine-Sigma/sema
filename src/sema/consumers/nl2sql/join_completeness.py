"""Join completeness: a statement that joins two stored tables on part of the one stored
join between them gets a hint naming what it leaves out.

The check cannot tell a missing predicate from a join meant to read every version, so the plan
loop gives its hint once and accepts the statement sent again. It reads the statement before
the current relations are inlined: a `cur_X` the statement does not define counts as X.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope

from sema.consumers.nl2sql.current_relations import CurrentRelation
from sema.models.context import JoinPath, JoinPredicate, SemanticContextObject


def missing_join_predicates(
    sql: str, sco: SemanticContextObject, relations: list[CurrentRelation], dialect: str,
) -> list[str]:
    """One hint per joined pair of stored tables that leaves out a predicate of the only
    stored join between them; none for a statement that does not parse."""
    try:
        parsed = sqlglot.parse_one(sql, dialect=dialect)
        scopes = traverse_scope(parsed)
    except SqlglotError:
        return []
    current = {r.name.lower(): r.table.rsplit(".", 1)[-1].lower() for r in relations}
    hints: list[str] = []
    for scope in scopes:
        stored = _stored(scope, current)
        conditions = _conditions(scope)
        for a, b in _pairs(stored, conditions):
            path = _only_path(sco.join_paths, stored[a][0], stored[b][0])
            if path is None:
                continue
            missing = [p for p in path.join_predicates if not _written(p, stored, conditions)]
            if missing:
                hints.append(_hint(path, missing))
    return list(dict.fromkeys(hints))


def _stored(scope: Scope, current: dict[str, str]) -> dict[str, tuple[str, bool]]:
    """Each alias of a stored table the scope reads, with the table's bare name and whether
    it is read through its current relation. A CTE or a derived table is not one, and a
    table joined with USING is left out."""
    found: dict[str, tuple[str, bool]] = {}
    for alias, source in scope.sources.items():
        if not isinstance(source, exp.Table) or _uses(source):
            continue
        name = source.name.lower()
        cur = name in current and not source.db and not source.catalog
        found[alias.lower()] = (current[name] if cur else name, cur)
    return found


def _uses(table: exp.Table) -> bool:
    join = table.parent
    return isinstance(join, exp.Join) and bool(join.args.get("using"))


def _conditions(scope: Scope) -> list[exp.EQ]:
    """The equalities of the scope's joins and of its WHERE, outside any subquery."""
    select = scope.expression
    clauses = [j.args.get("on") for j in select.args.get("joins") or []]
    clauses.append(select.args.get("where"))
    return [eq for clause in clauses if clause is not None for eq in clause.find_all(exp.EQ)
            if eq.find_ancestor(exp.Select) is select]


def _pairs(
    stored: dict[str, tuple[str, bool]], conditions: list[exp.EQ],
) -> list[tuple[str, str]]:
    """Each pair of distinct stored tables an equality joins; two current relations hold one
    version each, and a table joined to itself is no pair."""
    found: list[tuple[str, str]] = []
    for eq in conditions:
        sides = sorted(_qualifier(c) for c in (eq.this, eq.expression))
        a, b = sides
        if a in stored and b in stored and stored[a][0] != stored[b][0] and not (
                stored[a][1] and stored[b][1]) and (a, b) not in found:
            found.append((a, b))
    return found


def _qualifier(node: exp.Expression) -> str:
    return node.table.lower() if isinstance(node, exp.Column) else ""


def _only_path(paths: list[JoinPath], a: str, b: str) -> JoinPath | None:
    """The one stored join between the two tables, when it has two or more predicates."""
    between = [p for p in paths if _ends(p) == {a, b}]
    if len(between) != 1 or len(between[0].join_predicates) < 2:
        return None
    return between[0]


def _ends(path: JoinPath) -> set[str]:
    return {_bare(t) for p in path.join_predicates for t in (p.left_table, p.right_table)}


def _bare(table: str) -> str:
    return table.rsplit(".", 1)[-1].lower()


def _written(
    predicate: JoinPredicate, stored: dict[str, tuple[str, bool]], conditions: list[exp.EQ],
) -> bool:
    """Some equality pairs the predicate's two columns, each on an alias of its table."""
    wanted = {(_bare(predicate.left_table), predicate.left_column.lower()),
              (_bare(predicate.right_table), predicate.right_column.lower())}
    for eq in conditions:
        sides = {(stored.get(_qualifier(c), ("", False))[0], c.name.lower())
                 for c in (eq.this, eq.expression) if isinstance(c, exp.Column)}
        if sides == wanted:
            return True
    return False


def _hint(path: JoinPath, missing: list[JoinPredicate]) -> str:
    stated = " AND ".join(map(_text, path.join_predicates))
    left_out = " AND ".join(map(_text, missing))
    return (
        f"The stored join of {path.from_table} and {path.to_table} is {stated}; the statement "
        f"leaves out {left_out}. Only if the statement means one row of each match, add it. "
        "If it means to read every row, send the same statement again."
    )


def _text(p: JoinPredicate) -> str:
    return f"{p.left_table}.{p.left_column} {p.operator} {p.right_table}.{p.right_column}"
