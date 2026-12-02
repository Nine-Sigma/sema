"""The one-row check for a generated statement.

Several rows of a relation can hold one entity. A statement that reads such a relation
without keeping one row per entity key counts or lists rows, not entities. The check cannot
tell that from a statement that means to read every row, such as a sum, so its hint is
conditional and the plan loop applies it once: the same statement sent again is accepted.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sema.models.context import ResolvedEntity
from sema.models.target.identity import EntityIdentity, ResolutionRule


def one_row_rejections(
    sql: str, entities: list[ResolvedEntity], dialect: str,
) -> list[str]:
    """One hint per entity coarser than its relation's rows, when the statement reads
    that relation and nothing in it keeps one row per entity key. Each hint names its
    own relation and key only. An unparsable statement is never refused."""
    try:
        statement = sqlglot.parse_one(sql, dialect=dialect)
    except SqlglotError:
        return []
    read = list(statement.find_all(exp.Table))
    hints: list[str] = []
    for entity in entities:
        if entity.identity is None:
            continue
        keys = entity.key_columns or list(entity.identity.key_columns)
        reads_it = any(_names(table, entity.physical_table) for table in read)
        if reads_it and not _one_row_per_key(statement, {k.lower() for k in keys}):
            hints.append(_hint(entity.name, entity.physical_table, keys, entity.identity))
    return hints


def _names(table: exp.Table, qualified: str) -> bool:
    """The written name, with whatever schema and catalog it gives, ends the qualified one."""
    written = [part.lower() for part in (table.catalog, table.db, table.name) if part]
    return bool(written) and qualified.lower().split(".")[-len(written):] == written


def _columns(node: exp.Expr) -> set[str]:
    return {column.name.lower() for column in node.find_all(exp.Column)}


def _one_row_per_key(statement: exp.Expr, keys: set[str]) -> bool:
    return (
        statement.find(exp.Window, exp.Qualify, exp.ArgMax, exp.ArgMin) is not None
        or any(keys <= _columns(group) for group in statement.find_all(exp.Group))
        or any(_distinct_by_key(d, keys) for d in statement.find_all(exp.Distinct))
    )


def _distinct_by_key(distinct: exp.Distinct, keys: set[str]) -> bool:
    if distinct.args.get("on"):
        return True
    select = distinct.parent
    if isinstance(select, exp.Select):
        return {c for output in select.expressions for c in _columns(output)} == keys
    return keys <= _columns(distinct)


def _hint(name: str, relation: str, keys: list[str], identity: EntityIdentity) -> str:
    key = ", ".join(keys)
    remedies = f"count distinct {key} or group by {key}"
    order = _ordering(identity)
    if order is not None:
        remedies += (
            f", or keep in a subquery the row of each {key} that ROW_NUMBER() OVER "
            f"(PARTITION BY {key} ORDER BY {order}) numbers 1"
        )
    return (
        f"{relation} holds several rows per {name}: one {name} per distinct {key}. "
        f"Only if the question counts or lists {name}, {remedies}. "
        "If the statement means to read every row, as a sum over rows does, "
        "send the same statement again."
    )


def _ordering(identity: EntityIdentity) -> str | None:
    """The ORDER BY of the first discovered rule that picks one row of each entity. With
    no such rule a row pick is arbitrary, so none is offered."""
    for attribute in identity.attributes:
        if attribute.by is None or attribute.prefer is not None:
            continue
        if attribute.rule == ResolutionRule.MAX_BY:
            return f"{attribute.by} DESC"
        if attribute.rule == ResolutionRule.MIN_BY:
            return attribute.by
    return None
