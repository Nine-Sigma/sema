"""Result shapes and statement builders for the profiling tools.

Every builder takes identifiers already quoted by the relation's provider, so the
statements here never name a relation or column of their own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sema.binding.spec_sections import RelationRef
from sema.ingest.duckdb_staging_utils import escape_sql_literal

Cardinality = Literal["one_to_one", "one_to_many", "many_to_one", "many_to_many"]

# STRING is the warehouse text type and a DuckDB alias for VARCHAR; the warehouse
# rejects VARCHAR without a length.
TEXT_TYPE = "STRING"
STAGING_DEFAULT_SCHEMA = "main"
AGGREGATES_PER_COLUMN = 3
WHITESPACE_CODE_POINTS = (9, 10, 13, 32)
CARDINALITIES: dict[tuple[bool, bool], Cardinality] = {
    (False, False): "one_to_one",
    (False, True): "one_to_many",
    (True, False): "many_to_one",
    (True, True): "many_to_many",
}


@dataclass(frozen=True)
class CatalogColumn:
    name: str
    type: str
    comment: str | None


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    type: str
    comment: str | None
    null_rate: float
    distinct_count: int
    distinct_ratio: float
    mean_length: float | None
    is_unique: bool
    is_constant: bool


@dataclass(frozen=True)
class RelationProfile:
    relation: str
    row_count: int
    columns: tuple[ColumnProfile, ...]


@dataclass(frozen=True)
class RelationListing:
    name: str
    row_count: int
    comment: str | None


@dataclass(frozen=True)
class JoinCheck:
    resolve_a_to_b: float
    resolve_b_to_a: float
    cardinality: Cardinality


@dataclass(frozen=True)
class HierarchyCheck:
    cycle_count: int
    root_count: int
    max_depth: int
    bound_reached: bool


@dataclass(frozen=True)
class LevelCheck:
    misplaced_nulls: int
    multi_parent: int


@dataclass(frozen=True)
class PathCheck:
    code_count: int
    separated: int
    malformed: int
    implicit_count: int
    spaced: int


@dataclass(frozen=True)
class ExternalRefCheck:
    system: str
    resolve_rate: float | None
    unverifiable: bool


@dataclass(frozen=True)
class ValueSample:
    relation: str
    column: str
    values: tuple[Any, ...]


@dataclass(frozen=True)
class RowSample:
    """The first landed rows of ``columns``, each row in the order of ``columns``."""

    relation: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]


@dataclass(frozen=True)
class NeedsValues:
    """Values the policy withholds; the approval interrupt decides whether to read them."""

    relation: str
    columns: tuple[str, ...]


def sql_string(text: str) -> str:
    return f"'{escape_sql_literal(text)}'"


def schema_and_table(ref: RelationRef) -> tuple[str, str]:
    schema, _, table = ref.name.rpartition(".")
    return schema.rpartition(".")[2] or STAGING_DEFAULT_SCHEMA, table


def staging_columns_sql(ref: RelationRef) -> str:
    schema, table = schema_and_table(ref)
    return (
        "SELECT column_name, data_type, comment FROM duckdb_columns()"
        f" WHERE schema_name = {sql_string(schema)} AND table_name = {sql_string(table)}"
        " ORDER BY column_index"
    )


def staging_tables_sql(namespace: str) -> str:
    return (
        "SELECT table_name, comment FROM duckdb_tables()"
        f" WHERE schema_name = {sql_string(namespace)} ORDER BY table_name"
    )


def catalog_columns(rows: Sequence[tuple[Any, ...]]) -> list[CatalogColumn]:
    """Staging catalog rows as (name, type, comment)."""
    return [CatalogColumn(str(row[0]), str(row[1]), _text_or_none(row[2])) for row in rows]


def aggregate_sql(relation_sql: str, quoted_columns: Sequence[str]) -> str:
    parts = ["COUNT(*)"]
    for column in quoted_columns:
        parts += [
            f"COUNT({column})",
            f"COUNT(DISTINCT {column})",
            f"AVG(LENGTH(CAST({column} AS {TEXT_TYPE})))",
        ]
    return f"SELECT {', '.join(parts)} FROM {relation_sql}"


def column_profiles(
    catalog: Sequence[CatalogColumn], row: Sequence[Any]
) -> tuple[int, tuple[ColumnProfile, ...]]:
    rows = int(row[0])
    profiles = []
    for index, column in enumerate(catalog):
        start = 1 + index * AGGREGATES_PER_COLUMN
        nonnull, distinct, mean = row[start : start + AGGREGATES_PER_COLUMN]
        profiles.append(_profile(column, rows, int(nonnull), int(distinct), mean))
    return rows, tuple(profiles)


def _profile(
    column: CatalogColumn, rows: int, nonnull: int, distinct: int, mean: Any
) -> ColumnProfile:
    return ColumnProfile(
        name=column.name,
        type=column.type,
        comment=column.comment,
        null_rate=1.0 - nonnull / rows if rows else 1.0,
        distinct_count=distinct,
        distinct_ratio=distinct / nonnull if nonnull else 0.0,
        mean_length=float(mean) if mean is not None else None,
        is_unique=rows > 0 and distinct == rows,
        is_constant=distinct == 1,
    )


def join_sql(a_sql: str, a_col: str, b_sql: str, b_col: str) -> str:
    def keys(relation: str, column: str) -> str:
        return (
            f"SELECT CAST({column} AS {TEXT_TYPE}) AS k, COUNT(*) AS n FROM {relation}"
            f" WHERE {column} IS NOT NULL GROUP BY 1"
        )

    return (
        f"WITH a AS ({keys(a_sql, a_col)}), b AS ({keys(b_sql, b_col)}) SELECT"
        " (SELECT COUNT(*) FROM a),"
        " (SELECT COUNT(*) FROM a WHERE k IN (SELECT k FROM b)),"
        " (SELECT COUNT(*) FROM b),"
        " (SELECT COUNT(*) FROM b WHERE k IN (SELECT k FROM a)),"
        " (SELECT COALESCE(MAX(n), 0) FROM a WHERE k IN (SELECT k FROM b)),"
        " (SELECT COALESCE(MAX(n), 0) FROM b WHERE k IN (SELECT k FROM a))"
    )


def join_check(row: Sequence[Any]) -> JoinCheck:
    distinct_a, matched_a, distinct_b, matched_b, most_a, most_b = (int(v) for v in row)
    return JoinCheck(
        resolve_a_to_b=matched_a / distinct_a if distinct_a else 0.0,
        resolve_b_to_a=matched_b / distinct_b if distinct_b else 0.0,
        cardinality=CARDINALITIES[most_a > 1, most_b > 1],
    )


def overlap_sql(relation_sql: str, typed_groups: Sequence[Sequence[str]]) -> str:
    """Index pairs, numbered across the groups, of same-type columns whose ranges overlap.

    One scan computes every range; the pairs are compared inside the statement, so only
    column indexes come back, never a value.
    """
    aggregates: list[str] = []
    ranges: list[str] = []
    index = 0
    for group in typed_groups:
        rows = []
        for column in group:
            aggregates.append(f"MIN({column}) AS lo{index}, MAX({column}) AS hi{index}")
            rows.append(f"SELECT {index} AS i, lo{index} AS lo, hi{index} AS hi FROM s")
            index += 1
        ranges.append(f"r{len(ranges)} AS ({' UNION ALL '.join(rows)})")
    pairs = " UNION ALL ".join(
        f"SELECT a.i, b.i FROM r{n} a JOIN r{n} b"
        " ON a.i < b.i AND a.lo <= b.hi AND b.lo <= a.hi"
        for n in range(len(ranges))
    )
    scan = f"s AS (SELECT {', '.join(aggregates)} FROM {relation_sql})"
    return f"WITH {', '.join([scan, *ranges])} {pairs}"


def hierarchy_sql(relation_sql: str, id_col: str, parent_col: str, bound: int) -> str:
    """Cycles, roots, depth, and whether the ancestry closure is still incomplete at ``bound``.

    Spark inlines deterministic CTEs, so a level that read every level before it would expand
    into thousands of reads. Each squaring step joins only the step before it to itself, doubling
    the reach, so log2(bound) steps close the hierarchy; windows over the last step replace
    every further reference. A node with a cyclic ancestor is left out of the depth. The bound
    is reached when a node's ancestor lies ``bound`` links away by its shortest path and still
    has a parent, or further, so the closure would still gain a pair past the bound.
    """
    squarings = (bound - 1).bit_length()
    return (
        "WITH edges AS ("
        f"SELECT DISTINCT CAST({id_col} AS {TEXT_TYPE}) AS child,"
        f" CAST({parent_col} AS {TEXT_TYPE}) AS parent"
        f" FROM {relation_sql} WHERE {id_col} IS NOT NULL),"
        " links AS (SELECT child, parent FROM edges WHERE parent IS NOT NULL),"
        " nodes AS (SELECT child AS node FROM edges UNION SELECT parent FROM links),"
        f" {', '.join(_squaring_steps(squarings))},"
        " t1 AS (SELECT node, ancestor, dist, near, MAX(dist) OVER (PARTITION BY node) AS reach,"
        " MAX(CASE WHEN node = ancestor AND dist > 0 THEN 1 ELSE 0 END)"
        f" OVER (PARTITION BY node) AS cyclic FROM s{squarings}),"
        " t2 AS (SELECT node, ancestor, dist, near, reach, cyclic,"
        " MAX(CASE WHEN node = ancestor THEN cyclic END)"
        " OVER (PARTITION BY ancestor) AS anc_cyclic,"
        " MAX(CASE WHEN node = ancestor THEN reach END)"
        " OVER (PARTITION BY ancestor) AS anc_reach"
        " FROM t1),"
        " t3 AS (SELECT node, ancestor, dist, near, reach, cyclic, anc_reach,"
        " MAX(anc_cyclic) OVER (PARTITION BY node) AS tainted FROM t2)"
        " SELECT SUM(CASE WHEN node = ancestor AND cyclic = 1 THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN node = ancestor AND reach = 0 THEN 1 ELSE 0 END),"
        " COALESCE(MAX(CASE WHEN tainted = 0 AND anc_reach = 0 THEN dist END), 0),"
        f" MAX(CASE WHEN tainted = 0 AND near >= {bound} AND (near > {bound} OR anc_reach > 0)"
        " THEN 1 ELSE 0 END)"
        " FROM t3"
    )


def _squaring_steps(squarings: int) -> list[str]:
    """Step k pairs each node with every ancestor within 2**k links, at the longest and the
    shortest distance."""
    return ["s0 AS (SELECT child AS node, parent AS ancestor, 1 AS dist, 1 AS near FROM links"
            " UNION ALL SELECT node, node, 0, 0 FROM nodes)"] + [
        f"s{k} AS (SELECT a.node, b.ancestor, MAX(a.dist + b.dist) AS dist,"
        " MIN(a.near + b.near) AS near"
        f" FROM s{k - 1} a JOIN s{k - 1} b ON b.node = a.ancestor"
        " GROUP BY a.node, b.ancestor)"
        for k in range(1, squarings + 1)
    ]


def distinct_tuples_sql(
    relation_sql: str, quoted_columns: Sequence[str], where: str | None = None
) -> str:
    """Distinct tuples among the rows where every column is non-null."""
    present = " AND ".join(f"{column} IS NOT NULL" for column in quoted_columns)
    scoped = f"({where}) AND {present}" if where else present
    return (
        f"SELECT COUNT(*) FROM (SELECT DISTINCT {', '.join(quoted_columns)}"
        f" FROM {relation_sql} WHERE {scoped}) t"
    )


def count_where_sql(relation_sql: str, conditions: Sequence[str], where: str | None) -> str:
    """The row count, then one count per condition; nothing but counts comes back."""
    counted = [f"COUNT(CASE WHEN {condition} THEN 1 END)" for condition in conditions]
    parts = ["COUNT(*)", *counted]
    scope = f" WHERE {where}" if where else ""
    return f"SELECT {', '.join(parts)} FROM {relation_sql}{scope}"


def levels_sql(relation_sql: str, quoted_columns: Sequence[str]) -> str:
    """Rows with a null above a filled level, and level nodes reached by two prefix paths."""
    misplaced = " OR ".join(
        f"({column} IS NULL AND ({_any_filled(quoted_columns[index + 1 :])}))"
        for index, column in enumerate(quoted_columns[:-1])
    )
    multi = " + ".join(
        f"(SELECT COUNT(*) FROM (SELECT {column} FROM (SELECT DISTINCT"
        f" {', '.join(quoted_columns[: depth + 1])} FROM {relation_sql}"
        f" WHERE {column} IS NOT NULL) p{depth} GROUP BY {column} HAVING COUNT(*) > 1) m{depth})"
        for depth, column in enumerate(quoted_columns)
        if depth > 0
    )
    return f"SELECT (SELECT COUNT(*) FROM {relation_sql} WHERE {misplaced}), {multi}"


def paths_sql(relation_sql: str, column: str, separator: str) -> str:
    """Codes, codes holding the separator, codes with an empty segment, missing prefixes,
    and codes holding whitespace.

    Prefixes are walked by cutting at the last separator, so the separator is one character.
    """
    sep, doubled = sql_string(separator), sql_string(separator * 2)
    spaced = " OR ".join(f"INSTR(code, CHR({point})) > 0" for point in WHITESPACE_CODE_POINTS)

    def parent(code: str) -> str:
        return f"SUBSTR({code}, 1, LENGTH({code}) - INSTR(REVERSE({code}), {sep}))"

    return (
        "WITH RECURSIVE codes AS (SELECT DISTINCT"
        f" CAST({column} AS {TEXT_TYPE}) AS code FROM {relation_sql} WHERE {column} IS NOT NULL),"
        f" prefixes(path) AS (SELECT {parent('code')} FROM codes WHERE INSTR(code, {sep}) > 0"
        f" UNION ALL SELECT {parent('path')} FROM prefixes WHERE INSTR(path, {sep}) > 0)"
        " SELECT (SELECT COUNT(*) FROM codes),"
        f" (SELECT COUNT(*) FROM codes WHERE INSTR(code, {sep}) > 0),"
        f" (SELECT COUNT(*) FROM codes WHERE SUBSTR(code, 1, 1) = {sep}"
        f" OR SUBSTR(code, LENGTH(code), 1) = {sep} OR INSTR(code, {doubled}) > 0),"
        " (SELECT COUNT(DISTINCT path) FROM prefixes WHERE path NOT IN (SELECT code FROM codes)),"
        f" (SELECT COUNT(*) FROM codes WHERE {spaced})"
    )


def distinct_count_sql(relation_sql: str, column: str) -> str:
    return f"SELECT COUNT(DISTINCT {column}) FROM {relation_sql}"


def sample_sql(relation_sql: str, column: str, limit: int) -> str:
    return (
        f"SELECT DISTINCT {column} FROM {relation_sql} WHERE {column} IS NOT NULL"
        f" ORDER BY 1 LIMIT {limit}"
    )


def text_sql(relation_sql: str, quoted_columns: Sequence[str], limit: int | None = None) -> str:
    """Every row in stored order, or the first ``limit`` rows in order of every column."""
    statement = f"SELECT {', '.join(quoted_columns)} FROM {relation_sql}"
    if limit is None:
        return statement
    positions = ", ".join(str(n) for n in range(1, len(quoted_columns) + 1))
    return f"{statement} ORDER BY {positions} LIMIT {limit}"


def first_rows_sql(relation_sql: str, quoted_columns: Sequence[str], limit: int) -> str:
    """The first ``limit`` rows as landed: no ``DISTINCT`` and no ``ORDER BY``."""
    return f"{text_sql(relation_sql, quoted_columns)} LIMIT {limit}"


def _any_filled(quoted_columns: Sequence[str]) -> str:
    return " OR ".join(f"{column} IS NOT NULL" for column in quoted_columns)


def _text_or_none(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None
