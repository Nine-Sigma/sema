"""Build step: two facts about a column, counted on the data with no model.

(a) Each column's NULL share and each numeric-typed column's zero share: one statement per
relation. (b) Each numeric column that holds one value on every row of an entity, for each
entity key the identity step states that several rows of the relation share: one statement per
relation and key. A count left undecided writes no fact. Runs after the identity step.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlglot import exp
from sqlglot.errors import SqlglotError

from sema.connectors.base import Connector
from sema.engine.identity_utils import Relation
from sema.engine.warehouse_lookup import RelationEvidence
from sema.graph.loader import GraphLoader
from sema.graph.loader_utils import fetch_columns_by_schema
from sema.graph.queries import CypherQueries
from sema.log import logger
from sema.models.assertions import STATED_GRADES
from sema.models.config import BuildConfig
from sema.models.extraction import ExtractedColumn


@dataclass(frozen=True)
class ColumnFactCounts:
    """Columns whose shares were written, columns noted as one value per entity, and
    statements left undecided."""

    columns: int = 0
    constant: int = 0
    undecided: int = 0


def run_column_facts(
    loader: GraphLoader, connector: Connector, config: BuildConfig, schemas: list[str],
    run_id: str,
) -> ColumnFactCounts:
    """Write each column's shares and the entities it holds one value for; return the counts.
    `run_id` is unused: the step has the shape of every build step and writes no assertion."""
    if not config.enable_fk_detection:
        # Off whenever the build may read no data, as for the steps that count beside this one.
        return ColumnFactCounts()
    relations: dict[Relation, list[ExtractedColumn]] = {}
    for schema in schemas:
        for column in fetch_columns_by_schema(loader, schema):
            # A node with no ref was merged by another write, for a column the warehouse may
            # not hold: naming it would fail the relation's one statement.
            if column.ref is not None:
                relations.setdefault((column.schema, column.table_name), []).append(column)
    if not relations:
        return ColumnFactCounts()
    evidence = RelationEvidence(connector, config.catalog)
    keys = _entity_keys(loader, config.catalog, schemas)
    facts: list[dict[str, Any]] = []
    undecided = 0
    for relation, columns in relations.items():
        found, left = _relation_facts(evidence, relation, columns, keys.get(relation, {}),
                                      connector.sql_dialect)
        facts += found
        undecided += left
    if facts:
        # Every column of a counted relation is set, so a fact the data no longer holds goes:
        # a property set to null is removed.
        loader._run(
            "UNWIND $facts AS f MATCH (c:Column {table_name: f.table, schema_name: f.schema, "
            "catalog: f.catalog, name: f.column}) "
            "SET c.null_share = f.null_share, c.zero_share = f.zero_share, "
            "c.constant_per = f.constant_per",
            facts=facts,
        )
    counts = ColumnFactCounts(len(facts), sum(1 for f in facts if f["constant_per"]), undecided)
    logger.info(f"Column facts: shares on {counts.columns} columns, {counts.constant} hold one "
                f"value per entity; {counts.undecided} counts undecided")
    return counts


def _entity_keys(
    loader: GraphLoader, catalog: str, schemas: list[str],
) -> dict[Relation, dict[tuple[str, ...], list[str]]]:
    """Per relation, each entity key of a stated grade with the entities that have it."""
    found: dict[Relation, dict[tuple[str, ...], list[str]]] = {}
    rows = loader._run_read(CypherQueries.keyed_entity_edges(), catalog=catalog,
                            key_schemas=schemas)
    for row in rows:
        if row.get("verification") in STATED_GRADES and row.get("key_columns"):
            held = found.setdefault((row["schema"], row["table"]), {})
            held.setdefault(tuple(row["key_columns"]), []).append(row["entity"])
    return found


def _relation_facts(
    evidence: RelationEvidence, relation: Relation, columns: Sequence[ExtractedColumn],
    keys: Mapping[tuple[str, ...], Sequence[str]], dialect: str | None,
) -> tuple[list[dict[str, Any]], int]:
    """The relation's column facts and the statements left undecided; no fact at all when its
    own scan is undecided."""
    names = [c.name for c in columns]
    numeric = [c.name for c in columns if _numeric(c.data_type, dialect)]
    counted = evidence.null_and_zero_rows(relation, names, numeric)
    if counted is None:
        return [], 1
    rows, nulls, zeros = counted
    constant: dict[str, list[str]] = {}
    undecided = 0
    for key, entities in keys.items():
        # A column that is NULL on every row holds no value to repeat.
        attributes = [c for c in numeric if c not in key and nulls[c] < rows]
        if not attributes or not set(key) <= set(names):
            continue
        found = evidence.differing(relation, key, attributes)
        if found is None:
            undecided += 1
            continue
        several, differ = found
        for column in (a for a in attributes if several and differ[a] == 0):
            constant.setdefault(column, []).extend(entities)
    return [
        {"catalog": c.catalog, "schema": c.schema, "table": c.table_name, "column": c.name,
         "null_share": nulls[c.name] / rows if rows else None,
         "zero_share": zeros[c.name] / rows if rows and c.name in zeros else None,
         "constant_per": sorted(set(constant.get(c.name, []))) or None}
        for c in columns
    ], undecided


def _numeric(data_type: str | None, dialect: str | None) -> bool:
    """A type the dialect reads as a number; a bit string, an unreadable type and a column
    with no type are not."""
    if not data_type:
        return False
    try:
        kind = exp.DataType.build(data_type, dialect=dialect)
    except SqlglotError:
        return False
    return kind.is_type(*exp.DataType.NUMERIC_TYPES) and not kind.is_type(exp.DataType.Type.BIT)
