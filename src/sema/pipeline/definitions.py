"""Build step: the definitions a dictionary states, on the columns and relations they describe.

An entity's definitions land only when the entity resolves to a loaded relation: the one an
accepted declared join binds it to, else each relation of its own name. One that resolves to
none places nothing and is counted. Runs once every table of the run is built.
"""
from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from sema.connectors.base import Connector
from sema.engine.declared_join_utils import DictionaryEntity, bind_declared
from sema.engine.identity_utils import Counts, Relation
from sema.engine.join_detector_utils import normalized_name
from sema.engine.warehouse_lookup import RelationEvidence
from sema.graph.loader import GraphLoader
from sema.graph.loader_utils import fetch_columns_by_schema
from sema.log import logger
from sema.models.assertions import Assertion, AssertionPredicate
from sema.models.config import BuildConfig
from sema.models.extraction import ExtractedColumn
from sema.models.physical_key import CanonicalRef
from sema.pipeline.dictionary_import_utils import Dictionary, read_dictionary

@dataclass(frozen=True)
class DefinitionCounts:
    """Definitions set on columns and on relations, and those that landed on neither."""

    columns: int = 0
    tables: int = 0
    unplaced: int = 0


def run_definitions(
    loader: GraphLoader, connector: Connector, config: BuildConfig, schemas: list[str],
    run_id: str,
) -> DefinitionCounts:
    """Set each stated definition on the column or relation it describes; return the counts."""
    if config.concept_staging is None:
        # With join detection off no earlier step reads the dictionary; a spec with no
        # staging file must not start failing the build here.
        return DefinitionCounts()
    dictionary = read_dictionary(config.concept_spec, config.concept_staging)
    if dictionary is None or not any(e.definitions or e.description for e in dictionary.entities):
        return DefinitionCounts()
    every = [c for schema in schemas for c in fetch_columns_by_schema(loader, schema)]
    bound = _bound(dictionary, every, connector, config)
    # Each text with the column it is on, or with any column of the relation it is on.
    columns: dict[tuple[str, ...], tuple[ExtractedColumn, str]] = {}
    tables: dict[tuple[str, ...], tuple[ExtractedColumn, str]] = {}
    unplaced = 0
    for entity in dictionary.entities:
        held = _resolved(entity, every, bound.get(entity.name))
        for prop, text in entity.definitions:
            named = [c for c in held if normalized_name(c.name) == normalized_name(prop)]
            columns.update({(*_relation_key(c), c.name): (c, text) for c in named})
            unplaced += 0 if named else 1
        if entity.description:
            tables.update({_relation_key(c): (c, entity.description) for c in held})
            unplaced += 0 if held else 1
    _write(loader, list(columns.values()), list(tables.values()), run_id)
    counts = DefinitionCounts(len(columns), len(tables), unplaced)
    logger.info(f"Definitions placed: {counts.columns} on columns, {counts.tables} on "
                f"relations; {counts.unplaced} unplaced")
    return counts


def _bound(
    dictionary: Dictionary, every: Sequence[ExtractedColumn], connector: Connector,
    config: BuildConfig,
) -> dict[str, Relation]:
    """The relation each entity an accepted declared join binds is. A join is accepted on
    counts of the data, so none is read with join detection off or with no declared join."""
    if not (config.enable_fk_detection and dictionary.declared_joins):
        return {}
    names: dict[Relation, list[str]] = {}
    for column in every:
        names.setdefault((column.schema, column.table_name), []).append(column.name)
    counts = Counts(RelationEvidence(connector, config.catalog))
    return bind_declared(dictionary.entities, dictionary.declared_joins, names, counts).bound


def _resolved(
    entity: DictionaryEntity, every: Sequence[ExtractedColumn], bound: Relation | None,
) -> list[ExtractedColumn]:
    """Every column of the relation a declared join binds the entity to, else of each relation
    of the entity's own name; none when it resolves to no relation."""
    if bound is not None:
        return [c for c in every if (c.schema, c.table_name) == bound]
    own = normalized_name(entity.name.rpartition(".")[2])
    return [c for c in every if normalized_name(c.table_name) == own]


def _relation_key(column: ExtractedColumn) -> tuple[str, str, str]:
    return column.catalog, column.schema, column.table_name


def _write(
    loader: GraphLoader, columns: Sequence[tuple[ExtractedColumn, str]],
    tables: Sequence[tuple[ExtractedColumn, str]], run_id: str,
) -> None:
    """`Column.definition` and `Table.definition`, the properties the query path reads, and
    one `has_description` assertion for each."""
    # shortcut: a definition the dictionary no longer states stays until its table is rebuilt;
    # clear the run's schemas first once a dictionary edit must retract one.
    if columns:
        loader._run(
            "UNWIND $definitions AS d MATCH (c:Column {table_name: d.table, schema_name: "
            "d.schema, catalog: d.catalog, name: d.column}) SET c.definition = d.text",
            definitions=[{**_keys(c), "column": c.name, "text": text} for c, text in columns],
        )
    if tables:
        loader._run(
            "UNWIND $definitions AS d MATCH (t:Table {name: d.table, schema_name: d.schema, "
            "catalog: d.catalog}) SET t.definition = d.text",
            definitions=[{**_keys(c), "text": text} for c, text in tables],
        )
    stated = [
        *((c.ref, c, text) for c, text in columns),
        *((_table_ref(c.ref) if c.ref else None, c, text) for c, text in tables),
    ]
    for subject, column, text in stated:
        if subject:
            loader.store_assertion(_assertion(subject, text, run_id, column.schema),
                                   source_schema=column.schema)


def _keys(column: ExtractedColumn) -> dict[str, Any]:
    catalog, schema, table = _relation_key(column)
    return {"catalog": catalog, "schema": schema, "table": table}


def _table_ref(column_ref: str) -> str:
    key = CanonicalRef.parse(column_ref)
    return CanonicalRef.build(column_ref.split("://", 1)[0], replace(key, column=None))


def _assertion(subject: str, text: str, run_id: str, schema: str) -> Assertion:
    return Assertion(
        id=str(uuid.uuid4()), subject_ref=subject, predicate=AssertionPredicate.HAS_DESCRIPTION,
        payload={"value": text}, source="dictionary_declared", confidence=1.0, run_id=run_id,
        observed_at=datetime.now(timezone.utc), source_schema=schema,
    )
