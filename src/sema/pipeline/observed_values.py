"""Build step: a short, repeating text or boolean column's values, as its value set.

Runs in the coded-column step, after its bindings, on every column no binding decided. The
values are read from the data, so no model call decides them. A code keeps the label a
decoded value already gave it.
"""
from __future__ import annotations

from collections.abc import Iterable

from sema.engine.join_detector_utils import Profiles, column_key, is_text, normalize_type
from sema.engine.warehouse_lookup import WarehouseValues
from sema.graph.concept_value_set import (
    CodedMember,
    ValueSetColumn,
    materialize_coded_value_set,
)
from sema.graph.loader import GraphLoader
from sema.models.extraction import ExtractedColumn


def write_observed_value_sets(
    loader: GraphLoader, values: WarehouseValues, columns: Iterable[ExtractedColumn],
    profiles: Profiles, bound: int, schema: str,
) -> int:
    """Write each listable column's values; return how many columns got a value set."""
    written = 0
    for column in columns:
        if not _listable(column, profiles, bound):
            continue
        counts = values.counts(column_key(column))
        if not counts or all(rows == 1 for value, rows in counts.items() if value is not None):
            continue
        _write(loader, column, counts, schema)
        written += 1
    return written


def _listable(column: ExtractedColumn, profiles: Profiles, bound: int) -> bool:
    stats = profiles.get(column_key(column))
    listed_type = is_text(column) or normalize_type(column.data_type) == "boolean"
    return listed_type and stats is not None and 0 < stats[0] <= bound


def _write(
    loader: GraphLoader, column: ExtractedColumn, counts: dict[str | None, int], schema: str,
) -> None:
    held = sorted((str(value), rows) for value, rows in counts.items() if value is not None)
    materialize_coded_value_set(
        loader,
        column=ValueSetColumn(column.catalog, column.schema, column.table_name, column.name),
        vocabulary=f"{column.table_name}_{column.name}_values",
        members=[CodedMember(value, None, rows, False) for value, rows in held],
        edge={"verification": "observed", "observed_distinct": len(held),
              "null_rows": counts.get(None, 0)},
        source_schema=schema,
        # No label is claimed, so any decoded label of a later build outranks these terms.
        confidence=0.0,
    )
