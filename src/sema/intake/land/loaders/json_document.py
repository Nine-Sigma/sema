"""Land JSON documents as staging relations.

``source`` is one ``.json`` file or a directory of them (not recursive). Each array of
objects lands as one relation named from its member path joined by ``__``; an object's
scalar members are its columns, and a nested plain object flattens into its owner's row as
``<member>__<scalar>`` columns. An array of scalars, or of mixed values, lands as
``(_parent, value)`` rows. Top-level scalars land as a 1-row ``document`` relation, and a
root array lands as ``document``. Every row carries ``_sema_locator``, the file name, ``#``,
the JSON pointer of its array and ``!<index>``; a row nested in an array element carries
that element's locator as ``_parent``, so a parent is unique across a directory. A
directory adds ``_document``, the file name. An array empty in every document lands no
relation, since it has no columns. Types follow the JSON values; a member whose values mix
types lands as text, with non-text values as their JSON text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa

from sema.ingest.duckdb_staging import Staging
from sema.intake.land.landing import (
    LOCATOR_COLUMN,
    LOCATOR_ROW_SEPARATOR,
    SHEET_SEPARATOR,
    LandedRelation,
    LandResult,
    Provenance,
    utc_now,
)
from sema.intake.land.loaders.base import (
    DEFAULT_POLICY_CLASS,
    ensure_schema,
    file_digest,
    provenance,
    relation_name,
    write_arrow,
)


def land_json(
    source: Path | str,
    staging: Staging,
    *,
    schema: str,
    policy_class: str = DEFAULT_POLICY_CLASS,
) -> LandResult:
    path = Path(source)
    documents = json_files(path)
    if not documents:
        raise FileNotFoundError(f"no .json file found at {path}")
    walk = _Walk(directory=path.is_dir())
    for document in documents:
        walk.document(document)
    ensure_schema(staging, schema)
    origin = provenance(
        path, "json", "1", "row", landed_at=utc_now(), policy_class=policy_class
    )
    relations = [
        _write(staging, schema, name, rows, origin) for name, rows in walk.rows.items()
    ]
    return LandResult(
        medium="json",
        source_identity=tuple((d.name, file_digest(d)) for d in documents),
        relations=tuple(sorted(relations, key=lambda r: r.name)),
        policy_class=policy_class,
    )


def json_files(source: Path) -> list[Path]:
    """A ``.json`` file, or the ``.json`` files of a directory; maybe none."""
    candidates = list(source.iterdir()) if source.is_dir() else [source]
    return sorted(
        (p for p in candidates if p.is_file() and p.suffix.lower() == ".json"),
        key=lambda p: p.name,
    )


class _Walk:
    """Each relation's rows across the documents, keyed by relation name."""

    def __init__(self, *, directory: bool) -> None:
        self._directory = directory
        self._base: dict[str, Any] = {}
        self._paths: dict[str, tuple[str, ...]] = {}
        self.rows: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _reserved() -> tuple[str, ...]:
        return ("_parent", "_document", LOCATOR_COLUMN)

    def document(self, path: Path) -> None:
        data = json.loads(path.read_bytes())
        self._base = {"_document": path.name} if self._directory else {}
        root = f"{path.name}#"
        if isinstance(data, list):
            self._array(data, (), root, None)
            return
        is_object = isinstance(data, dict)
        row = self._members(data, (), (), root, None) if is_object else {"value": data}
        if row:
            self._add((), row, root, None)

    def _members(
        self,
        obj: dict[str, Any],
        prefix: tuple[str, ...],
        path: tuple[str, ...],
        pointer: str,
        owner: str | None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for key, value in obj.items():
            step = f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}"
            if isinstance(value, dict):
                row.update(self._members(value, (*prefix, key), (*path, key), step, owner))
            elif isinstance(value, list):
                self._array(value, (*path, key), step, owner)
            else:
                row[self._column((*prefix, key))] = value
        return row

    def _column(self, parts: tuple[str, ...]) -> str:
        name = SHEET_SEPARATOR.join(parts)
        if name in self._reserved():
            raise ValueError(f"member {name} collides with the loader column {name}")
        return name

    def _array(
        self, items: list[Any], path: tuple[str, ...], pointer: str, owner: str | None
    ) -> None:
        objects = all(isinstance(item, dict) for item in items)
        for index, item in enumerate(items):
            locator = f"{pointer}{LOCATOR_ROW_SEPARATOR}{index}"
            members = (
                self._members(item, (), path, f"{pointer}/{index}", locator)
                if objects
                else {"value": item}
            )
            self._add(path, members, locator, owner)

    def _add(
        self,
        path: tuple[str, ...],
        members: dict[str, Any],
        locator: str,
        owner: str | None,
    ) -> None:
        name = relation_name(SHEET_SEPARATOR.join(path)) if path else "document"
        seen = self._paths.setdefault(name.lower(), path)
        if seen != path:
            raise ValueError(
                f"members {'.'.join(seen) or 'at the root'} and {'.'.join(path)} "
                f"both land as relation {name}; rename one"
            )
        parent = {} if owner is None else {"_parent": owner}
        row = {**self._base, **parent, **members, LOCATOR_COLUMN: locator}
        self.rows.setdefault(name, []).append(row)


def _write(
    staging: Staging,
    schema: str,
    name: str,
    rows: list[dict[str, Any]],
    origin: Provenance,
) -> LandedRelation:
    seen = dict.fromkeys(key for row in rows for key in row)
    columns = [c for c in seen if c != LOCATOR_COLUMN] + [LOCATOR_COLUMN]
    values = {c: [row.get(c) for row in rows] for c in columns}
    types = {c: _column_type(v) for c, v in values.items()}
    arrow = {
        "VARCHAR": pa.string(),
        "BIGINT": pa.int64(),
        "DOUBLE": pa.float64(),
        "BOOLEAN": pa.bool_(),
    }
    table = pa.table({
        c: pa.array([_cell(v, types[c]) for v in values[c]], arrow[types[c]])
        for c in columns
    })
    write_arrow(staging, schema, name, table, types)
    return LandedRelation(
        schema=schema,
        name=name,
        columns=tuple(types.items()),
        row_count=len(rows),
        provenance=origin,
        empty_columns=tuple(c for c, v in values.items() if all(x is None for x in v)),
    )


def _column_type(values: list[Any]) -> str:
    """The DuckDB type every present value fits, else text; a JSON boolean is no number."""
    present = [v for v in values if v is not None]
    if not present:
        return "VARCHAR"
    if all(isinstance(v, bool) for v in present):
        return "BOOLEAN"
    if all(_is_bigint(v) for v in present):
        return "BIGINT"
    if all(_is_bigint(v) or isinstance(v, float) for v in present):
        return "DOUBLE"
    return "VARCHAR"


def _is_bigint(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and (
        -(2**63) <= value < 2**63
    )


def _cell(value: Any, duckdb_type: str) -> Any:
    if value is None or duckdb_type in ("BIGINT", "BOOLEAN"):
        return value
    if duckdb_type == "DOUBLE":
        return float(value)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
