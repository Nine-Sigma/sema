"""Pick the existing loader for a source by its medium, from the smallest evidence.

A SQLite header means a semantic-sql file, a DuckDB header a database file, a directory
holding every required Athena file an Athena bundle, a ``.sql`` file a DDL dictionary,
a ``.json`` file, or a directory of them with no tabular file, JSON documents, and any
file the tabular loader reads a tabular source. A warehouse is never a path, so
it is not detected here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sema.ingest.duckdb_staging import Staging
from sema.intake.land.landing import LandResult, Medium
from sema.intake.land.loaders.athena import REQUIRED_VOCAB_FILES, land_athena_bundle
from sema.intake.land.loaders.database import land_database
from sema.intake.land.loaders.dictionary import land_ddl
from sema.intake.land.loaders.json_document import json_files, land_json
from sema.intake.land.loaders.semsql import land_semsql
from sema.intake.land.loaders.tabular import land_tabular, supported_files

__all__ = ["NoLoaderError", "detect_medium", "land_source"]

SQLITE_HEADER = b"SQLite format 3\x00"
DUCKDB_MAGIC = b"DUCK"
DUCKDB_MAGIC_OFFSET = 8
DDL_SUFFIX = ".sql"

Loader = Callable[..., LandResult]
LOADERS: dict[Medium, Loader] = {
    "semsql": land_semsql,
    "athena": land_athena_bundle,
    "database": land_database,
    "dictionary": land_ddl,
    "json": land_json,
    "tabular": land_tabular,
}


class NoLoaderError(ValueError):
    """No loader reads the source; nothing is landed."""

    def __init__(self, source: Path) -> None:
        self.source = source
        super().__init__(f"no loader reads {source.name} ({source})")


def detect_medium(source: Path) -> Medium | None:
    if source.is_file() and _header(source, len(SQLITE_HEADER)) == SQLITE_HEADER:
        return "semsql"
    if source.is_file() and _is_duckdb(source):
        return "database"
    if source.is_file() and source.suffix.lower() == DDL_SUFFIX:
        return "dictionary"
    if source.is_dir() and all((source / name).is_file() for name in REQUIRED_VOCAB_FILES):
        return "athena"
    if json_files(source) and not supported_files(source):
        return "json"
    return "tabular" if supported_files(source) else None


def land_source(source: Path, staging: Staging, *, schema: str) -> LandResult:
    medium = detect_medium(source)
    if medium is None:
        raise NoLoaderError(source)
    return LOADERS[medium](source, staging, schema=schema)


def _is_duckdb(path: Path) -> bool:
    end = DUCKDB_MAGIC_OFFSET + len(DUCKDB_MAGIC)
    return _header(path, end)[DUCKDB_MAGIC_OFFSET:] == DUCKDB_MAGIC


def _header(path: Path, size: int) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)
