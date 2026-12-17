"""JSON loader: each array of objects in a document lands as one relation.

Pinned API (``sema.intake.land.loaders.json_document``)::

    land_json(source, staging, *, schema, policy_class=DEFAULT_POLICY_CLASS) -> LandResult

- ``source`` is one ``.json`` file or a directory of them (not recursive).
- Each array of objects lands as one relation named from its member path, joined by
  ``__`` (``groups``, ``groups__members``). An object's scalar members are columns; a
  nested plain object flattens into its owner's row as ``<member>__<scalar>``.
- An array of scalars lands as a ``(_parent, value)`` child relation.
- Top-level scalars land as a 1-row ``document`` relation; a root array lands as
  ``document``.
- Every row carries ``_sema_locator``: ``<file name>#<JSON pointer of the array>!<index>``
  (``<file name>#`` for the document row). A row nested in an array element carries
  ``_parent``, the locator of that element, so it is unique across a directory. Arrays
  owned by the document itself carry no ``_parent``.
- A directory adds ``_document`` (the file name) to every row.
- An array that is empty in every document lands no relation. Row counts equal array
  lengths. Types follow the JSON values: a member with mixed types lands as text.
- A relation-name collision or a member named like a loader column fails the landing.
- Detection: a ``.json`` file is ``"json"``; so is a directory holding ``.json`` files and
  no tabular file. A directory with a tabular file stays ``"tabular"``; a DuckDB file
  named ``.json`` stays ``"database"``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest

from sema.ingest.duckdb_staging import Staging
from sema.intake.land.landing import LandResult

pytestmark = pytest.mark.unit

SCHEMA = "land_json"


def _first() -> dict[str, Any]:
    return {
        "title": "alpha",
        "version": 2,
        "settings": {"mode": "strict", "limits": [10, 20]},
        "groups": [
            {
                "label": "g1",
                "size": 3,
                "flag": True,
                "tags": ["x", "y"],
                "members": [{"code": "m1"}, {"code": "m2"}],
            },
            {"label": "g2", "size": "large", "flag": False, "tags": [], "members": []},
        ],
        "notes": [],
        "ratios": [1, 2.5],
    }


def _second() -> dict[str, Any]:
    return {
        "title": "beta",
        "groups": [
            {"label": "g3", "size": 1, "extra": None, "members": [{"code": "m3", "rank": 1}]}
        ],
    }


@pytest.fixture
def staging(tmp_path: Path) -> Iterator[Staging]:
    handle = Staging(str(tmp_path / "staging.duckdb"), schemas=())
    yield handle
    handle.close()


def _write(path: Path, document: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _land(source: Path, staging: Staging) -> LandResult:
    from sema.intake.land.loaders.json_document import land_json

    result: LandResult = land_json(source, staging, schema=SCHEMA)
    return result


def _rows(staging: Staging, name: str) -> list[dict[str, Any]]:
    cursor = staging.execute(f'SELECT * FROM "{SCHEMA}"."{name}"')
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def _detect(path: Path) -> Any:
    from sema.intake.land.loaders.detect import detect_medium

    return detect_medium(path)


def test_one_document_lands_each_array_as_a_relation(tmp_path: Path, staging: Staging) -> None:
    land = _land(_write(tmp_path / "a.json", _first()), staging)

    assert land.medium == "json"
    assert {r.name: r.row_count for r in land.relations} == {
        "document": 1,
        "settings__limits": 2,
        "groups": 2,
        "groups__tags": 2,
        "groups__members": 2,
        "ratios": 2,
    }
    assert all(r.schema == SCHEMA for r in land.relations)


def test_top_level_scalars_and_nested_objects_land_in_one_document_row(
    tmp_path: Path, staging: Staging
) -> None:
    _land(_write(tmp_path / "a.json", _first()), staging)

    assert _rows(staging, "document") == [
        {"title": "alpha", "version": 2, "settings__mode": "strict", "_sema_locator": "a.json#"}
    ]


def test_object_members_are_columns_and_mixed_types_land_as_text(
    tmp_path: Path, staging: Staging
) -> None:
    land = _land(_write(tmp_path / "a.json", _first()), staging)

    assert dict(land.relation("groups").columns) == {
        "label": "VARCHAR",
        "size": "VARCHAR",
        "flag": "BOOLEAN",
        "_sema_locator": "VARCHAR",
    }
    assert [(r["label"], r["size"], r["flag"]) for r in _rows(staging, "groups")] == [
        ("g1", "3", True),
        ("g2", "large", False),
    ]
    assert dict(land.relation("ratios").columns)["value"] == "DOUBLE"
    assert dict(land.relation("settings__limits").columns)["value"] == "BIGINT"


def test_an_array_of_scalars_lands_as_parent_value_rows(tmp_path: Path, staging: Staging) -> None:
    _land(_write(tmp_path / "a.json", _first()), staging)

    groups = {r["label"]: r["_sema_locator"] for r in _rows(staging, "groups")}
    tags = _rows(staging, "groups__tags")
    assert [(r["_parent"], r["value"]) for r in tags] == [(groups["g1"], "x"), (groups["g1"], "y")]
    assert set(tags[0]) == {"_parent", "value", "_sema_locator"}


def test_child_rows_carry_their_parent_locator(tmp_path: Path, staging: Staging) -> None:
    _land(_write(tmp_path / "a.json", _first()), staging)

    groups = {r["label"]: r["_sema_locator"] for r in _rows(staging, "groups")}
    members = _rows(staging, "groups__members")
    assert [(r["_parent"], r["code"]) for r in members] == [
        (groups["g1"], "m1"),
        (groups["g1"], "m2"),
    ]
    assert groups == {"g1": "a.json#/groups!0", "g2": "a.json#/groups!1"}
    assert members[1]["_sema_locator"] == "a.json#/groups/0/members!1"


def test_document_owned_arrays_carry_no_parent(tmp_path: Path, staging: Staging) -> None:
    land = _land(_write(tmp_path / "a.json", _first()), staging)

    for name in ("groups", "ratios", "settings__limits"):
        assert "_parent" not in dict(land.relation(name).columns)


def test_an_array_empty_everywhere_lands_no_relation(tmp_path: Path, staging: Staging) -> None:
    land = _land(_write(tmp_path / "a.json", _first()), staging)

    assert "notes" not in {r.name for r in land.relations}


def test_a_directory_unions_documents_and_adds_the_document_column(
    tmp_path: Path, staging: Staging
) -> None:
    _write(tmp_path / "docs" / "a.json", _first())
    _write(tmp_path / "docs" / "b.json", _second())

    land = _land(tmp_path / "docs", staging)

    counts = {r.name: r.row_count for r in land.relations}
    assert (counts["document"], counts["groups"], counts["groups__members"]) == (2, 3, 3)
    assert [r["_document"] for r in _rows(staging, "document")] == ["a.json", "b.json"]
    members = dict(land.relation("groups__members").columns)
    assert members["rank"] == "BIGINT" and members["_document"] == "VARCHAR"
    assert land.relation("groups").empty_columns == ("extra",)
    assert [name for name, _ in land.source_identity] == ["a.json", "b.json"]


def test_parents_at_the_same_index_in_two_documents_stay_distinct(
    tmp_path: Path, staging: Staging
) -> None:
    _write(tmp_path / "docs" / "a.json", _first())
    _write(tmp_path / "docs" / "b.json", _second())
    _land(tmp_path / "docs", staging)

    groups = {r["_sema_locator"]: r["label"] for r in _rows(staging, "groups")}
    owners = [groups[r["_parent"]] for r in _rows(staging, "groups__members")]
    assert owners == ["g1", "g1", "g3"]


def test_a_root_array_lands_as_the_document_relation(tmp_path: Path, staging: Staging) -> None:
    land = _land(_write(tmp_path / "r.json", [{"k": 1}, {"k": 2}]), staging)

    assert [(r.name, r.row_count) for r in land.relations] == [("document", 2)]
    assert [r["_sema_locator"] for r in _rows(staging, "document")] == ["r.json#!0", "r.json#!1"]


def test_recorded_columns_match_the_staged_types(tmp_path: Path, staging: Staging) -> None:
    land = _land(_write(tmp_path / "a.json", _first()), staging)

    for relation in land.relations:
        staged = staging.describe(SCHEMA, relation.name).columns
        assert relation.columns == tuple((n, c.type) for n, c in staged.items())
        assert relation.provenance.loader == "json"
        assert relation.provenance.locator_kind == "row"


@pytest.mark.parametrize(
    "document",
    [
        {"items": [{"_parent": "x"}]},
        {"a__b": [{"k": 1}], "a": {"b": [{"k": 2}]}},
    ],
    ids=["loader-column", "name-collision"],
)
def test_a_reserved_member_or_name_collision_fails(
    tmp_path: Path, staging: Staging, document: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        _land(_write(tmp_path / "c.json", document), staging)


def test_a_json_file_and_a_directory_of_them_are_detected_as_json(tmp_path: Path) -> None:
    single = _write(tmp_path / "docs" / "a.json", _first())
    _write(tmp_path / "docs" / "b.json", _second())

    assert (_detect(single), _detect(tmp_path / "docs")) == ("json", "json")


def test_a_directory_with_a_tabular_file_stays_tabular(tmp_path: Path) -> None:
    _write(tmp_path / "mixed" / "a.json", _first())
    (tmp_path / "mixed" / "t.csv").write_text("k,v\n1,2\n", encoding="utf-8")

    assert _detect(tmp_path / "mixed") == "tabular"


def test_a_duckdb_file_named_json_stays_a_database(tmp_path: Path) -> None:
    built = tmp_path / "built.duckdb"
    with duckdb.connect(str(built)) as con:
        con.execute("CREATE TABLE t AS SELECT 1 AS k")
    shutil.copyfile(built, tmp_path / "db.json")

    assert _detect(tmp_path / "db.json") == "database"


def test_land_source_routes_json_to_the_json_loader(tmp_path: Path, staging: Staging) -> None:
    from sema.intake.land.loaders.detect import land_source

    land = land_source(_write(tmp_path / "a.json", _first()), staging, schema=SCHEMA)

    assert land.medium == "json"
