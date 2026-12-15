"""The observed value sets: what the data holds in a short, repeating column, written as is."""

from __future__ import annotations

from typing import Any

import pytest

from sema.models.extraction import ExtractedColumn
from sema.pipeline.observed_values import write_observed_value_sets

pytestmark = pytest.mark.unit

SCHEMA = "s"


def _col(name: str, data_type: str = "STRING") -> ExtractedColumn:
    return ExtractedColumn(name=name, table_name="person", catalog="cat", schema=SCHEMA,
                           data_type=data_type, nullable=True, ref=f"ref/{name}")


class Values:
    """Rows per value of a column, as the warehouse groups them; records each read."""

    def __init__(self, counts: dict[str, dict[str | None, int]]) -> None:
        self._counts, self.read = counts, []

    def counts(self, key: tuple[str, str, str]) -> dict[str | None, int] | None:
        self.read.append(key[2])
        return self._counts.get(key[2])


class Loader:
    """Keeps the value sets, terms and members the step writes."""

    def __init__(self) -> None:
        self.edges: dict[str, dict[str, Any]] = {}
        self.terms: list[dict[str, Any]] = []
        self.members: dict[str, dict[str, int]] = {}

    def upsert_value_set(self, *_: Any, column_ref: str, edge: dict[str, Any], **__: Any) -> None:
        self.edges[column_ref] = edge

    def _run_read(self, *_: Any, **__: Any) -> list[dict[str, Any]]:
        return []

    def _run(self, cypher: str, **params: Any) -> None:
        self.terms.extend(params["rows"])

    def add_term_to_value_set(self, code: str, _name: str, *, value_set_ref: str, rows: int,
                              **__: Any) -> None:
        self.members.setdefault(value_set_ref, {})[code] = rows


GENDER = {"Male": 40, "Female": 55, "Unknown": 5, None: 3}


def _write(columns: list[ExtractedColumn], counts: dict[str, dict[str | None, int]],
           profiles: dict[str, tuple[int, int]], bound: int = 50) -> tuple[Loader, Values, int]:
    loader, values = Loader(), Values(counts)
    written = write_observed_value_sets(
        loader, values, columns,  # type: ignore[arg-type]
        {(SCHEMA, "person", name): stats for name, stats in profiles.items()}, bound, SCHEMA,
    )
    return loader, values, written


def test_a_repeating_text_column_within_the_bound_holds_every_value_it_holds() -> None:
    loader, _, written = _write([_col("gender")], {"gender": GENDER}, {"gender": (3, 103)})

    assert written == 1
    ref = "cat.s.person.gender"
    assert loader.members[ref] == {"Male": 40, "Female": 55, "Unknown": 5}
    assert loader.edges[ref] == {"verification": "observed", "observed_distinct": 3,
                                 "null_rows": 3}
    assert {t["label"] for t in loader.terms} == {None}, "no label: a decoded one stays"


def test_a_boolean_column_is_listed() -> None:
    loader, _, _ = _write([_col("smoker", "BOOLEAN")], {"smoker": {"true": 9, "false": 4}},
                          {"smoker": (2, 13)})

    assert loader.members["cat.s.person.smoker"] == {"true": 9, "false": 4}


@pytest.mark.parametrize(("column", "stats"), [
    (_col("age", "INT"), (40, 103)),
    (_col("note"), (51, 103)),
    (_col("empty"), (0, 103)),
    (_col("untouched"), None),
])
def test_a_number_a_wide_column_or_one_never_profiled_is_not_read(
    column: ExtractedColumn, stats: tuple[int, int] | None,
) -> None:
    profiles = {} if stats is None else {column.name: stats}
    loader, values, written = _write([column], {column.name: GENDER}, profiles)

    assert (written, values.read, loader.edges) == (0, [], {})


def test_a_column_whose_values_never_repeat_is_a_key_not_a_value_set() -> None:
    loader, _, written = _write([_col("badge")], {"badge": {"a": 1, "b": 1, None: 7}},
                                {"badge": (2, 9)})

    assert (written, loader.edges) == (0, {})
