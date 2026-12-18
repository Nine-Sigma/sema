"""The key the identity proposer is shown: the graded key, else the one set that is unique on
the data and stays open only for NULL rows or an uncounted subset."""
from __future__ import annotations

from unittest.mock import MagicMock

from sema.engine.identity_utils import KeyFact, prompt_key
from sema.models.extraction import ExtractedColumn
from sema.pipeline.identity import _proposals


def _fact(columns: tuple[str, ...], holds: bool | None, distinct: int, rows: int = 10) -> KeyFact:
    return KeyFact(columns, holds, rows, distinct, 0)


def test_the_graded_key_is_shown() -> None:
    key = _fact(("id",), True, 10)
    assert prompt_key([_fact(("kind",), False, 3), key]) is key


def test_a_unique_set_open_for_null_rows_is_shown_when_no_key_grades() -> None:
    pair = _fact(("doc", "version"), None, 10)
    assert prompt_key([_fact(("kind",), False, 3), pair]) is pair


def test_two_open_unique_sets_show_none() -> None:
    assert prompt_key([_fact(("a", "b"), None, 10), _fact(("c", "d"), None, 10)]) is None


def test_a_tie_of_passing_sets_shows_none() -> None:
    assert prompt_key([_fact(("code",), True, 10), _fact(("label",), True, 10)]) is None


def test_a_tie_of_passing_sets_beside_an_open_unique_set_shows_the_open_set() -> None:
    pair = _fact(("doc", "version"), None, 10)
    assert prompt_key([_fact(("id",), True, 10), _fact(("uuid",), True, 10), pair]) is pair


def test_an_uncounted_or_repeating_set_is_not_shown() -> None:
    assert prompt_key([KeyFact(("a",), None, None, None, None), _fact(("b",), None, 9)]) is None


def test_the_proposer_prompt_names_the_open_unique_set_as_the_row_key() -> None:
    relation = ("main", "filings")
    columns = [ExtractedColumn(name=n, table_name="filings", schema="main", catalog="c",
                               data_type="VARCHAR") for n in ("doc", "version")]
    facts = {relation: {frozenset(("doc", "version")): _fact(("doc", "version"), None, 10)}}
    counts = MagicMock()
    counts.rows.return_value, counts.distinct.return_value, counts.null_rows.return_value = 10, 9, 0
    client = MagicMock()
    client.invoke.return_value = None
    _proposals(client, {relation: columns}, facts, {relation: (None, None)}, counts)
    assert "Row key: doc, version." in client.invoke.call_args.args[0]
