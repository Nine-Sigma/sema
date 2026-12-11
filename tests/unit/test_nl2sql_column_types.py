"""Amendment 4, item 4.A: a column's stored type reaches the column line of the prompt.

A neutral stand-in candidate set goes through `prune_to_sco` and the core renderer. A column
with no type, or with the placeholder a writer stores when it read none, renders as before.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.models.context import SemanticCandidateSet
from sema.pipeline.context import prune_to_sco

pytestmark = pytest.mark.unit


def _column(name: str, data_type: str | None) -> dict[str, Any]:
    column: dict[str, Any] = {"property": name, "column": name, "semantic_type": "free_text"}
    if data_type is not None:
        column["data_type"] = data_type
    return column


def _context(*columns: dict[str, Any]) -> list[str]:
    candidate = {
        "type": "entity", "name": "Crate", "catalog": "cat", "schema": "main",
        "table": "crate", "confidence": 0.8, "source": "retrieval", "status": "auto",
        "confidence_policy": "semantic", "columns": list(columns),
    }
    sco = prune_to_sco(SemanticCandidateSet(query="crates", candidates=[candidate]))
    return [line for line in render_sections(sco, "duckdb") if "cat.main.crate:" in line]


def test_a_date_and_a_text_column_render_their_types() -> None:
    [line] = _context(_column("shipped_on", "DATE"), _column("note", "VARCHAR"))

    assert line == "  cat.main.crate: shipped_on (type: DATE), note (type: VARCHAR)"


def test_a_column_with_no_type_renders_as_before() -> None:
    [line] = _context(_column("crate_id", None), _column("shipped_on", "DATE"))

    assert line == "  cat.main.crate: crate_id, shipped_on (type: DATE)"


def test_the_placeholder_for_an_unread_type_renders_as_no_type() -> None:
    [line] = _context(_column("crate_id", "UNKNOWN"))

    assert line == "  cat.main.crate: crate_id"


def test_the_type_drops_before_the_definition_when_the_prompt_is_over_budget() -> None:
    column = {**_column("shipped_on", "DATE"), "definition": "the day the crate left"}
    candidate = {
        "type": "entity", "name": "Crate", "catalog": "cat", "schema": "main",
        "table": "crate", "confidence": 0.8, "source": "retrieval", "status": "auto",
        "confidence_policy": "semantic", "columns": [column],
    }
    sco = prune_to_sco(SemanticCandidateSet(query="crates", candidates=[candidate]))
    full = build_sql_prompt(sco, "q", "duckdb", max_chars=sys.maxsize)
    untyped = full.replace("type: DATE; ", "")

    assert "shipped_on (type: DATE; definition: the day the crate left)" in full
    assert build_sql_prompt(sco, "q", "duckdb", max_chars=len(full)) == full
    assert build_sql_prompt(sco, "q", "duckdb", max_chars=len(untyped)) == untyped
    assert "shipped_on (definition: the day the crate left)" in untyped
