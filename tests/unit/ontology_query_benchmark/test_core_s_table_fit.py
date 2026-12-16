"""Arm S admits every candidate table whose post-deny context fits its budget.

With no budget it keeps the core cap. A denied column's text never counts against the fit,
because the deny filter removes it before the prompt is built.
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.connectors.duckdb import DuckDBConnector
from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.models.context import SemanticCandidateSet
from sema.pipeline.context import prune_to_sco
from showcase.ontology_query_benchmark.core_s_provider import (
    CoreSContextProvider,
    without_denied,
)

pytestmark = pytest.mark.unit

QUESTION = "How many crates per bay?"
DENIED = f"{'serial_' * 3000}code"


def estimate(text: str) -> int:
    """Tokens at the provider's 4 characters per token."""
    return math.ceil(len(text) / 4)


def denied(column: str) -> bool:
    return column == DENIED


def _entity(table: str, confidence: float, *columns: str) -> dict[str, Any]:
    return {
        "type": "entity", "name": table.title(), "catalog": "cat", "schema": "main",
        "table": table, "confidence": confidence, "source": "retrieval", "status": "auto",
        "confidence_policy": "semantic",
        "columns": [{"column": c} for c in (f"{table}_id", *columns)],
    }


def _candidates() -> SemanticCandidateSet:
    tables = [_entity(f"bay{i:02d}", 0.95 - i * 0.01) for i in range(11)]
    return SemanticCandidateSet(
        query=QUESTION, candidates=[*tables, _entity("yard", 0.84, DENIED)],
    )


def _tables(**budget: Any) -> list[str]:
    provider = CoreSContextProvider(MagicMock(), **budget)
    provider.engine = SimpleNamespace(  # type: ignore[assignment]
        retrieve=lambda question: _candidates())
    provider(QUESTION, denied)
    assert provider.last_sco is not None
    return [a.table for a in provider.last_sco.physical_assets]


def _post_deny_tokens() -> int:
    sco = without_denied(prune_to_sco(_candidates(), max_entities=12), denied)
    dialect = DuckDBConnector.sql_dialect or ""
    return estimate(build_sql_prompt(sco, QUESTION, dialect, max_chars=sys.maxsize))


def test_with_no_budget_the_provider_keeps_the_core_cap() -> None:
    assert len(_tables()) == 10


def test_a_budget_every_table_fits_admits_every_candidate_table() -> None:
    assert len(_tables(budget_tokens=10**7)) == 12


def test_the_fit_judges_the_context_after_the_deny_filter() -> None:
    budget = _post_deny_tokens() * 2
    assert estimate(DENIED) > budget  # before the deny filter the twelfth table overflows

    assert _tables(budget_tokens=budget)[-1] == "yard"


def _with_values(count: int) -> SemanticCandidateSet:
    tables = [_entity(f"bay{i:02d}", 0.95 - i * 0.01) for i in range(11)]
    values = [
        {"type": "value", "property_name": "Kind", "column": "kind", "table": "yard",
         "code": f"K{i:04d}", "label": f"kind number {i:04d}", "confidence": 0.9}
        for i in range(count)
    ]
    return SemanticCandidateSet(
        query=QUESTION, candidates=[*tables, _entity("yard", 0.84, "kind"), *values],
    )


def test_value_lists_are_fitted_before_a_table_is_left_out() -> None:
    dialect = DuckDBConnector.sql_dialect or ""
    bare = prune_to_sco(_with_values(1), max_entities=12)
    budget = estimate(build_sql_prompt(bare, QUESTION, dialect, max_chars=sys.maxsize)) * 2
    full = prune_to_sco(_with_values(2000), max_entities=12)
    assert estimate(build_sql_prompt(full, QUESTION, dialect, max_chars=sys.maxsize)) > budget

    provider = CoreSContextProvider(MagicMock(), budget_tokens=budget)
    provider.engine = SimpleNamespace(  # type: ignore[assignment]
        retrieve=lambda question: _with_values(2000))
    provider(QUESTION, lambda _column: False)

    assert provider.last_sco is not None
    assert [a.table for a in provider.last_sco.physical_assets][-1] == "yard"
    (kinds,) = provider.last_sco.governed_values
    assert 0 < len(kinds.values) < 2000
    uncut = build_sql_prompt(provider.last_sco, QUESTION, dialect, max_chars=sys.maxsize)
    assert len(uncut) <= budget * 4
