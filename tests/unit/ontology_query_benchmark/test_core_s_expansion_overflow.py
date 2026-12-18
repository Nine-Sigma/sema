"""Arm S counts its budget as the core fit does: the compiled expansion relations' lines sit
outside it, so they never make a context overflow."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from showcase.ontology_query_benchmark import runner_utils as ru
from showcase.ontology_query_benchmark.core_s_provider import CoreSContextProvider
from tests.unit.test_nl2sql_expansion_relations import _anchor, _section, _sco

pytestmark = pytest.mark.unit


def _context(harness: SimpleNamespace, slack: int) -> tuple[object, int, int]:
    sco = _sco(_anchor())
    provider = CoreSContextProvider(MagicMock())
    provider.engine = SimpleNamespace(retrieve=lambda question: None)  # type: ignore[assignment]
    with patch("showcase.ontology_query_benchmark.core_s_provider.prune_to_sco",
               return_value=sco):
        text = provider("q", lambda name: False).text
    section = _section(sco)
    assert section and section in text
    estimate = harness.context.estimate_tokens
    budget = estimate(text.replace("\n" + section, "")) + slack
    arm = ru.SArmContext(harness, lambda q, denied: provider("q", denied), budget, lambda n: False)
    with patch("showcase.ontology_query_benchmark.core_s_provider.prune_to_sco",
               return_value=sco):
        return arm("q"), estimate(text), budget


def test_expansion_lines_alone_never_make_arm_s_overflow(harness: SimpleNamespace) -> None:
    context, tokens, budget = _context(harness, slack=0)

    assert tokens > budget
    assert context.overflow is False  # type: ignore[attr-defined]


def test_a_context_past_the_budget_without_its_expansion_lines_still_overflows(
    harness: SimpleNamespace,
) -> None:
    context, _, _ = _context(harness, slack=-1)

    assert context.overflow is True  # type: ignore[attr-defined]
