"""A caller's fit fills the context with candidate tables, never fewer than the cap.

Twelve neutral tables with a cap of 10. A term admission is the most confident candidate,
so the cap's order, not raw confidence, decides which table yields first.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from sema.models.context import SemanticCandidateSet, SemanticContextObject
from sema.pipeline.context import prune_to_sco

pytestmark = pytest.mark.unit

HITS = [f"bay{i:02d}" for i in range(11)]
ADMITTED = "yard"


def _entity(table: str, confidence: float, source: str = "retrieval") -> dict[str, Any]:
    return {
        "type": "entity", "name": table.title(), "catalog": "cat", "schema": "main",
        "table": table, "confidence": confidence, "source": source, "status": "auto",
        "confidence_policy": "semantic", "columns": [{"column": f"{table}_id"}],
    }


def _candidates() -> SemanticCandidateSet:
    hits = [_entity(t, 0.9 - i * 0.01) for i, t in enumerate(HITS)]
    return SemanticCandidateSet(
        query="q", candidates=[_entity(ADMITTED, 0.99, "retrieval_term_admission"), *hits],
    )


def _tables(fits: Callable[[SemanticContextObject], bool] | None = None) -> list[str]:
    sco = prune_to_sco(_candidates(), max_entities=10, fits=fits)
    return [a.table for a in sco.physical_assets]


def test_with_no_fit_the_cap_keeps_the_ten_tables_of_today() -> None:
    sco = prune_to_sco(_candidates(), max_entities=10)

    assert [a.table for a in sco.physical_assets] == HITS[:10]


def test_a_fit_that_always_holds_admits_every_candidate_table() -> None:
    assert _tables(lambda _: True) == [*HITS, ADMITTED]


def test_a_fit_that_holds_up_to_eleven_tables_admits_the_caps_first_eleven() -> None:
    assert _tables(lambda sco: len(sco.physical_assets) <= 11) == HITS


def test_a_fit_that_never_holds_keeps_the_ten_tables_of_today() -> None:
    assert _tables(lambda _: False) == HITS[:10]
