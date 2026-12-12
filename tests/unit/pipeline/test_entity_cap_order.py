"""Amendment 4, item 4.C: the entity cap fills first with tables from entity hits.

A table that a property, term or anchor match admits takes only the slots the entity hits
leave, whatever its confidence. Each case has a decoy on the other side of the rule.
"""

from __future__ import annotations

from typing import Any

import pytest

from sema.models.context import SemanticCandidateSet
from sema.pipeline.context import prune_to_sco

pytestmark = pytest.mark.unit


def _entity(table: str, confidence: float, source: str = "retrieval") -> dict[str, Any]:
    return {
        "type": "entity", "name": table.title(), "catalog": "cat", "schema": "main",
        "table": table, "confidence": confidence, "source": source, "status": "auto",
        "confidence_policy": "semantic", "columns": [{"column": f"{table}_id"}],
    }


def _tables(candidates: list[dict[str, Any]], max_entities: int) -> list[str]:
    sco = prune_to_sco(
        SemanticCandidateSet(query="q", candidates=candidates), max_entities=max_entities,
    )
    return [a.table for a in sco.physical_assets]


def test_an_admitted_table_does_not_evict_an_entity_hit_at_a_full_cap() -> None:
    candidates = [
        _entity("crate", 0.8), _entity("dock", 0.8),
        _entity("yard", 0.95, "retrieval_term_admission"),
        _entity("gate", 0.95, "retrieval_property_expansion"),
    ]

    assert _tables(candidates, max_entities=2) == ["crate", "dock"]


def test_an_admitted_table_fills_a_spare_slot_most_confident_first() -> None:
    candidates = [
        _entity("crate", 0.8),
        _entity("gate", 0.75, "retrieval_property_expansion"),
        _entity("yard", 0.95, "retrieval_term_admission"),
    ]

    assert _tables(candidates, max_entities=2) == ["crate", "yard"]


def test_among_entity_hits_the_more_confident_table_is_kept() -> None:
    candidates = [_entity("crate", 0.8), _entity("dock", 0.9),
                  _entity("pier", 0.85, "retrieval_alias_expansion")]

    assert _tables(candidates, max_entities=2) == ["dock", "pier"]


def test_with_no_admission_the_cap_keeps_the_tables_it_keeps_today() -> None:
    candidates = [_entity("crate", 0.8), _entity("dock", 0.8), _entity("pier", 0.9)]

    assert _tables(candidates, max_entities=2) == ["pier", "crate"]
