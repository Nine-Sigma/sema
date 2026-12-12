from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sema.models.context import (
    AncestryTerm,
    GovernedValue,
    JoinPath,
    PhysicalAsset,
    Provenance,
    ResolvedEntity,
    ResolvedProperty,
    SemanticCandidateSet,
    SemanticContextObject,
)
from sema.pipeline.closure_utils import close_context
from sema.pipeline.context_utils import (
    _apply_visibility_policy,
    _build_ancestry,
    _build_column_matches,
    _build_entities_and_assets,
    _build_governed_values,
    _build_hierarchy_anchors,
    _build_join_paths,
    _build_metrics,
    _candidate_table_count,
    _filter_entity_candidates,
)


def prune_to_sco(
    candidate_set: SemanticCandidateSet,
    consumer: str = "nl2sql",
    max_entities: int = 10,
    max_joins: int = 20,
    fits: Callable[[SemanticContextObject], bool] | None = None,
) -> SemanticContextObject:
    """Prune candidate set into a task-ready SCO. With `fits`, the most candidate tables, in
    the cap's order, whose SCO fits the caller's budget, and never fewer than `max_entities`."""
    visible_candidates = _apply_visibility_policy(
        candidate_set.candidates, consumer
    )
    visible_set = SemanticCandidateSet(
        query=candidate_set.query, candidates=visible_candidates
    )
    if fits is not None:
        for cap in range(_candidate_table_count(visible_set), max_entities, -1):
            sco = _sco_at(visible_set, consumer, cap, max_joins)
            if fits(sco):
                return sco
    return _sco_at(visible_set, consumer, max_entities, max_joins)


def _sco_at(
    visible_set: SemanticCandidateSet, consumer: str, max_entities: int, max_joins: int,
) -> SemanticContextObject:
    entity_candidates, closed_set = close_context(
        visible_set, _filter_entity_candidates(visible_set, max_entities),
    )
    entities, physical_assets = _build_entities_and_assets(entity_candidates)
    join_paths = _build_join_paths(closed_set, max_joins)
    governed_values = _build_governed_values(closed_set)
    ancestry = _build_ancestry(closed_set)
    hierarchy_anchors = _build_hierarchy_anchors(closed_set)
    metrics = _build_metrics(closed_set)

    return SemanticContextObject(
        entities=entities,
        metrics=metrics,
        physical_assets=physical_assets,
        column_matches=_build_column_matches(closed_set, physical_assets),
        join_paths=join_paths,
        governed_values=governed_values,
        ancestry=ancestry,
        hierarchy_anchors=hierarchy_anchors,
        consumer=consumer,
    )
