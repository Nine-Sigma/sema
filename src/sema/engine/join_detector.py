"""Domain-agnostic FK / join detector.

Enumerates intra-schema FK candidates from column metadata, verifies each on the data, and emits
`FK_TO` assertions tagged with `source_schema`.

A key-suffixed candidate checks a bounded distinct sample of the referencing column against the
whole referenced column; without that answer it falls back to Tier 2 on cardinality, else Tier 3.
An equal-name candidate stands on full containment of all distinct values and null-aware
uniqueness, or yields nothing: a unique side referenced is Tier 1, one to many; two repeating
sides are Tier 2, many to many, admitted only on the Join Judge's `join`. A table pair whose only
survivor is Tier 1, beside no other materialized join, needs no Judge; every other pair with a
survivor goes to the Judge, and with no verdict keeps its Tier 1 survivors only.
"""
from __future__ import annotations

import functools
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from sema.engine.join_detector_utils import (
    COVERAGE_THRESHOLD as COVERAGE_THRESHOLD,
    LOW_CARDINALITY_BOUND,
    FKCandidate,
    enumerate_candidates_from_metadata,
    verify_cardinality,
)
from sema.engine.join_judge import JoinJudge, SharedColumn, TablePair
from sema.models.assertions import (
    Assertion,
    AssertionPredicate,
    AssertionStatus,
)
from sema.models.extraction import ExtractedColumn

ColumnKey = tuple[str, str, str]
TableKey = tuple[str, str]
Profiles = dict[ColumnKey, tuple[int, int]]
SamplerFn = Callable[[ColumnKey], set[str] | None]
ContainmentFn = Callable[[ColumnKey, frozenset[str]], int | None]
# `RelationEvidence.contained` and `.null_rows`
ContainedFn = Callable[[TableKey, Sequence[str], TableKey, Sequence[str]], tuple[int, int] | None]
NullRowsFn = Callable[[TableKey, Sequence[str]], int | None]
DEFAULT_SAMPLE_CAP = 500
DEFAULT_MATERIALIZE_THRESHOLD = 0.80
TIER_1 = 0.95
TIER_2 = 0.80
TIER_3 = 0.70


@dataclass(frozen=True)
class FKAssertion:
    """Detector output: candidate + tier + confidence + provenance."""
    candidate: FKCandidate
    confidence: float
    tier: int
    source_schema: str
    cardinality: str | None = None


@dataclass(frozen=True)
class _Side:
    """One column of an equal-name pair: its profile and its rows with a NULL."""
    key: ColumnKey
    distinct: int
    rows: int
    non_null: int

    @property
    def unique(self) -> bool:
        return self.distinct == self.non_null


@dataclass(frozen=True)
class _Survivor:
    fk: FKAssertion
    referenced: _Side
    referencing: _Side


def _share(counts: tuple[int, int] | None) -> float | None:
    return None if not counts or counts[0] == 0 else counts[1] / counts[0]


def _pair_of(candidate: FKCandidate) -> tuple[str, str, str]:
    left, right = sorted((candidate.pk_table, candidate.fk_table))
    return (candidate.schema_name, left, right)


def _column_key(table: str, column: str, schema: str) -> ColumnKey:
    return (schema, table, column)


def _referenced_not_unique(
    candidate: FKCandidate, profiles: Profiles | None,
) -> bool:
    stats = (profiles or {}).get(
        _column_key(candidate.pk_table, candidate.pk_column, candidate.schema_name),
    )
    return stats is not None and stats[0] != stats[1]


@dataclass
class JoinDetector:
    """FK / join candidate detector.

    `sample_cap` bounds the referencing values sent in one containment statement of a
    key-suffixed candidate. Equal-name candidates need `contained` and `null_rows`; without
    them they yield nothing.
    """
    sample_cap: int = DEFAULT_SAMPLE_CAP
    materialization_threshold: float = DEFAULT_MATERIALIZE_THRESHOLD

    def detect(
        self,
        *,
        columns: list[ExtractedColumn],
        source_schema: str,
        profiles: Profiles | None = None,
        sampler: SamplerFn | None = None,
        containment: ContainmentFn | None = None,
        contained: ContainedFn | None = None,
        null_rows: NullRowsFn | None = None,
        judge: JoinJudge | None = None,
    ) -> list[FKAssertion]:
        out: list[FKAssertion] = []
        equal_named: list[FKCandidate] = []
        for candidate in enumerate_candidates_from_metadata(columns):
            if candidate.by_equal_name:
                equal_named.append(candidate)
                continue
            if _referenced_not_unique(candidate, profiles):
                continue
            fk = self._classify(
                candidate, source_schema, profiles, sampler, containment,
            )
            if fk is not None:
                out.append(fk)
        if equal_named and contained is not None and null_rows is not None:
            read, nulls = functools.cache(contained), functools.cache(null_rows)
            survivors = [
                s for s in (
                    _equal_name_survivor(pair, source_schema, profiles or {}, read, nulls)
                    for pair in _column_pairs(equal_named)
                ) if s is not None
            ]
            out += self._route(survivors, out, read, judge or JoinJudge(None))
        return out

    def should_materialize(self, fk: FKAssertion) -> bool:
        return fk.confidence >= self.materialization_threshold

    def _classify(
        self,
        candidate: FKCandidate,
        source_schema: str,
        profiles: Profiles | None,
        sampler: SamplerFn | None,
        containment: ContainmentFn | None,
    ) -> FKAssertion | None:
        pk_key = _column_key(
            candidate.pk_table, candidate.pk_column, candidate.schema_name,
        )
        fk_key = _column_key(
            candidate.fk_table, candidate.fk_column, candidate.schema_name,
        )
        if pk_key not in (profiles or {}):
            return FKAssertion(candidate, TIER_3, 3, source_schema)
        coverage = self._coverage(pk_key, fk_key, sampler, containment)
        if coverage is not None:
            if coverage < COVERAGE_THRESHOLD:
                return None
            return FKAssertion(candidate, TIER_1, 1, source_schema)

        tier2 = self._try_tier_2(pk_key, fk_key, profiles)
        if tier2 is not None:
            return FKAssertion(candidate, tier2, 2, source_schema)

        return FKAssertion(candidate, TIER_3, 3, source_schema)

    def _route(
        self, survivors: list[_Survivor], found: list[FKAssertion], read: ContainedFn,
        judge: JoinJudge,
    ) -> list[FKAssertion]:
        """Per table pair: a lone Tier 1 survivor beside no other materialized join is admitted;
        any other pair asks the Judge once, and with no verdict keeps its Tier 1 survivors."""
        by_pair: dict[tuple[str, str, str], list[_Survivor]] = {}
        for survivor in survivors:
            by_pair.setdefault(_pair_of(survivor.fk.candidate), []).append(survivor)
        out: list[FKAssertion] = []
        for pair, group in by_pair.items():
            others = [f for f in found
                      if _pair_of(f.candidate) == pair and self.should_materialize(f)]
            if not others and len(group) == 1 and group[0].fk.tier == 1:
                out.append(group[0].fk)
                continue
            asked = judge.client is not None
            verdicts = judge.decide(_table_pair(pair, group, others, read)) if asked else None
            if verdicts is None:
                out += [s.fk for s in group if s.fk.tier == 1]
            else:
                out += [s.fk for s in group if verdicts[s.fk.candidate.pk_column]]
        return out

    def _coverage(
        self,
        pk_key: ColumnKey,
        fk_key: ColumnKey,
        sampler: SamplerFn | None,
        containment: ContainmentFn | None,
    ) -> float | None:
        """Share of the referencing sample found in the whole referenced column."""
        if sampler is None or containment is None:
            return None
        try:
            fk_sample = sampler(fk_key)
        except Exception:
            return None
        if not fk_sample:
            return None
        values = frozenset(sorted(fk_sample)[: self.sample_cap])
        matched = containment(pk_key, values)
        if matched is None:
            return None
        return matched / len(values)

    def _try_tier_2(
        self,
        pk_key: ColumnKey,
        fk_key: ColumnKey,
        profiles: Profiles | None,
    ) -> float | None:
        if not profiles:
            return None
        pk_stats = profiles.get(pk_key)
        fk_stats = profiles.get(fk_key)
        if pk_stats is None or fk_stats is None:
            return None
        pk_distinct, pk_rows = pk_stats
        fk_distinct, _ = fk_stats
        if not verify_cardinality(pk_distinct, pk_rows, fk_distinct):
            return None
        return TIER_2


def to_fk_assertion(
    fk: FKAssertion, run_id: str,
) -> Assertion:
    return Assertion(
        id=str(uuid.uuid4()),
        subject_ref=fk.candidate.fk_ref,
        predicate=AssertionPredicate.FK_TO,
        payload={
            "pk_table": fk.candidate.pk_table,
            "pk_column": fk.candidate.pk_column,
            "fk_table": fk.candidate.fk_table,
            "fk_column": fk.candidate.fk_column,
            "tier": fk.tier,
            **({"cardinality": fk.cardinality} if fk.cardinality else {}),
        },
        object_ref=fk.candidate.pk_ref,
        source="fk_detector",
        confidence=fk.confidence,
        status=AssertionStatus.AUTO,
        run_id=run_id,
        observed_at=datetime.now(timezone.utc),
        source_schema=fk.source_schema,
    )


def _column_pairs(candidates: list[FKCandidate]) -> list[dict[str, FKCandidate]]:
    """Each unordered equal-name column pair once: its candidates keyed by referenced table."""
    pairs: dict[tuple[str, str, str, str, str], dict[str, FKCandidate]] = {}
    for c in candidates:
        ends = sorted(((c.pk_table, c.pk_column), (c.fk_table, c.fk_column)))
        pairs.setdefault((c.schema_name, *ends[0], *ends[1]), {})[c.pk_table] = c
    return list(pairs.values())


def _side(key: ColumnKey, profiles: Profiles, null_rows: NullRowsFn) -> _Side | None:
    nulls = null_rows(key[:2], key[2:])
    if nulls is None:
        return None
    distinct, rows = profiles[key]
    return _Side(key, distinct, rows, rows - nulls)


def _held(read: ContainedFn, referencing: _Side, referenced: _Side) -> float | None:
    """Share of the referencing side's distinct non-NULL values the referenced side holds."""
    return _share(read(referencing.key[:2], referencing.key[2:],
                       referenced.key[:2], referenced.key[2:]))


def _equal_name_survivor(
    pair: dict[str, FKCandidate], source_schema: str, profiles: Profiles,
    read: ContainedFn, null_rows: NullRowsFn,
) -> _Survivor | None:
    """The one direction an equal-name column pair joins in, or None. Two unique sides are two
    surrogate keys, not a reference; low-distinct sides are coded columns' to bind."""
    candidate = next(iter(pair.values()))
    keys = [(candidate.schema_name, candidate.pk_table, candidate.pk_column),
            (candidate.schema_name, candidate.fk_table, candidate.fk_column)]
    if any(k not in profiles for k in keys):
        return None
    if all(profiles[k][0] <= LOW_CARDINALITY_BOUND for k in keys):
        return None
    sides = [_side(k, profiles, null_rows) for k in keys]
    a, b = sides
    if a is None or b is None or a.non_null <= 0 or b.non_null <= 0 or (a.unique and b.unique):
        return None
    if a.unique or b.unique:
        referenced, referencing = (a, b) if a.unique else (b, a)
        if referenced.distinct <= LOW_CARDINALITY_BOUND:
            return None
        held = _held(read, referencing, referenced)
        if held is None or held < COVERAGE_THRESHOLD:
            return None
        return _survivor(pair, referenced, referencing, source_schema, 1)
    if min(a.distinct, b.distinct) <= LOW_CARDINALITY_BOUND:
        return None
    a_in_b, b_in_a = _held(read, a, b), _held(read, b, a)
    if a_in_b is None or b_in_a is None or max(a_in_b, b_in_a) < COVERAGE_THRESHOLD:
        return None
    if a_in_b == b_in_a:
        referenced, referencing = sorted((a, b), key=lambda side: side.key[1])
    else:
        referenced, referencing = (b, a) if a_in_b > b_in_a else (a, b)
    return _survivor(pair, referenced, referencing, source_schema, 2)


def _survivor(
    pair: dict[str, FKCandidate], referenced: _Side, referencing: _Side, source_schema: str,
    tier: int,
) -> _Survivor | None:
    """None when the direction the data picks was never nominated (one name has a key suffix)."""
    candidate = pair.get(referenced.key[1])
    if candidate is None:
        return None
    confidence, cardinality = (TIER_1, "one_to_many") if tier == 1 else (TIER_2, "many_to_many")
    fk = FKAssertion(candidate, confidence, tier, source_schema, cardinality)
    return _Survivor(fk, referenced, referencing)


def _table_pair(
    pair: tuple[str, str, str], group: list[_Survivor], others: list[FKAssertion],
    read: ContainedFn,
) -> TablePair:
    """What the Judge reads of one table pair, its left table first by name."""
    _, left, right = pair
    rows: dict[str, int] = {}
    columns = []
    for s in group:
        ends = {s.referenced.key[1]: s.referenced, s.referencing.key[1]: s.referencing}
        lhs, rhs = ends[left], ends[right]
        rows.update({left: lhs.rows, right: rhs.rows})
        columns.append(SharedColumn(
            s.fk.candidate.pk_column, s.fk.candidate.pk_type, lhs.non_null, lhs.distinct,
            rhs.non_null, rhs.distinct, _held(read, lhs, rhs), _held(read, rhs, lhs),
        ))
    joins = [f"{f.candidate.fk_table}.{f.candidate.fk_column} -> "
             f"{f.candidate.pk_table}.{f.candidate.pk_column}" for f in others]
    return TablePair(left, rows[left], right, rows[right], columns, joins)
