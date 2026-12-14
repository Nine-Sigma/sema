"""Unit P3a, node B2: fewer statements, by a memo across stages and two prune rules.

The memo lives in ``ProfileTools._run``, keyed on ``(ref.provider, statement)``, in one dict
that ``Stages`` passes to each ``ProfileTools`` as ``memo=``. A hit runs no statement and writes
no ledger row, because the no-regression gate counts ``sql.jsonl`` lines. ``tools(LAND)`` and
``tools(DRY_RUN)`` get no memo, so their statements always run and are always recorded.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.binding.spec_sections import RelationRef
from sema.ingest.duckdb_staging import Staging
from sema.intake.land.profile import EvidencePolicy, ProfileTools
from sema.intake.land.profile_utils import ColumnProfile
from sema.intake.land.relations import RelationProvider
from sema.intake.structure.shapes import concept_with_values_denormalized as denormalized
from sema.intake.structure.shapes.base import RelationProfile
from tests.unit.intake.p3a_env import (
    WAREHOUSE_REF,
    Recorder,
    land_of,
    ledger_statements,
    make_ledger,
    make_stages,
    spy_on,
)

pytestmark = pytest.mark.unit

GROUPED = RelationRef(provider="staging", name="land.g")


def _column(name: str, distinct: int, null_rate: float = 0.0, unique: bool = False) -> Any:
    return ColumnProfile(name, "VARCHAR", None, null_rate, distinct, 1.0, None, unique, False)


def _profile(rows: int, *columns: ColumnProfile) -> RelationProfile:
    landed = land_of(GROUPED).relations[0]
    return RelationProfile(GROUPED, landed, rows, tuple(columns), headerless=False)


def _counting_tools(*counts: int) -> MagicMock:
    tools = MagicMock()
    pruned = AssertionError("the prune rule should have answered with no query")
    tools.count_distinct.side_effect = list(counts) if counts else pruned
    return tools


# _unique_per_group: false when groups * codes < rows, with no query


def test_unique_per_group_prunes_when_the_pairs_cannot_cover_the_rows() -> None:
    group_by, code = _column("g", 3), _column("c", 3)
    tools, profile = _counting_tools(), _profile(10, group_by, code)

    assert denormalized._unique_per_group(profile, group_by, code, tools) is False
    tools.count_distinct.assert_not_called()


def test_unique_per_group_queries_when_the_pairs_can_just_cover_the_rows() -> None:
    group_by, code = _column("g", 2), _column("c", 5)
    tools = _counting_tools(10)

    assert denormalized._unique_per_group(_profile(10, group_by, code), group_by, code, tools)
    tools.count_distinct.assert_called_once()


def test_unique_per_group_with_a_null_code_is_false_with_no_query() -> None:
    group_by, code = _column("g", 5), _column("c", 5, null_rate=0.2)
    tools, profile = _counting_tools(), _profile(10, group_by, code)

    assert denormalized._unique_per_group(profile, group_by, code, tools) is False
    tools.count_distinct.assert_not_called()


# determines: false when the column has more values than a null-free group_by


def test_determines_prunes_a_column_with_more_values_than_a_null_free_group_by() -> None:
    tools = _counting_tools()
    profile = _profile(10, _column("g", 3), _column("c", 4))

    assert denormalized.determines(profile, "g", "c", tools) is False
    tools.count_distinct.assert_not_called()


def test_determines_queries_when_the_column_has_as_many_values_as_group_by() -> None:
    tools = _counting_tools(3, 3)
    profile = _profile(10, _column("g", 3), _column("c", 3))

    assert denormalized.determines(profile, "g", "c", tools) is True
    assert tools.count_distinct.call_count == 2


def test_determines_queries_when_group_by_holds_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Values beside a null group_by are outside both counts, so a key may still determine."""
    staging = Staging(str(tmp_path / "staging.duckdb"), schemas=())
    staging.execute('CREATE SCHEMA "land"')
    staging.execute('CREATE TABLE "land"."g" AS SELECT * FROM (VALUES'
                    " (NULL, 1), (NULL, 2), ('A', 3)) t(g, c)")
    issued = spy_on(staging, monkeypatch)
    tools = ProfileTools(RelationProvider(warehouse=None, staging=staging), EvidencePolicy(),
                         MagicMock(), stage="structure")
    described = tools.describe_relation(GROUPED)
    profile = _profile(described.row_count, *described.columns)
    issued.clear()

    determined = denormalized.determines(profile, "g", "c", tools)

    staging.close()
    assert (profile.column("g").distinct_count, profile.column("c").distinct_count) == (1, 3)
    assert determined is True
    assert len(issued) == 2


# the memo on ProfileTools


def _tools(provider: RelationProvider, ledger: Any, stage: str, **kwargs: Any) -> ProfileTools:
    return ProfileTools(provider, EvidencePolicy(), ledger, stage=stage,
                        land=land_of(WAREHOUSE_REF), **kwargs)


def test_a_statement_repeated_in_two_stages_sharing_a_memo_runs_once(tmp_path: Path) -> None:
    recorder = Recorder(respond=lambda sql: [(5,)])
    provider, ledger = RelationProvider(warehouse=recorder, staging=None), make_ledger(tmp_path)
    memo: dict[Any, Any] = {}

    first = _tools(provider, ledger, "structure", memo=memo).count_rows(WAREHOUSE_REF)
    second = _tools(provider, ledger, "roles", memo=memo).count_rows(WAREHOUSE_REF)

    assert first == second == 5
    assert len(recorder.issued) == 1
    assert ledger_statements(ledger) == recorder.issued


def test_the_memo_keys_on_the_provider_and_the_statement(tmp_path: Path) -> None:
    recorder = Recorder(respond=lambda sql: [(5,)])
    memo: dict[Any, Any] = {}
    provider = RelationProvider(warehouse=recorder, staging=None)

    _tools(provider, make_ledger(tmp_path), "structure", memo=memo).count_rows(WAREHOUSE_REF)

    assert list(memo) == [("warehouse", recorder.issued[0])]


def test_a_swapped_column_pair_hits_the_memo(tmp_path: Path) -> None:
    recorder = Recorder(respond=lambda sql: [(4,)])
    provider, ledger = RelationProvider(warehouse=recorder, staging=None), make_ledger(tmp_path)
    memo: dict[Any, Any] = {}
    tools = _tools(provider, ledger, "structure", memo=memo)

    assert tools.count_distinct(WAREHOUSE_REF, ["b", "a"]) == 4
    assert tools.count_distinct(WAREHOUSE_REF, ["a", "b"]) == 4

    assert len(recorder.issued) == 1
    assert len(ledger_statements(ledger)) == 1


def test_tools_without_a_memo_run_and_record_every_repeat(tmp_path: Path) -> None:
    recorder = Recorder(respond=lambda sql: [(5,)])
    provider, ledger = RelationProvider(warehouse=recorder, staging=None), make_ledger(tmp_path)
    tools = _tools(provider, ledger, "dry_run")

    tools.count_rows(WAREHOUSE_REF)
    tools.count_rows(WAREHOUSE_REF)

    assert len(recorder.issued) == 2
    assert len(ledger_statements(ledger)) == 2


# the memo on Stages


@pytest.fixture
def stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    built = make_stages(tmp_path)
    monkeypatch.setattr(built, "land", lambda: land_of(GROUPED))
    built.staging.execute('CREATE SCHEMA "land"')
    built.staging.execute('CREATE TABLE "land"."g" AS SELECT 1 AS g')
    yield built
    built.close()


def test_stages_share_one_memo_across_cached_stages(
    stages: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sema.intake.run.graph_stages import ROLES, STRUCTURE

    issued = spy_on(stages.staging, monkeypatch)

    stages.tools(STRUCTURE).count_rows(GROUPED)
    stages.tools(ROLES).count_rows(GROUPED)

    assert len(issued) == 1
    assert len(ledger_statements(stages.ledger)) == 1


@pytest.mark.parametrize("stage", ["land", "dry_run"])
def test_land_and_dry_run_statements_always_run(
    stages: Any, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from sema.intake.run.graph_stages import STRUCTURE

    issued = spy_on(stages.staging, monkeypatch)

    stages.tools(STRUCTURE).count_rows(GROUPED)
    stages.tools(stage).count_rows(GROUPED)
    stages.tools(stage).count_rows(GROUPED)

    assert len(issued) == 3
    assert len(ledger_statements(stages.ledger)) == 3
