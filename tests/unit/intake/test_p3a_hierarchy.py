"""Unit P3a, node B1: the hierarchy and path statements run without a recursive UNION.

Results equal the statements at ab64e21 on every hierarchy within the depth bound
(``p3a_frozen_env``). ``bound_reached`` is true when the ancestry closure is still incomplete at
the bound: some ancestor's shortest path is longer than the bound. A long cycle or a deep chain
fails closed; a short cycle, a chain at the bound, or a deep chain with shortcuts does not.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import sqlglot
from sqlglot import exp

from sema.binding.spec_sections import RelationRef
from sema.ingest.duckdb_staging import Staging
from sema.intake.land.profile import EvidencePolicy, ProfileTools
from sema.intake.land.relations import RelationProvider
from sema.intake.structure.shapes import edge_list_hierarchy
from tests.unit.intake.p3a_env import (
    HIERARCHIES,
    PATH_CODES,
    STAGING_REF,
    Recorder,
    chain,
    cycle,
    diamond,
    edge_table,
    recursive_distinct_unions,
    spy_on,
    staging_mock,
    statements,
)
from tests.unit.intake.p3a_frozen_env import HIERARCHY_CHECKS, PATH_CHECK

pytestmark = pytest.mark.unit

EDGES = RelationRef(provider="staging", name="land.h")
CODES = RelationRef(provider="staging", name="land.p")


@pytest.fixture
def staging(tmp_path: Path) -> Iterator[Staging]:
    landed = Staging(str(tmp_path / "staging.duckdb"), schemas=())
    yield landed
    landed.close()


def _tools(staging: Staging) -> ProfileTools:
    provider = RelationProvider(warehouse=None, staging=staging)
    return ProfileTools(provider, EvidencePolicy(), MagicMock(), stage="structure")


def _tools_over(provider: RelationProvider) -> ProfileTools:
    return ProfileTools(provider, EvidencePolicy(), MagicMock(), stage="structure")


def _check(staging: Staging, rows: list[tuple[str | None, str | None]]) -> Any:
    edge_table(staging, "h", rows)
    return _tools(staging).check_hierarchy(EDGES, "child", "parent")


def _bound() -> int:
    return int(ProfileTools._hierarchy_depth_bound())  # type: ignore[attr-defined]


def _closure_size(rows: list[tuple[str | None, str | None]]) -> int:
    parents: dict[str, set[str]] = {}
    for child, parent in rows:
        if child is not None and parent is not None:
            parents.setdefault(child, set()).add(parent)
    closure: dict[str, set[str]] = {}

    def ancestors(node: str) -> set[str]:
        if node not in closure:
            closure[node] = set()
            found = set(parents.get(node, ()))
            for parent in parents.get(node, ()):
                found |= ancestors(parent)
            closure[node] = found
        return closure[node]

    return sum(len(ancestors(node)) for node in parents)


def _squaring_join_ceiling(rows: list[tuple[str | None, str | None]], bound: int) -> int:
    """Sum over middle nodes b of |ancestors*(b)| x |descendants*(b)|, reflexive, within bound.

    One squaring step joins a level to itself on the middle node, so no step can hold more.
    """
    up: dict[str, set[str]] = {}
    down: dict[str, set[str]] = {}
    for child, parent in rows:
        for node in (child, parent):
            if node is not None:
                up.setdefault(node, set())
                down.setdefault(node, set())
        if child is not None and parent is not None:
            up[child].add(parent)
            down[parent].add(child)

    def reach(start: str, step: dict[str, set[str]]) -> int:
        seen, frontier = {start}, {start}
        for _ in range(bound):
            frontier = {n for f in frontier for n in step[f]} - seen
            seen |= frontier
        return len(seen)

    return sum(reach(b, up) * reach(b, down) for b in up)


def _inlined_reads(sql: str, schema: str, table: str) -> int:
    """References to the base table once every CTE reference is expanded in place."""
    tree = sqlglot.parse_one(sql, read="duckdb")
    names = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    refs: dict[str | None, list[str]] = {}
    for found in tree.find_all(exp.Table):
        owner = found.find_ancestor(exp.CTE)
        key = owner.alias_or_name if owner is not None else None
        if found.name in names and not found.db:
            refs.setdefault(key, []).append(found.name)
        elif (found.db, found.name) == (schema, table):
            refs.setdefault(key, []).append("")
    memo: dict[str | None, int] = {}

    def count(key: str | None) -> int:
        if key not in memo:
            memo[key] = sum(1 if ref == "" else count(ref) for ref in refs.get(key, []))
        return memo[key]

    return count(None)


def _max_operator_rows(staging: Staging, sql: str, profile: Path) -> int:
    staging.execute("PRAGMA enable_profiling='json'")
    staging.execute(f"PRAGMA profiling_output='{profile}'")
    staging.execute(sql).fetchall()
    staging.execute("PRAGMA disable_profiling")

    def walk(node: dict[str, Any]) -> Iterator[int]:
        yield int(node.get("operator_cardinality", 0))
        for child in node.get("children", []):
            yield from walk(child)

    return max(walk(json.loads(profile.read_text())))


# results equal today's


@pytest.mark.parametrize("name", sorted(HIERARCHY_CHECKS))
def test_hierarchy_results_equal_the_base_statement(staging: Staging, name: str) -> None:
    checked = _check(staging, HIERARCHIES[name])

    assert (checked.cycle_count, checked.root_count, checked.max_depth) == HIERARCHY_CHECKS[name]


@pytest.mark.parametrize("name", sorted(HIERARCHY_CHECKS))
def test_a_hierarchy_within_the_bound_does_not_reach_it(staging: Staging, name: str) -> None:
    """Short cycles (a self-loop, three nodes off a root, three alone) close and stop gaining."""
    checked = _check(staging, HIERARCHIES[name])

    assert checked.bound_reached is False


# the depth bound


def test_the_depth_bound_is_a_private_static_value_on_profile_tools() -> None:
    assert _bound() == 32


def test_a_chain_below_the_bound_keeps_its_depth(staging: Staging) -> None:
    checked = _check(staging, chain(_bound() - 1))

    assert (checked.cycle_count, checked.root_count, checked.max_depth) == (0, 1, _bound() - 1)
    assert checked.bound_reached is False


def test_a_chain_exactly_at_the_bound_does_not_reach_it(staging: Staging) -> None:
    checked = _check(staging, chain(_bound()))

    assert (checked.cycle_count, checked.root_count, checked.max_depth) == (0, 1, _bound())
    assert checked.bound_reached is False


def test_a_chain_past_the_bound_with_a_shortcut_to_the_root_still_reaches_it(
    staging: Staging,
) -> None:
    checked = _check(staging, [*chain(_bound() + 1), (f"c{_bound() + 1}", "c0")])

    assert checked.bound_reached is True


def test_a_chain_past_the_bound_with_two_step_shortcuts_closes_within_it(
    staging: Staging,
) -> None:
    """Every node is at most about half the chain away by its shortest path, so nothing is cut."""
    rows = [*chain(_bound() + 1), *((f"c{i}", f"c{i - 2}") for i in range(2, _bound() + 2))]
    edge_table(staging, "h", rows)
    tools = _tools(staging)

    checked = tools.check_hierarchy(EDGES, "child", "parent")
    failures, _ = edge_list_hierarchy._acyclic(EDGES, "child", "parent", tools)

    assert checked.bound_reached is False
    assert failures == []


def test_a_node_below_a_cycle_is_left_out_of_the_depth(staging: Staging) -> None:
    """Accepted: such a graph fails no_cycles first; only the report reads max_depth there."""
    rows: list[tuple[str | None, str | None]] = [
        ("r", None), ("a", "r"), ("x", "a"), ("y", "x"), ("x", "y"),
        ("n", "y"), ("n", "a"), ("m", "n"),
    ]
    checked = _check(staging, rows)

    assert (checked.cycle_count, checked.root_count, checked.max_depth) == (2, 1, 1)
    assert checked.bound_reached is False


def test_a_chain_deeper_than_the_bound_reaches_it(staging: Staging) -> None:
    checked = _check(staging, chain(_bound() + 1))

    assert checked.bound_reached is True


@pytest.mark.parametrize("rooted", [True, False], ids=["root_reaches_it", "no_root"])
def test_a_cycle_longer_than_the_bound_fails_closed(staging: Staging, rooted: bool) -> None:
    edge_table(staging, "h", cycle(2 * _bound(), rooted=rooted))
    tools = _tools(staging)

    checked = tools.check_hierarchy(EDGES, "child", "parent")
    failures, _ = edge_list_hierarchy._acyclic(EDGES, "child", "parent", tools)

    assert checked.cycle_count == 0
    assert checked.bound_reached is True
    assert failures, "a hierarchy the bound cannot close must not pass as acyclic"


def test_a_short_cycle_still_fails_on_cycles(staging: Staging) -> None:
    edge_table(staging, "h", HIERARCHIES["cycle_off_root"])

    failures, _ = edge_list_hierarchy._acyclic(EDGES, "child", "parent", _tools(staging))

    assert [f.check for f in failures] == ["no_cycles"]
    assert failures[0].evidence == {"cycle_count": 3}


# rows stay bounded on a multi-parent edge list


def test_a_twenty_layer_diamond_keeps_rows_near_its_closure(
    staging: Staging, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Peak rows stay under one squaring step's join ceiling (10,680 here; closure 760).

    The squaring statement peaks at 10,568. A path-counting walk (UNION ALL with a depth cap)
    holds about four million rows here.
    """
    rows = diamond(20)
    edge_table(staging, "h", rows)
    with monkeypatch.context() as patched:
        recorder = spy_on(staging, patched)
        _tools(staging).check_hierarchy(EDGES, "child", "parent")

    closure = _closure_size(rows)
    peak = _max_operator_rows(staging, recorder[-1], tmp_path / "profile.json")
    assert closure == 760
    assert closure <= peak <= _squaring_join_ceiling(rows, _bound())


def test_the_inlined_statement_reads_its_edge_relation_at_most_128_times() -> None:
    """Spark inlines deterministic CTEs; the level-by-level walk read the relation 3,389 times."""
    recorder = Recorder(respond=lambda sql: [(0, 1, 1, False)])
    provider = RelationProvider(warehouse=None, staging=staging_mock(recorder))
    _tools_over(provider).check_hierarchy(EDGES, "child", "parent")

    assert _inlined_reads(recorder.issued[-1], "land", "h") <= 128


# prefix paths


def test_path_checks_equal_the_base_statement(staging: Staging) -> None:
    staging.execute('CREATE SCHEMA IF NOT EXISTS "land"')
    staging.execute('CREATE TABLE "land"."p" (code VARCHAR)')
    for code in PATH_CODES:
        staging.execute('INSERT INTO "land"."p" VALUES (?)', [code])

    checked = _tools(staging).check_paths(CODES, "code", ".")

    assert (
        checked.code_count, checked.separated, checked.malformed,
        checked.implicit_count, checked.spaced,
    ) == PATH_CHECK


# no recursive UNION


def test_no_statement_holds_a_distinct_union_inside_a_recursive_cte() -> None:
    recorder = Recorder()
    provider = RelationProvider(warehouse=None, staging=staging_mock(recorder))

    found = {
        name: unions
        for name, issued in statements(provider, STAGING_REF, recorder).items()
        if (unions := [u for sql in issued for u in recursive_distinct_unions(sql, "duckdb")])
    }

    assert found == {}
