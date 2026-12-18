"""Compiled expansion relations: one `under_<n>` per hierarchy anchor whose member list is
whole, stated in one line with no codes, outside the prompt budget, and defined in the
statement after generation. A compiled anchor renders no anchor member line and the value
budget neither charges nor trims it; every other section renders as before."""
from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer
from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.models.context import HierarchyAnchor, SemanticContextObject
from sema.pipeline.value_budget import budget_chars, fit_values
from tests.unit.pipeline.test_definitions import _budget_sco

pytestmark = pytest.mark.unit


def _anchor(**changed: Any) -> HierarchyAnchor:
    return HierarchyAnchor(**{
        "code": "SAIL", "label": "sail rig", "table": "hull_rev", "column": "rig_type",
        "member_count": 3, "member_codes": ["SAIL-A", "SAIL-B", "SAIL-C"], **changed})


def _cut() -> HierarchyAnchor:
    return _anchor(code="STEAM", label="steam rig", member_count=4,
                   member_codes=["ST-A", "ST-B", "ST-C"])


def _sco(*anchors: HierarchyAnchor) -> SemanticContextObject:
    sco = _budget_sco(defined=True)
    sco.hierarchy_anchors = list(anchors)
    return sco


def _section(sco: SemanticContextObject) -> str:
    from sema.consumers.nl2sql.expansion_relations import add_expansion_section
    parts: list[str] = []
    add_expansion_section(parts, sco)
    return "\n".join(parts)


def test_a_whole_anchor_compiles_to_the_codes_under_it() -> None:
    from sema.consumers.nl2sql.expansion_relations import expansion_relations
    relations = expansion_relations(_sco(_anchor()))
    assert [r.name for r in relations] == ["under_1"]
    assert relations[0].query.sql() == (
        "SELECT code FROM (VALUES ('SAIL-A'), ('SAIL-B'), ('SAIL-C')) AS t(code)")


def test_an_inlined_relation_runs_beside_a_current_relation_and_reads_its_codes() -> None:
    import duckdb

    from sema.consumers.nl2sql.current_relations import inline
    from sema.consumers.nl2sql.expansion_relations import expansion_relations
    sql = inline("SELECT code FROM under_1 ORDER BY code", expansion_relations(_sco(_anchor())),
                 "duckdb")
    assert sql.startswith("WITH under_1 AS")
    assert duckdb.sql(sql).fetchall() == [("SAIL-A",), ("SAIL-B",), ("SAIL-C",)]


def test_a_relation_takes_no_name_a_stored_table_takes() -> None:
    from sema.consumers.nl2sql.expansion_relations import expansion_relations
    sco = _sco(_anchor())
    sco.physical_assets[0].table = "under_1"
    assert expansion_relations(sco) == []


@pytest.mark.parametrize("cut", [{"member_codes": ["SAIL-A"]}, {"truncated": True}])
def test_an_anchor_whose_member_list_was_cut_does_not_compile(cut: dict[str, Any]) -> None:
    sco = _sco(_anchor(**cut))
    assert _section(sco) == ""
    prompt = build_sql_prompt(sco, "q", max_chars=10**6)
    assert "under_1" not in prompt and "ANCHOR MEMBERS" in prompt


def test_the_context_states_each_relation_without_codes_and_keeps_the_rest() -> None:
    text = "\n".join(render_sections(_sco(_anchor(), _cut()), "duckdb"))
    assert "under_1: the 3 codes of hull_rev.rig_type under SAIL (sail rig)" in text
    assert "SAIL-A" not in text and "under_2" not in text
    assert "hull_rev.rig_type: STEAM (steam rig), 4 members: ST-A, ST-B, ST-C" in text
    assert "TERM HIERARCHY" in text
    assert text.replace(_section(_sco(_anchor())) + "\n", "", 1) == "\n".join(
        render_sections(_sco(_cut()), "duckdb"))


def test_the_relation_lines_never_cause_a_cut() -> None:
    bare_full = build_sql_prompt(_sco(_cut()), "q", max_chars=10**6)
    for room in (10**6, len(bare_full), len(bare_full) - 1, 900):
        bare = build_sql_prompt(_sco(_cut()), "q", max_chars=room)
        compiled = build_sql_prompt(_sco(_anchor(), _cut()), "q", max_chars=room)
        assert compiled.replace(_section(_sco(_anchor())) + "\n", "", 1) == bare


def test_the_value_budget_neither_charges_nor_trims_a_compiled_anchor() -> None:
    assert budget_chars(_sco(_anchor(), _cut())) == budget_chars(_sco(_cut()))
    for budget in (0, 12, 60, 10**6):
        fit = fit_values(_sco(_cut(), _anchor()), budget)
        bare = fit_values(_sco(_cut()), budget)
        assert fit.governed_values == bare.governed_values
        assert fit.hierarchy_anchors == [*bare.hierarchy_anchors, _anchor()]
    assert fit_values(_sco(_cut(), _anchor()), 12).hierarchy_anchors == [_anchor()]


def test_the_context_fit_measures_the_prompt_without_the_relation_lines() -> None:
    from sema.pipeline.context_fit import _overshoot
    assert _overshoot(_sco(_anchor(), _cut()), "q", 900, "duckdb") == _overshoot(
        _sco(_cut()), "q", 900, "duckdb")


def test_a_statement_reading_a_relation_is_inlined_and_accepted() -> None:
    llm = MagicMock()
    llm.invoke.return_value = (
        "SELECT hull_no FROM hull_rev WHERE rig_type IN (SELECT code FROM under_1)")
    from sema.consumers.nl2sql import join_completeness
    with patch("sema.consumers.nl2sql.consumer.missing_join_predicates",
               wraps=join_completeness.missing_join_predicates) as joins:
        plan = NL2SQLConsumer().plan(ConsumerRequest("q", "plan"), _sco(_anchor()),
                                     ConsumerDeps(llm=llm))
    assert plan.valid and [a.step for a in plan.history] == [None]
    assert plan.sql.startswith("WITH under_1 AS (SELECT code FROM VALUES ('SAIL-A')")
    assert all(r.name != "under_1" for r in joins.call_args.args[2])


def _pinned(sco: Any, budgets: tuple[int, ...] = ()) -> str:
    question = "Which hull carries a sail rig?"
    full = build_sql_prompt(sco(), question, max_chars=10**6)
    texts = ["\n".join(render_sections(sco(), "duckdb"))] + [
        build_sql_prompt(sco(), question, max_chars=m)
        for m in (10**6, len(full) - 1, 900, 1)]
    texts += ["\n".join(render_sections(fit_values(sco(), b), "duckdb")) for b in budgets]
    return hashlib.sha256("\x00".join(texts).encode()).hexdigest()


def test_with_no_hierarchy_anchor_every_context_and_prompt_is_the_pre_change_render() -> None:
    assert _pinned(_sco) == (
        "5a0caeed19ef13c222dec84f0500e607af15815ce77e06a6b0a17ce93f168fd2")


def test_with_only_a_cut_anchor_every_context_prompt_and_fit_is_the_pre_change_render() -> None:
    def cut() -> SemanticContextObject:
        return _sco(_anchor(member_count=4))
    assert _pinned(cut, (0, 12, 10**6)) == (
        "e9d62c1ab6bead2298e3a08eedb4a0f931f9187df71551a90dc11d3a71da88f6")
