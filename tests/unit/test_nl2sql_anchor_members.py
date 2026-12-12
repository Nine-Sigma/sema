"""The core prompt names each hierarchy anchor: its column, code, label, member count and
member codes. The section drops at the prompt's first cut, with the definitions."""
from __future__ import annotations

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.models.context import HierarchyAnchor, SemanticContextObject
from tests.unit.pipeline.test_definitions import _budget_sco

pytestmark = pytest.mark.unit


def _anchor_line() -> str:
    return "hull_rev.rig_type: SAIL (sail rig), 7 members: SAIL-A, SAIL-B, SAIL-C"


def _sco(defined: bool, anchored: bool) -> SemanticContextObject:
    sco = _budget_sco(defined)
    rig_type = sco.entities[0].properties[0]
    rig_type.null_share, rig_type.zero_share = 0.25, 0.5
    if anchored:
        sco.hierarchy_anchors = [HierarchyAnchor(
            code="SAIL", label="sail rig", vocabulary="rig kinds", table="hull_rev",
            column="rig_type", member_count=7, member_codes=["SAIL-A", "SAIL-B", "SAIL-C"],
        )]
    return sco


def _prompt(defined: bool, anchored: bool, max_chars: int = 10**6) -> str:
    question = "Which hull carries a sail rig?"
    return build_sql_prompt(_sco(defined, anchored), question, max_chars=max_chars)


def test_render_sections_names_each_anchors_column_code_label_count_and_members() -> None:
    parts = render_sections(_sco(defined=True, anchored=True), "duckdb")

    assert any("ANCHOR MEMBERS" in part for part in parts)
    assert _anchor_line() in "\n".join(parts)


def test_build_sql_prompt_names_each_anchor() -> None:
    assert _anchor_line() in _prompt(defined=True, anchored=True)


def test_an_over_budget_prompt_drops_the_anchors_with_the_definitions_first() -> None:
    full = _prompt(defined=True, anchored=True)
    assert _anchor_line() in full and "TABLE DEFINITIONS:" in full

    cut = _prompt(defined=True, anchored=True, max_chars=len(full) - 1)

    assert cut == _prompt(defined=False, anchored=False)
    assert _anchor_line() not in cut and "TABLE DEFINITIONS:" not in cut
    for kept in ("NULL in 25% of rows; 0 in 50% of rows", "'R6' (rig 6)", "TERM HIERARCHY:",
                 "METRIC DEFINITIONS:", "ENTITY CONTEXT:", "KEYS AND ENTITIES:",
                 "DIALECT NOTES"):
        assert kept in cut, kept
    assert "[truncated]" not in cut


def test_a_trimmed_anchor_says_how_many_of_its_members_it_shows() -> None:
    sco = _sco(defined=True, anchored=True)
    sco.hierarchy_anchors = [sco.hierarchy_anchors[0].model_copy(update={
        "member_codes": ["SAIL-A", "SAIL-B"], "truncated": True})]  # fmt: skip

    text = "\n".join(render_sections(sco, "duckdb"))

    assert "hull_rev.rig_type: SAIL (sail rig), 2 of 7 members: SAIL-A, SAIL-B" in text


def test_an_sco_with_no_anchor_renders_the_text_it_renders_today() -> None:
    anchored = render_sections(_sco(defined=True, anchored=True), "duckdb")
    bare = render_sections(_sco(defined=True, anchored=False), "duckdb")

    assert not any("ANCHOR MEMBERS" in part for part in bare)
    assert [part for part in anchored
            if "SAIL" not in part and "ANCHOR MEMBERS" not in part] == bare
