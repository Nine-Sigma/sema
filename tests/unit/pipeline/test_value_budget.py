"""Done-when 1.2: value lists fit a character budget shared evenly across the value columns.

A column under its share keeps every value and returns the rest of its share. A column over
its share keeps its term codes and its anchor members first and is marked truncated. No
budget, or no value list, gives the SCO as it is. The stand-in names no benchmark source.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.models.context import GovernedValue, HierarchyAnchor, SemanticContextObject
from sema.pipeline.context import prune_to_sco
from sema.pipeline.retrieval import RetrievalEngine
from tests.unit.pipeline.test_sco_closure import Graph, Table, Term

pytestmark = pytest.mark.unit

LONG = tuple(f"K{i:03d}" for i in range(100))


def listed(codes: tuple[str, ...], labeled: bool = True) -> list[dict[str, str | None]]:
    return [{"code": c, "label": f"kind {c}" if labeled else None} for c in codes]


def column(name: str, codes: tuple[str, ...], labeled: bool = True,
           **fields: Any) -> GovernedValue:  # fmt: skip
    return GovernedValue(property_name=name, column=name, table="crate",
                         values=listed(codes, labeled), **fields)  # fmt: skip


def fitted(sco: SemanticContextObject, budget: int | None) -> dict[str, GovernedValue]:
    from sema.pipeline.value_budget import fit_values

    return {g.column: g for g in fit_values(sco, budget).governed_values}


def codes(value: GovernedValue) -> list[str | None]:
    return [v["code"] for v in value.values]


@pytest.mark.parametrize("labeled", [True, False], ids=["labeled", "unlabeled"])
def test_a_list_under_its_share_stays_whole_and_returns_the_rest(labeled: bool) -> None:
    short = column("grade_code", ("A", "B", "C"), labeled)
    both = fitted(SemanticContextObject(governed_values=[short, column("kind_code", LONG)]), 400)
    alone = fitted(SemanticContextObject(governed_values=[column("kind_code", LONG)]), 200)

    assert both["grade_code"] == short and not both["grade_code"].truncated
    assert both["kind_code"].truncated
    assert len(codes(both["kind_code"])) > len(codes(alone["kind_code"]))


def test_the_same_list_is_whole_at_one_budget_and_cut_at_a_smaller_one() -> None:
    sco = SemanticContextObject(governed_values=[column("kind_code", LONG)])

    whole, cut = fitted(sco, 100_000)["kind_code"], fitted(sco, 60)["kind_code"]

    assert codes(whole) == list(LONG) and not whole.truncated
    assert 0 < len(codes(cut)) < len(LONG) and cut.truncated
    assert set(codes(cut)) <= set(LONG)


def test_term_codes_and_anchor_members_come_first_in_a_cut_list() -> None:
    term, members = LONG[-1], [LONG[-3], LONG[-2]]
    anchor = HierarchyAnchor(code="KX", label="kind group", table="crate", column="kind_code",
                             member_count=len(members), member_codes=members)  # fmt: skip
    decoy = anchor.model_copy(update={"column": "grade_code", "member_codes": [LONG[-4]]})
    sco = SemanticContextObject(governed_values=[column("kind_code", LONG, term_codes=[term])],
                                hierarchy_anchors=[anchor, decoy])  # fmt: skip

    cut = fitted(sco, 60 + line_chars(anchor) + line_chars(decoy))["kind_code"]

    assert cut.truncated and codes(cut)[:3] == [term, *members]
    assert LONG[-4] not in codes(cut)  # another column's anchor orders nothing here


def anchor(code: str, members: tuple[str, ...], column: str = "kind_code") -> HierarchyAnchor:
    return HierarchyAnchor(code=code, label=f"group {code}", table="crate", column=column,
                           member_count=len(members) + 5, member_codes=list(members))  # fmt: skip


def fitted_anchors(sco: SemanticContextObject, budget: int | None) -> list[HierarchyAnchor]:
    from sema.pipeline.value_budget import fit_values

    return fit_values(sco, budget).hierarchy_anchors


def test_a_budget_under_the_anchor_lists_trims_member_codes_and_keeps_the_count() -> None:
    whole = anchor("KX", LONG)
    sco = SemanticContextObject(hierarchy_anchors=[whole])

    (cut,) = fitted_anchors(sco, 60)

    assert cut.truncated and cut.member_count == whole.member_count
    assert cut.member_codes == list(LONG[: len(cut.member_codes)]) and cut.member_codes
    assert sum(map(len, cut.member_codes)) <= 60
    assert fitted_anchors(sco, None) == [whole] and not whole.truncated
    assert fitted_anchors(sco, 100_000) == [whole]


def test_value_lists_and_anchors_share_the_budget_shortest_first() -> None:
    short_anchor = anchor("KS", ("A", "B"))
    with_anchor = SemanticContextObject(governed_values=[column("kind_code", LONG)],
                                        hierarchy_anchors=[short_anchor])  # fmt: skip
    alone = fitted(SemanticContextObject(governed_values=[column("kind_code", LONG)]), 200)
    short_value = column("grade_code", ("A", "B", "C"))
    with_value = SemanticContextObject(governed_values=[short_value],
                                       hierarchy_anchors=[anchor("KL", LONG)])  # fmt: skip

    assert fitted_anchors(with_anchor, 400) == [short_anchor]
    assert len(codes(fitted(with_anchor, 400)["kind_code"])) > len(codes(alone["kind_code"]))
    assert fitted(with_value, 120)["grade_code"] == short_value
    (cut,) = fitted_anchors(with_value, 120)
    assert cut.truncated and 0 < len(cut.member_codes) < len(LONG)


def test_a_cut_value_list_ranks_by_the_anchors_untrimmed_members() -> None:
    members = (*(f"Z{i:03d}XYZ" for i in range(30)), *LONG[-40:])
    sco = SemanticContextObject(governed_values=[column("kind_code", LONG)],
                                hierarchy_anchors=[anchor("KX", members)])  # fmt: skip

    cut_values, (cut_anchor,) = fitted(sco, 400)["kind_code"], fitted_anchors(sco, 400)

    assert cut_anchor.truncated and not set(cut_anchor.member_codes) & set(LONG)
    assert cut_values.truncated and codes(cut_values)
    assert codes(cut_values) == list(LONG[-40:][: len(codes(cut_values))])


def scored_anchors(count: int) -> list[HierarchyAnchor]:
    return [anchor(f"G{i:02d}", (f"M{i:02d}A", f"M{i:02d}B")).model_copy(
        update={"score": ((i * 7) % count) / count}) for i in range(count)]  # fmt: skip


def line_chars(a: HierarchyAnchor) -> int:
    return len(f"{a.table}.{a.column}: {a.code} ({a.label}), {a.member_count} members: ")


def test_anchor_lines_over_the_budget_drop_whole_anchors_lowest_score_first() -> None:
    anchors = scored_anchors(20)
    values = column("grade_code", ("A", "B", "C"))
    sco = SemanticContextObject(governed_values=[values], hierarchy_anchors=anchors)
    budget = sum(map(line_chars, anchors)) // 2

    kept = fitted_anchors(sco, budget)

    kept_codes = {k.code for k in kept}
    dropped = [a for a in anchors if a.code not in kept_codes]
    assert kept and dropped
    assert max(a.score for a in dropped) <= min(a.score for a in kept)
    assert sum(map(line_chars, kept)) <= budget
    assert [k.code for k in kept] == [a.code for a in anchors if a.code in kept_codes]
    assert codes(fitted(sco, budget)["grade_code"])  # the value list keeps a value


def test_a_budget_that_holds_every_anchor_line_drops_no_anchor() -> None:
    from sema.pipeline.value_budget import budget_chars, fit_values

    anchors = scored_anchors(20)
    sco = SemanticContextObject(hierarchy_anchors=anchors)

    kept = fitted_anchors(sco, sum(map(line_chars, anchors)) + 10)

    assert [k.code for k in kept] == [a.code for a in anchors]
    assert any(k.truncated for k in kept)
    assert fit_values(sco, budget_chars(sco)) == sco


def test_anchors_fitted_first_leave_each_value_list_its_last_value() -> None:
    values = column("grade_code", ("A" * 20, "B" * 20), labeled=False)
    anchors = [anchor(f"G{i:02d}", (f"{i:02d}AA", f"{i:02d}BB", f"{i:02d}CC"))
               for i in range(50)]  # fmt: skip
    sco = SemanticContextObject(governed_values=[values], hierarchy_anchors=anchors)

    assert codes(fitted(sco, 20 + sum(map(line_chars, anchors)) + 5)["grade_code"])


@pytest.mark.parametrize("sco", [
    SemanticContextObject(governed_values=[column("kind_code", LONG)]),
    SemanticContextObject(),
], ids=["values", "no value list"])  # fmt: skip
def test_no_budget_or_no_value_list_gives_the_sco_unchanged(sco: SemanticContextObject) -> None:
    from sema.pipeline.value_budget import fit_values

    assert fit_values(sco, None) == sco
    assert fit_values(SemanticContextObject(), 10) == SemanticContextObject()


class LowTermGraph(Graph):
    """A term hit less confident than the table expansion that brings the same code."""

    def _terms(self, token: str) -> list[dict[str, Any]]:
        return [{"node": {**r["node"], "confidence": 0.4}} for r in super()._terms(token)]


def test_a_code_a_term_hit_and_a_table_expansion_both_bring_is_a_term_code_after_dedup() -> None:
    graph = LowTermGraph(
        tables=(Table("main", "bin", "Bin", ("bin_id", "handling_code")),),
        terms=(Term("FR", "Fragile", members=(("main", "bin", "handling_code"),)),),
        codes={("main", "bin", "handling_code"): ("FR", "GL", "HV")},
    )
    engine = RetrievalEngine(driver=MagicMock())
    engine._run_query = graph.run_query  # type: ignore[method-assign]
    question = "Which bin is fragile?"

    candidates = engine.retrieve(question).candidates
    (kept,) = [c for c in candidates if c.get("type") == "value" and c.get("code") == "FR"]
    assert kept.get("source") != "retrieval_term_expansion"  # the expansion won dedup

    sco = prune_to_sco(engine.retrieve(question))
    (value,) = [g for g in sco.governed_values if "FR" in codes(g)]
    assert value.term_codes == ["FR"]
