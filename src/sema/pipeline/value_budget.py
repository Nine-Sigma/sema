"""Value lists and anchor member lists fitted to a character budget shared evenly across
them."""

from __future__ import annotations

from itertools import accumulate

from sema.models.context import GovernedValue, HierarchyAnchor, SemanticContextObject


def fit_values(sco: SemanticContextObject, budget: int | None) -> SemanticContextObject:
    """The SCO with its value lists and anchor member lists within `budget` characters of
    codes and labels.

    The shortest list is fitted first, so a list under its share keeps every value and
    returns the rest of its share to the lists after it. No budget gives the SCO as it is.
    """
    if budget is None or not (sco.governed_values or sco.hierarchy_anchors):
        return sco
    fitted: list[GovernedValue | HierarchyAnchor] = [*sco.governed_values,
                                                     *sco.hierarchy_anchors]  # fmt: skip
    order = sorted(range(len(fitted)), key=lambda i: _chars(fitted[i]))
    remaining = budget
    for done, i in enumerate(order):
        share = remaining // (len(order) - done)
        fitted[i] = _fit_list(sco, fitted[i], share)
        remaining -= _chars(fitted[i])
    return sco.model_copy(update={
        "governed_values": [f for f in fitted if isinstance(f, GovernedValue)],
        "hierarchy_anchors": [f for f in fitted if isinstance(f, HierarchyAnchor)],
    })  # fmt: skip


def value_chars(values: list[dict[str, str | None]]) -> int:
    """The characters of a list's codes and labels, the measure the budget counts."""
    return sum(len(v.get("code") or "") + len(v.get("label") or "") for v in values)


def budget_chars(sco: SemanticContextObject) -> int:
    """The characters the budget counts across the SCO's value and anchor member lists."""
    return sum(map(value_chars, (g.values for g in sco.governed_values))) + sum(
        len(code) for anchor in sco.hierarchy_anchors for code in anchor.member_codes)


def _chars(item: GovernedValue | HierarchyAnchor) -> int:
    if isinstance(item, HierarchyAnchor):
        return sum(map(len, item.member_codes))
    return value_chars(item.values)


def _fit_list(sco: SemanticContextObject, item: GovernedValue | HierarchyAnchor,
              share: int) -> GovernedValue | HierarchyAnchor:  # fmt: skip
    if isinstance(item, HierarchyAnchor):
        return _fit_anchor(item, share)
    return _fit_column(item, share, _anchor_members(sco, item))


def _fit_anchor(anchor: HierarchyAnchor, share: int) -> HierarchyAnchor:
    """An anchor over its share keeps the member codes that fit, in the graph's order."""
    if _chars(anchor) <= share:
        return anchor
    sizes = accumulate(map(len, anchor.member_codes))
    kept = [code for code, size in zip(anchor.member_codes, sizes) if size <= share]
    return anchor.model_copy(update={"member_codes": kept, "truncated": True})


def _fit_column(value: GovernedValue, share: int, members: list[str]) -> GovernedValue:
    """A list over its share keeps its term codes, then its anchor members, then the rest."""
    if value_chars(value.values) <= share:
        return value
    rank = {code: i for i, code in enumerate(dict.fromkeys([*value.term_codes, *members]))}
    ordered = sorted(value.values, key=lambda v: rank.get(v.get("code") or "", len(rank)))
    sizes = accumulate(value_chars([v]) for v in ordered)
    kept = [v for v, size in zip(ordered, sizes) if size <= share]
    cut = value.model_copy(update={"truncated": True})
    cut.values = kept
    return cut


def _anchor_members(sco: SemanticContextObject, value: GovernedValue) -> list[str]:
    """The untrimmed members of the input SCO, so trimming anchors never changes the ranking."""
    return [code for anchor in sco.hierarchy_anchors
            if (anchor.table, anchor.column) == (value.table, value.column)
            for code in anchor.member_codes]  # fmt: skip
