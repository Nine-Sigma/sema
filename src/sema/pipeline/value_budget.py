"""Value lists fitted to a character budget shared evenly across the value columns."""

from __future__ import annotations

from itertools import accumulate

from sema.models.context import GovernedValue, SemanticContextObject


def fit_values(sco: SemanticContextObject, budget: int | None) -> SemanticContextObject:
    """The SCO with its value lists within `budget` characters of codes and labels.

    The shortest list is fitted first, so a list under its share keeps every value and
    returns the rest of its share to the lists after it. No budget gives the SCO as it is.
    """
    if budget is None or not sco.governed_values:
        return sco
    fitted = list(sco.governed_values)
    order = sorted(range(len(fitted)), key=lambda i: value_chars(fitted[i].values))
    remaining = budget
    for done, i in enumerate(order):
        share = remaining // (len(order) - done)
        fitted[i] = _fit_column(fitted[i], share, _anchor_members(sco, fitted[i]))
        remaining -= value_chars(fitted[i].values)
    return sco.model_copy(update={"governed_values": fitted})


def value_chars(values: list[dict[str, str | None]]) -> int:
    """The characters of a list's codes and labels, the measure the budget counts."""
    return sum(len(v.get("code") or "") + len(v.get("label") or "") for v in values)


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
    return [code for anchor in sco.hierarchy_anchors
            if (anchor.table, anchor.column) == (value.table, value.column)
            for code in anchor.member_codes]  # fmt: skip
