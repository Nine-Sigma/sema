"""Value lists and anchor member lists fitted to a character budget shared evenly across
them."""

from __future__ import annotations

from itertools import accumulate

from sema.consumers.nl2sql.expansion_relations import uncompiled_anchors
from sema.models.context import GovernedValue, HierarchyAnchor, SemanticContextObject


def fit_values(sco: SemanticContextObject, budget: int | None) -> SemanticContextObject:
    """The SCO with its value lists and anchor lines within `budget` characters of codes,
    labels and anchor lines.

    Anchor lines come off the budget first; when they do not fit beside one value per list,
    whole anchors go, lowest score first, and anchor codes never take that held value. The
    shortest list is then fitted first, so a list under its share keeps every value and
    returns the rest of its share to the lists after it. No budget gives the SCO as it is.
    An anchor that compiles to an expansion relation sits outside the budget, untouched.
    """
    if budget is None or not (sco.governed_values or sco.hierarchy_anchors):
        return sco
    rest = uncompiled_anchors(sco)
    if len(rest) == len(sco.hierarchy_anchors):
        return _fit_all(sco, budget, sco)
    fit = _fit_all(sco.model_copy(update={"hierarchy_anchors": rest}), budget, sco)
    return _with_compiled(sco, rest, fit)


def _fit_all(sco: SemanticContextObject, budget: int,
             ranks: SemanticContextObject) -> SemanticContextObject:  # fmt: skip
    """Every value list and anchor of `sco` fitted to `budget`; a cut value list ranks by
    the anchor members of `ranks`, compiled anchors included."""
    anchors = _anchors_kept(sco, budget)
    fitted: list[GovernedValue | HierarchyAnchor] = [*sco.governed_values, *anchors]
    order = sorted(range(len(fitted)), key=lambda i: _chars(fitted[i]))
    remaining = budget - sum(map(_line_chars, anchors))
    reserve = sum(map(_shortest, sco.governed_values))
    for done, i in enumerate(order):
        item = fitted[i]
        if isinstance(item, GovernedValue):
            reserve -= _shortest(item)
        held = reserve if isinstance(item, HierarchyAnchor) else 0
        share = (remaining - held) // (len(order) - done)
        fitted[i] = _fit_list(ranks, item, share)
        remaining -= _chars(fitted[i])
    return sco.model_copy(update={
        "governed_values": [f for f in fitted if isinstance(f, GovernedValue)],
        "hierarchy_anchors": [f for f in fitted if isinstance(f, HierarchyAnchor)],
    })  # fmt: skip


def value_chars(values: list[dict[str, str | None]]) -> int:
    """The characters of a list's codes and labels, the measure the budget counts."""
    return sum(len(v.get("code") or "") + len(v.get("label") or "") for v in values)


def budget_chars(sco: SemanticContextObject) -> int:
    """The characters the budget counts across the SCO's value and anchor member lists; a
    compiled anchor is outside it."""
    return sum(map(value_chars, (g.values for g in sco.governed_values))) + sum(
        _line_chars(a) + _chars(a) for a in uncompiled_anchors(sco))


def _with_compiled(sco: SemanticContextObject, rest: list[HierarchyAnchor],
                   fit: SemanticContextObject) -> SemanticContextObject:  # fmt: skip
    """The fit with the input's compiled anchors back in their places, since a relation's
    number is its place among them."""
    def key(a: HierarchyAnchor) -> tuple[str | None, str, str, str, str]:
        return a.vocabulary, a.code, a.schema_name, a.table, a.column

    fitted = {key(a): a for a in fit.hierarchy_anchors}
    fitted_ids = {id(a) for a in rest}
    anchors = [fitted.get(key(a)) if id(a) in fitted_ids else a
               for a in sco.hierarchy_anchors]  # fmt: skip
    return fit.model_copy(update={"hierarchy_anchors": [a for a in anchors if a]})


def _anchors_kept(sco: SemanticContextObject, budget: int) -> list[HierarchyAnchor]:
    """The highest-scored anchors whose lines fit beside each value list's shortest value,
    in their given order."""
    room = budget - sum(map(_shortest, sco.governed_values))
    kept: set[int] = set()
    by_score = sorted(range(len(sco.hierarchy_anchors)),
                      key=lambda i: -sco.hierarchy_anchors[i].score)  # fmt: skip
    for i in by_score:
        room -= _line_chars(sco.hierarchy_anchors[i])
        if room < 0:
            break
        kept.add(i)
    return [a for i, a in enumerate(sco.hierarchy_anchors) if i in kept]


def _shortest(value: GovernedValue) -> int:
    """The characters of the list's shortest value, held for it while anchors are fitted."""
    return min((value_chars([v]) for v in value.values), default=0)


def _line_chars(anchor: HierarchyAnchor) -> int:
    """The anchor line without its codes, as the anchor members section renders it."""
    return len(f"{anchor.table}.{anchor.column}: {anchor.code} ({anchor.label}), "
               f"{anchor.member_count} members: ")  # fmt: skip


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
