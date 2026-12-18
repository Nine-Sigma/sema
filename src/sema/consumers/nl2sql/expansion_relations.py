"""Expansion relations: a column's codes under a matched term, one relation per hierarchy
anchor whose member list is whole. The prompt states each in one line with no codes, outside
its budget; the statement gets the definition after generation, as a current relation does.
An anchor that compiles renders no anchor member line, and the value budget skips it."""

from __future__ import annotations

from dataclasses import dataclass

from sqlglot import exp

from sema.models.context import HierarchyAnchor, SemanticContextObject


@dataclass(frozen=True)
class ExpansionRelation:
    """`name` reads, in its one column `code`, the codes of `anchor`'s column under it."""

    name: str
    anchor: HierarchyAnchor
    query: exp.Select


def expansion_relations(sco: SemanticContextObject) -> list[ExpansionRelation]:
    """One relation per anchor whose member list is whole; none whose name a stored table
    takes. An anchor whose list was cut would compile a partial set, so it compiles none."""
    whole = [a for a in sco.hierarchy_anchors if a.member_codes and not a.truncated
             and len(a.member_codes) == a.member_count]  # fmt: skip
    stored = {a.table.lower() for a in sco.physical_assets}
    named = ((f"under_{n}", a) for n, a in enumerate(whole, 1))
    return [ExpansionRelation(name, a, exp.select("code").from_(exp.values(
        [(c,) for c in a.member_codes], alias="t", columns=["code"])))
        for name, a in named if name not in stored]  # fmt: skip


def uncompiled_anchors(sco: SemanticContextObject) -> list[HierarchyAnchor]:
    """The SCO's anchors that compile to no relation, in their order: only these render
    member lines and count against the value budget."""
    compiled = {id(r.anchor) for r in expansion_relations(sco)}
    return [a for a in sco.hierarchy_anchors if id(a) not in compiled]


def add_expansion_section(parts: list[str], sco: SemanticContextObject) -> None:
    """Each relation's column, term and count; never its codes."""
    relations = expansion_relations(sco)
    if not relations:
        return
    parts.append("\nEXPANSION RELATIONS (each is defined for you: read it by its bare name; "
                 "its one column is code):")
    parts.append("  To keep a column's codes under a term, filter "
                 "<column> IN (SELECT code FROM under_<n>).")
    parts.extend(f"  {r.name}: the {r.anchor.member_count} codes of {r.anchor.table}."
                 f"{r.anchor.column} under {r.anchor.code} ({r.anchor.label})"
                 for r in relations)  # fmt: skip


def expansion_chars(sco: SemanticContextObject) -> int:
    """The characters the section adds to a prompt, each line with its newline."""
    parts: list[str] = []
    add_expansion_section(parts, sco)
    return sum(len(p) + 1 for p in parts)
