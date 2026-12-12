"""The anchor members section: each matched term whose descendants are codes of a column."""
from __future__ import annotations

from sema.models.context import SemanticContextObject


def add_anchor_members_section(parts: list[str], sco: SemanticContextObject) -> None:
    """One line per anchor: its column, code, label, member count and member codes."""
    if not sco.hierarchy_anchors:
        return
    parts.append(
        "\nANCHOR MEMBERS (a matched term, then the codes under it that the column holds):"
    )
    parts.extend(
        f"  {a.table}.{a.column}: {a.code} ({a.label}), "
        f"{f'{len(a.member_codes)} of ' if a.truncated else ''}{a.member_count} members: "
        f"{', '.join(a.member_codes)}"
        for a in sco.hierarchy_anchors
    )
