"""Column notes for the facts counted on the data: the NULL share, the zero share, and the
entities a column holds one value for."""
from __future__ import annotations

from sema.models.context import ResolvedProperty


def fact_notes(prop: ResolvedProperty) -> list[str]:
    """One note per fact; a share of zero says nothing."""
    shares = (("NULL", prop.null_share), ("0", prop.zero_share))
    return [
        *(f"{value} in {_percent(share)} of rows" for value, share in shares if share),
        *(f"one value per {entity}, repeated on each of its rows"
          for entity in prop.constant_per),
    ]


def _percent(share: float) -> str:
    """A whole percent; a share that rounds to none or to all of the rows says which side."""
    whole = round(share * 100)
    if whole == 0:
        return "under 1%"
    if whole == 100 and share < 1:
        return "over 99%"
    return f"{whole}%"
