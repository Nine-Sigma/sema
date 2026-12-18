"""The context fit the query path shares: the most candidate tables whose prompt fits a
character budget, then each value list trimmed until the uncut prompt fits."""

from __future__ import annotations

import sys
from bisect import bisect_left
from collections.abc import Callable

from sema.consumers.nl2sql.expansion_relations import expansion_chars
from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.models.context import SemanticCandidateSet, SemanticContextObject
from sema.pipeline.context import prune_to_sco
from sema.pipeline.value_budget import budget_chars, fit_values

ScoFilter = Callable[[SemanticContextObject], SemanticContextObject]


def fit_context(candidate_set: SemanticCandidateSet, question: str, *, max_chars: int,
                dialect: str, consumer: str = "nl2sql",
                sco_filter: ScoFilter | None = None) -> SemanticContextObject:  # fmt: skip
    """The most candidate tables whose filtered SCO fits `max_chars`, at the largest value
    budget that fits. The filter runs before every fit check, so a removed column never
    counts against the budget."""
    keep: ScoFilter = sco_filter or (lambda sco: sco)

    def fits(pruned: SemanticContextObject) -> bool:
        # Value lists are fitted before a table is left out: a table outranks values.
        kept = keep(pruned)
        if _overshoot(fit_values(kept, 0), question, max_chars, dialect) > 0:
            return False  # no value budget can fit these tables
        return _overshoot(fitted(kept, question, max_chars, dialect), question, max_chars,
                          dialect) <= 0  # fmt: skip

    sco = keep(prune_to_sco(candidate_set, consumer=consumer, fits=fits))
    return fitted(sco, question, max_chars, dialect)


def fitted(sco: SemanticContextObject, question: str, max_chars: int,
           dialect: str) -> SemanticContextObject:  # fmt: skip
    """The SCO at the largest value budget whose uncut prompt is within `max_chars`."""
    if _overshoot(sco, question, max_chars, dialect) <= 0:
        return sco
    total = budget_chars(sco)
    first_over = bisect_left(range(total + 1), True, key=lambda chars: _overshoot(
        fit_values(sco, chars), question, max_chars, dialect) > 0)
    return fit_values(sco, max(first_over - 1, 0))


def _overshoot(sco: SemanticContextObject, question: str, max_chars: int, dialect: str) -> int:
    """Above 0 when the uncut prompt, without the expansion relations' lines, is past
    `max_chars`."""
    prompt = build_sql_prompt(sco, question, dialect, max_chars=sys.maxsize)
    return len(prompt) - expansion_chars(sco) - max_chars
