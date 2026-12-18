"""Generic SQL rules: how SQL evaluates, on any warehouse and any domain. They reach every
model request in a system message, with the caller's own rules after them."""

from __future__ import annotations

from collections.abc import Sequence


def generic_sql_rules() -> tuple[str, ...]:
    return (
        (
            "WHERE and HAVING filters run before window functions. When LAG, LEAD or a "
            "running total needs rows outside the reported range, compute the window in a "
            "subquery or CTE and filter the reported rows in the outer query."
        ),
        (
            "When a query aggregates over two or more one-to-many child relations of the same "
            "parent, aggregate each child to the parent's key in its own subquery or CTE, then "
            "LEFT JOIN each to the parent, so one child's rows do not multiply another's counts "
            "or sums."
        ),
    )


def sql_messages(
    prompt: str,
    conventions: Sequence[str] = (),
    rules: Sequence[str] = (),
) -> list[dict[str, str]]:
    """The chat messages for one request: SQL rules in a system message, core's first, and the
    caller's conventions before the last question line. A core rule the caller already states
    is sent once, as the caller states it."""
    if conventions:
        block = (
            "Conventions (apply to every query):\n"
            + "\n".join(f"- {c}" for c in conventions)
            + "\n"
        )
        at = prompt.rfind("\nQuestion: ")
        prompt = prompt[:at] + "\n" + block + prompt[at:] if at >= 0 else block + prompt
    stated = {*conventions, *rules}
    every = [*(r for r in generic_sql_rules() if r not in stated), *rules]
    user = {"role": "user", "content": prompt}
    if not every:
        return [user]
    system = "SQL rules:\n" + "\n".join(f"- {r}" for r in every)
    return [{"role": "system", "content": system}, user]
