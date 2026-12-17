"""The Join Judge (Decision 1): one structured call per table pair whose equal-name joins the
counts alone cannot decide. The reply says join or reject per offered column; tier, confidence and
cardinality come from the counts, never from the reply.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sema.log import logger


class JoinVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    verdict: Literal["join", "reject"]
    reason: str = Field(max_length=300)


class JoinVerdicts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdicts: list[JoinVerdict]


@dataclass(frozen=True)
class SharedColumn:
    """One equal-name column pair as the Judge sees it; `left` and `right` are the pair's tables."""

    name: str
    data_type: str
    left_non_null: int
    left_distinct: int
    right_non_null: int
    right_distinct: int
    left_in_right: float | None
    right_in_left: float | None


@dataclass(frozen=True)
class TablePair:
    left: str
    left_rows: int
    right: str
    right_rows: int
    columns: Sequence[SharedColumn]
    other_joins: Sequence[str]


@dataclass(frozen=True)
class JoinJudge:
    """`client` is an `LLMClient` or None; with None every pair gets the caller's floor."""

    client: Any

    def decide(self, pair: TablePair) -> dict[str, bool] | None:
        """Per offered column, True for `join`. None for no client, a failed call, or a reply
        that does not name each offered column once, or offered names that repeat: the caller then
        applies the floor."""
        if self.client is None:
            return None
        offered = sorted(c.name for c in pair.columns)
        where = f"{pair.left}/{pair.right}"
        if len(set(offered)) < len(offered):  # a verdict per name could not tell them apart
            logger.warning(f"Join Judge not asked on {where}: {len(offered)} columns repeat a name")
            return None
        prompt = self.prompt(pair)
        try:
            reply = self.client.invoke(
                prompt, JoinVerdicts, table_ref=where, stage_name="join_judge")
        except Exception as exc:  # any model or transport failure gives the pair the floor
            logger.warning(
                f"Join Judge gave no verdict on {where} ({len(offered)} columns): "
                f"{type(exc).__name__}")
            return None
        named = sorted(v.column for v in reply.verdicts) if isinstance(reply, JoinVerdicts) else []
        if named != offered:
            logger.warning(
                f"Join Judge reply on {where} names {len(named)} columns, "
                f"not the {len(offered)} offered once each")
            return None
        return {v.column: v.verdict == "join" for v in reply.verdicts}

    def prompt(self, pair: TablePair) -> str:
        listed = "\n".join(self._column_line(pair, c) for c in pair.columns)
        return (
            f"{self._instructions()}\n\n"
            f"Tables: {pair.left}, {pair.left_rows:,} rows; "
            f"{pair.right}, {pair.right_rows:,} rows.\n"
            f"Shared columns:\n{listed}\n"
            f"Other joins between them: {', '.join(pair.other_joins) or 'none'}."
        )

    @staticmethod
    def _column_line(pair: TablePair, c: SharedColumn) -> str:
        return (
            f"- {c.name} ({c.data_type}): in {pair.left} {c.left_non_null:,} non-NULL rows, "
            f"{c.left_distinct:,} distinct; in {pair.right} {c.right_non_null:,} non-NULL rows, "
            f"{c.right_distinct:,} distinct; {_share(c.left_in_right)} of {pair.left}'s "
            f"distinct values are in {pair.right}, {_share(c.right_in_left)} of "
            f"{pair.right}'s in {pair.left}"
        )

    @staticmethod
    def _instructions() -> str:
        return """Two tables of one warehouse share columns of the same name. For each shared
column, decide whether a value it holds in one table names the same thing as the equal value in
the other table, so that the column joins the two tables, or whether the values are equal by
coincidence. Also reject a column whose value identifies a record or entity only
together with other columns, as one component of a compound identifier: on its own it cannot
join the two tables.

Answer with one verdict for each shared column listed below, and for no other:
- column: the shared column's name, as listed.
- verdict: join when equal values name the same thing in both tables; reject when they are equal
  by coincidence, or when the column is only one component of a compound identifier.
- reason: one sentence, at most 300 characters.

Read the table and column names and the counts: for each table, the column's non-NULL rows and
distinct values, and the share of one table's distinct values that the other table holds. Joins
already found between the two tables are listed last."""


def _share(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.3f}"
