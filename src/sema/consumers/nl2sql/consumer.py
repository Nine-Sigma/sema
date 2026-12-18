"""NL2SQL consumer — generates constrained SQL from an SCO."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp

from sema.consumers.base import (
    ConsumerDeps,
    ConsumerRequest,
    ConsumerResult,
    ContextProfile,
)
from sema.consumers.nl2sql.current_relations import (
    CurrentRelation,
    current_relations,
    inline,
)
from sema.consumers.nl2sql.expansion_relations import ExpansionRelation, expansion_relations
from sema.consumers.nl2sql.join_completeness import missing_join_predicates
from sema.consumers.nl2sql.sql_rules import sql_messages
from sema.llm_client_utils import reply_text
from sema.models.context import SemanticContextObject


@dataclass
class PlanAttempt:
    """One generation: its statement, and the step that refused it, if any.

    `step` is "model", "validation", "join" or "runtime"; None for an accepted
    statement.
    """

    sql: str = ""
    step: str | None = None
    errors: list[str] = field(default_factory=list)
    explain: str | None = None


@dataclass
class SQLPlan:
    """Result of NL2SQL plan operation."""

    sql: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    attempts: int = 1
    columns: list[str] = field(default_factory=list)
    history: list[PlanAttempt] = field(default_factory=list)
    explain: str | None = None


@dataclass
class SQLResult:
    """Result of NL2SQL execute operation."""

    data: dict[str, Any] = field(default_factory=dict)
    summary: str | None = None


class NL2SQLConsumer:
    """NL2SQL consumer with dual interface."""

    name: str = "nl2sql"
    capabilities: set[str] = {"plan", "explain", "execute"}

    def __init__(
        self,
        dialect: str = "databricks",
        max_prompt_chars: int = 64000,
        max_repairs: int = 2,
        conventions: tuple[str, ...] = (),
        sql_rules: tuple[str, ...] = (),
    ) -> None:
        self.dialect = dialect
        self.max_prompt_chars = max_prompt_chars
        self.max_repairs = max_repairs
        self.conventions = conventions
        self.sql_rules = sql_rules

    def context_profile(self) -> ContextProfile:
        return ContextProfile()

    def run(
        self,
        request: ConsumerRequest,
        sco: SemanticContextObject,
        deps: ConsumerDeps,
    ) -> ConsumerResult:
        if request.operation not in self.capabilities:
            raise ValueError(
                f"Unsupported operation: {request.operation!r}. "
                f"Supported: {sorted(self.capabilities)}"
            )
        sql_plan = self.plan(request, sco, deps)
        result = ConsumerResult(
            artifact=sql_plan.sql,
            valid=sql_plan.valid,
            errors=sql_plan.errors,
            attempts=sql_plan.attempts,
            columns=sql_plan.columns,
        )

        if request.operation == "plan":
            return result

        if not sql_plan.valid:
            return result

        if request.operation == "explain":
            explain_text = self.explain(sql_plan, deps)
            result.data = {"explain": explain_text}
            return result

        if request.operation == "execute":
            sql_result = self.execute(sql_plan, request, deps)
            result.data = sql_result.data
            result.summary = sql_result.summary
            return result

        return result

    def plan(
        self,
        request: ConsumerRequest,
        sco: SemanticContextObject,
        deps: ConsumerDeps,
    ) -> SQLPlan:
        """Generate, check and repair: a statement the context or the runtime's dry
        run refuses goes back to the model with its errors, up to `max_repairs` times."""
        from sema.consumers.nl2sql.prompting import build_sql_prompt

        prompt = build_sql_prompt(
            sco, request.question,
            dialect=self.dialect,
            max_chars=self.max_prompt_chars,
        )
        history: list[PlanAttempt] = []
        relations = current_relations(sco)
        expansions = expansion_relations(sco)
        for _ in range(self.max_repairs + 1):
            # The join hint is conditional: it is given once, while a repair remains.
            hint = len(history) < self.max_repairs and not any(
                a.step == "join" for a in history
            )
            attempt = self._attempt(
                prompt + _repair_feedback(history), sco, deps, relations, hint, expansions,
            )
            history.append(attempt)
            if attempt.step is None:
                return self._accepted(attempt, history)
        hinted = next((a for a in history if a.step == "join"), None)
        # The hint is advice, so it never ends a question: with no repair accepted, the
        # hinted statement stands when the runtime takes it.
        if hinted is not None and (checked := _checked(hinted.sql, deps)).step is None:
            return self._accepted(checked, history)
        return SQLPlan(
            sql=next((a.sql for a in reversed(history) if a.sql), ""),
            valid=False, errors=history[-1].errors if history else [],
            attempts=len(history), history=history,
        )

    def _accepted(self, attempt: PlanAttempt, history: list[PlanAttempt]) -> SQLPlan:
        return SQLPlan(
            sql=attempt.sql, valid=True, attempts=len(history),
            columns=_output_columns(attempt.sql, self.dialect),
            history=history, explain=attempt.explain,
        )

    def _attempt(
        self,
        prompt: str,
        sco: SemanticContextObject,
        deps: ConsumerDeps,
        relations: list[CurrentRelation],
        hint: bool,
        expansions: list[ExpansionRelation],
    ) -> PlanAttempt:
        """One generation, with the current relations it reads inlined, and its checks.
        Only the model call and the runtime call are guarded: an error raised by a check is
        a defect and must surface."""
        from sema.consumers.nl2sql.validation import (
            validate_sql_against_sco,
        )

        try:
            messages = sql_messages(prompt, self.conventions, self.sql_rules)
            response = deps.llm.invoke(messages)  # type: ignore[union-attr]
        except Exception as e:  # noqa: BLE001 - a model client raises its provider's errors
            return PlanAttempt(step="model", errors=[f"LLM error: {e}"])
        written = _extract_sql(response)
        sql = inline(written, [*relations, *expansions], self.dialect)
        errors = validate_sql_against_sco(sql, sco, dialect=self.dialect)
        if errors:
            return PlanAttempt(sql, "validation", errors)
        hints = missing_join_predicates(written, sco, relations, self.dialect) if hint else []
        if hints:
            return PlanAttempt(sql, "join", hints)
        return _checked(sql, deps)

    def explain(self, plan: SQLPlan, deps: ConsumerDeps) -> str:
        if plan.explain is not None:
            return plan.explain
        if deps.sql_runtime is None:
            raise ValueError("No SQL runtime configured for explain")
        return deps.sql_runtime.explain(plan.sql)  # type: ignore[no-any-return]

    def execute(
        self,
        plan: SQLPlan,
        request: ConsumerRequest,
        deps: ConsumerDeps,
    ) -> SQLResult:
        if deps.sql_runtime is None:
            raise ValueError("No SQL runtime configured for execute")
        from sema.consumers.nl2sql.synthesize import synthesize_results

        exec_data = deps.sql_runtime.execute(plan.sql)
        summary = synthesize_results(
            request.question, plan.sql, exec_data, deps.llm,
        )
        return SQLResult(data=exec_data, summary=summary)


def _checked(sql: str, deps: ConsumerDeps) -> PlanAttempt:
    """The statement accepted, or refused by the runtime's dry run when there is a runtime."""
    if deps.sql_runtime is None:
        return PlanAttempt(sql)
    try:
        return PlanAttempt(sql, explain=deps.sql_runtime.explain(sql))
    except Exception as e:  # noqa: BLE001 - the runtime protocol names no error type
        return PlanAttempt(sql, "runtime", [f"SQL runtime error: {e}"])


def _output_columns(sql: str, dialect: str) -> list[str]:
    """One entry per output column, in order: the alias, else a bare column's
    name, else the expression's SQL text. A set operation's are its first branch's."""
    parsed = sqlglot.parse_one(sql, dialect=dialect)
    if not isinstance(parsed, exp.Query):
        return []
    return [
        s.alias or (s.name if isinstance(s, exp.Column) and not s.is_star
                    else s.sql(dialect=dialect))
        for s in parsed.selects
    ]


def _repair_feedback(history: list[PlanAttempt]) -> str:
    """The last refused statement and its errors; empty before the first one."""
    refused = next((a for a in reversed(history) if a.sql), None)
    if refused is None:
        return ""
    listed = "\n".join(f"- {e}" for e in refused.errors)
    if refused.step == "join":
        # The hint is conditional, so it must not read as an order to change the statement.
        return f"\n\nPrevious SQL:\n{refused.sql}\n\nCheck it before it runs:\n{listed}"
    return (
        f"\n\nPrevious SQL:\n{refused.sql}\n\nIt had errors:\n{listed}"
        "\n\nPlease fix and try again."
    )


def _extract_sql(response: Any) -> str:
    """The reply's first fenced block, without its language tag; else the reply as written.

    A fence left open runs to the end, since a reply can end or be cut before it closes.
    """
    raw = reply_text(response).strip()
    opener, flags = r"```(?:\w*[ \t]*\n|sql\b)?", re.DOTALL | re.IGNORECASE
    fenced = (re.search(opener + r"(.*?)```", raw, flags)
              or re.search(opener + r"(.*\S.*)", raw, flags))
    return (fenced.group(1) if fenced else raw).strip()
