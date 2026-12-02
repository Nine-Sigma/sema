"""Arm S's statement from the product's own generator.

`CoreGeneration.run_question` stands in for the harness's question loop, with its signature
and its record. The context comes from the arm's runtime as before; the statement comes from
`NL2SQLConsumer.plan()` on the SCO the provider kept after the deny policy; every statement
runs through the runtime's executor, so the runner meters and scores it unchanged.
"""

import time
from typing import Any

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer, PlanAttempt, SQLPlan


class CoreGeneration:
    def __init__(self, provider: Any, dialect: str) -> None:
        if not hasattr(provider, "last_sco"):
            raise TypeError("core generation needs an S provider that keeps its last SCO")
        self.provider, self.dialect = provider, dialect

    def run_question(self, question: Any, runtime: Any, model: Any,
                     rep: int = 1) -> dict[str, Any]:  # fmt: skip
        started = time.perf_counter()
        context = runtime.context(question.question)
        record = {"question_id": question.id, "arm": runtime.arm, "rep": rep, "outcome": None,
                  "complete": False, "sql": None, "repairs": 0, "latency_s": 0.0,
                  "context_tokens": context.tokens, "error_class": None, "answer": None,
                  "attempts": []}  # fmt: skip
        if context.overflow:
            return {**record, "outcome": "context_overflow", "error_class": "context_overflow"}
        session = _Session(model, runtime.executor, runtime.row_limit)
        consumer = NL2SQLConsumer(self.dialect, max_repairs=runtime.max_repairs,
                                  **_prompt_budget(context))  # fmt: skip
        plan = consumer.plan(ConsumerRequest(question.question, "plan"), self.provider.last_sco,
                             ConsumerDeps(llm=session, sql_runtime=session))  # fmt: skip
        return {**record, **_outcome(plan, session.execution),
                "latency_s": time.perf_counter() - started}  # fmt: skip


def _prompt_budget(context: Any) -> dict[str, int]:
    """The context's token budget in characters, at the characters per token the harness
    measured on this context. An empty context keeps the consumer's default."""
    if not context.tokens:
        return {}
    # shortcut: the bound covers the whole prompt, so a context within the frame's and the
    # rules' length of its budget is cut; add their length if a receipt shows a cut.
    return {"max_prompt_chars": context.budget * len(context.text) // context.tokens}


class _Session:
    """One question's model and executor as the consumer's `llm` and `sql_runtime`: of the
    runtime protocol, only the dry run, the one call `plan()` makes."""

    def __init__(self, model: Any, executor: Any, row_limit: int) -> None:
        self.model, self.executor, self.row_limit = model, executor, row_limit
        self.failure: Exception | None = None
        self.execution: Any = None

    def invoke(self, prompt: str) -> str:
        # A model failure ends the question, as in the harness: no second paid call.
        if self.failure is not None:
            raise self.failure
        try:
            return str(self.model.complete([{"role": "user", "content": prompt}]).text)
        except Exception as exc:  # noqa: BLE001 - kept, then raised to the consumer
            self.failure = exc
            raise

    def explain(self, sql: str) -> str:
        """The dry run is the bounded run itself: the runner scores the last statement run.
        Only a statement error is raised for repair; a row cap or a timeout ends the question."""
        self.execution = self.executor.execute(sql, self.row_limit)
        if not self.execution.ok and self.execution.error_class == "sql_error":
            raise RuntimeError(self.execution.message)
        return ""


def _error_class(attempt: PlanAttempt) -> str | None:
    """The runner's word for the step that refused an attempt; a step it has none for keeps
    its own name and counts as validation."""
    if attempt.step == "validation" and not attempt.sql:
        return "no_sql"
    words = {"model": "model_error", "runtime": "sql_error", "validation": "validation_error"}
    word: str | None = words.get(str(attempt.step), attempt.step)
    return word


def _outcome(plan: SQLPlan, execution: Any) -> dict[str, Any]:
    """The plan in the harness record's words."""
    errors = [_error_class(a) for a in plan.history]
    attempts = [{"attempt": n, "sql": a.sql or None, "error_class": errors[n - 1]}
                for n, a in enumerate(plan.history, start=1)]  # fmt: skip
    shared = {"sql": plan.sql or None, "attempts": attempts, "repairs": len(attempts) - 1}
    if not plan.valid:
        failures = {"model_error": "infrastructure_failure", "sql_error": "execution_failure"}
        return {**shared, "outcome": failures.get(str(errors[-1]), "validation_failure"),
                "error_class": errors[-1]}  # fmt: skip
    if not execution.ok:
        attempts[-1]["error_class"] = execution.error_class
        return {**shared, "outcome": "execution_failure", "error_class": execution.error_class}
    # The harness holds no expected answer here: the runner's scorer turns "wrong" into the
    # verdict from the executor's rows, and a receipt keeps only a sample of them.
    return {**shared, "outcome": "wrong", "complete": True,
            "answer": [list(row) for row in execution.rows[:5]]}  # fmt: skip
