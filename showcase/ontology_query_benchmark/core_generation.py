"""Arm S's statement from the product's own generator.

`CoreGeneration.run_question` stands in for the harness's question loop, with its signature
and its record. The context comes from the arm's runtime as before; the statement comes from
`NL2SQLConsumer.plan()` on the SCO the provider kept after the deny policy. Every statement
passes the harness's own statement gate, runs as that gate guards it through the runtime's
executor, and passes the harness's result-column rule, so the run's column policy holds as
it does in the harness's loop and the runner meters and scores the run unchanged.
"""

import time
from typing import Any

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer, PlanAttempt, SQLPlan


class CoreGeneration:
    def __init__(self, harness: Any, provider: Any, dialect: str) -> None:
        if not hasattr(provider, "last_sco"):
            raise TypeError("core generation needs an S provider that keeps its last SCO")
        if not hasattr(harness.workflow, "validate_sql"):
            raise TypeError("core generation needs the harness's statement gate, validate_sql")
        self.harness, self.provider, self.dialect = harness, provider, dialect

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
        session = _Session(model, runtime, self.harness.workflow)
        # The provider's own bound, so a budget above the product's is not cut at its bound.
        chars = getattr(self.provider, "max_chars", None)
        consumer = NL2SQLConsumer(self.dialect, max_repairs=runtime.max_repairs,
                                  conventions=tuple(getattr(runtime, "conventions", ())),
                                  sql_rules=tuple(getattr(runtime, "sql_rules", ())),
                                  **({} if chars is None else {"max_prompt_chars": chars}))
        plan = consumer.plan(ConsumerRequest(question.question, "plan"), self.provider.last_sco,
                             ConsumerDeps(llm=session, sql_runtime=session))  # fmt: skip
        return {**record, **_outcome(plan, session),
                "latency_s": time.perf_counter() - started}  # fmt: skip


class _Session:
    """One question's model and gated executor as the consumer's `llm` and `sql_runtime`:
    of the runtime protocol, only the dry run, the one call `plan()` makes."""

    def __init__(self, model: Any, runtime: Any, workflow: Any) -> None:
        self.model, self.runtime, self.workflow = model, runtime, workflow
        self.validate_sql = workflow.validate_sql
        self.calls = 0
        self.fired: set[str] = set()
        self.failure: Exception | None = None
        self.execution: Any = None
        self.ran: str | None = None
        self.refusals: list[str] = []

    def invoke(self, messages: list[dict[str, str]]) -> str:
        # A model failure ends the question, as in the harness: no second paid call.
        if self.failure is not None:
            raise self.failure
        self.calls += 1
        try:
            return str(self.model.complete(messages).text)
        except Exception as exc:  # noqa: BLE001 - kept, then raised to the consumer
            self.failure = exc
            raise

    def explain(self, sql: str) -> str:
        """The dry run is the harness's gated, bounded run itself: its statement gate, the
        guarded statement through the executor, then its rule on the result's columns. A
        refusal that a rewrite can answer is raised for repair; any other failed run ends
        the question. The runner scores the last statement run."""
        runtime = self.runtime
        gate = self.validate_sql(sql, arm=runtime.arm, policy=runtime.policy,
                                 known_concepts=runtime.known_concepts,
                                 row_limit=runtime.row_limit)  # fmt: skip
        if not gate.ok:
            raise self._refusal(gate.error_class, gate.message)
        column = self._armed("window_filter") and self.workflow.window_filter(gate.sql)
        if column:
            raise self._fire("window_filter",
                             self.workflow.WINDOW_FILTER_MESSAGE.format(column=column))
        self.ran = gate.sql
        self.execution = runtime.executor.execute(gate.sql, runtime.row_limit)
        if not self.execution.ok:
            if self.execution.error_class == "sql_error":
                raise self._refusal("sql_error", self.execution.message)
            return ""
        leaked = [c for c in self.execution.columns
                  if runtime.policy.is_identifier(c) or runtime.policy.is_denied(c)]  # fmt: skip
        if leaked:
            raise self._refusal("identifier_output", f"result column '{leaked[0]}' is an "
                                "identifier; return aggregates only")  # fmt: skip
        if self._armed("empty_result") and self.workflow.empty_result(self.execution.rows):
            raise self._fire("empty_result", self.workflow.EMPTY_RESULT_MESSAGE)
        return ""

    def _armed(self, check: str) -> bool:
        """The harness's rule: each check fires at most once, and only while a repair is
        left to answer it."""
        return (check in self.runtime.sql_checks and check not in self.fired
                and self.calls <= self.runtime.max_repairs)  # fmt: skip

    def _fire(self, check: str, message: str) -> RuntimeError:
        self.fired.add(check)
        return self._refusal(check, message)

    def _refusal(self, error_class: str | None, message: str | None) -> RuntimeError:
        self.refusals.append(error_class or "validation_error")
        return RuntimeError(message or error_class)


def _error_class(attempt: PlanAttempt) -> str | None:
    """The runner's word for a step of the consumer's own that refused an attempt; a step
    it has no word for keeps its name and counts as validation."""
    if attempt.step == "validation" and not attempt.sql:
        return "no_sql"
    words = {"model": "model_error", "validation": "validation_error"}
    word: str | None = words.get(str(attempt.step), attempt.step)
    return word


def _outcome(plan: SQLPlan, session: _Session) -> dict[str, Any]:
    """The plan in the harness record's words. An attempt the gated run refused takes the
    class that run gave it, and a plan that ran is recorded as the gate guarded it."""
    gated = iter(session.refusals)
    errors = [next(gated, "sql_error") if a.step == "runtime" else _error_class(a)
              for a in plan.history]  # fmt: skip
    attempts = [{"attempt": n, "sql": a.sql or None, "error_class": errors[n - 1],
                 "step": a.step, "errors": list(a.errors)}
                for n, a in enumerate(plan.history, start=1)]  # fmt: skip
    shared = {"sql": plan.sql or None, "attempts": attempts, "repairs": len(attempts) - 1}
    execution = session.execution
    if not plan.valid:
        failures = {"model_error": "infrastructure_failure", "sql_error": "execution_failure"}
        return {**shared, "outcome": failures.get(str(errors[-1]), "validation_failure"),
                "error_class": errors[-1]}  # fmt: skip
    shared["sql"] = session.ran
    if not execution.ok:
        attempts[-1]["error_class"] = execution.error_class
        return {**shared, "outcome": "infrastructure_failure",
                "error_class": execution.error_class}  # fmt: skip
    # The harness holds no expected answer here: the runner's scorer turns "wrong" into the
    # verdict from the executor's rows, and a receipt keeps only a sample of them.
    return {**shared, "outcome": "wrong", "complete": True,
            "answer": [list(row) for row in execution.rows[:5]]}  # fmt: skip
