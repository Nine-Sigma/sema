"""The NL2SQL plan loop: what a repair prompt holds, which failures are repaired, and how
often a statement reaches the runtime."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer, SQLPlan
from tests.unit.nl2sql_env import shop_sco

pytestmark = pytest.mark.unit

GOOD = "SELECT customer_name FROM shop.customer"
OTHER = "SELECT region_code FROM shop.customer"
BAD = "SELECT nope FROM shop.customer"


def _llm(*replies: Any) -> MagicMock:
    llm = MagicMock()
    llm.invoke.side_effect = [r if isinstance(r, Exception) else MagicMock(content=r)
                              for r in replies]
    return llm


def _plan(llm: MagicMock, runtime: Any = None, operation: str = "plan",
          **consumer: Any) -> SQLPlan:
    return NL2SQLConsumer(dialect="duckdb", **consumer).plan(
        ConsumerRequest(question="who?", operation=operation), shop_sco(),
        ConsumerDeps(llm=llm, sql_runtime=runtime))


def _prompt(llm: MagicMock, call: int) -> str:
    return "\n".join(m["content"] for m in llm.invoke.call_args_list[call].args[0])


def test_a_repair_prompt_holds_the_refused_statement_and_its_errors() -> None:
    llm = _llm(BAD, GOOD)
    plan = _plan(llm)
    assert (plan.valid, plan.attempts, plan.sql) == (True, 2, GOOD)
    assert _prompt(llm, 1).startswith(_prompt(llm, 0))
    assert BAD in _prompt(llm, 1) and "Unknown column: nope" in _prompt(llm, 1)
    assert [(a.sql, a.step) for a in plan.history] == [(BAD, "validation"), (GOOD, None)]


@pytest.mark.parametrize("reply", [
    GOOD,
    f"```sql\n{GOOD}\n```",
    f"```\n{GOOD}\n```",
    f"Here is the query:\n```sql\n{GOOD}\n```",
    f"```sql\n{GOOD}\n```\nIt lists every name.",
    f"```sql {GOOD} ```",
    f"```{GOOD}```",
])
def test_a_fenced_reply_costs_no_attempt(reply: str) -> None:
    plan = _plan(_llm(reply))
    assert (plan.valid, plan.attempts, plan.sql) == (True, 1, GOOD)


def test_a_statement_the_runtime_refuses_is_repaired_without_running_it() -> None:
    runtime = MagicMock()
    runtime.explain.side_effect = [RuntimeError("Binder Error: no such function"), "scan"]
    llm = _llm(GOOD, OTHER)
    plan = _plan(llm, runtime, "execute")
    assert (plan.valid, plan.attempts, plan.sql) == (True, 2, OTHER)
    assert [a.step for a in plan.history] == ["runtime", None]
    assert GOOD in _prompt(llm, 1) and "Binder Error" in _prompt(llm, 1)
    runtime.execute.assert_not_called()


def test_a_statement_the_context_refuses_never_reaches_the_runtime() -> None:
    runtime = MagicMock()
    plan = _plan(_llm(BAD, BAD, BAD), runtime, "execute")
    assert (plan.valid, plan.attempts, plan.sql) == (False, 3, BAD)
    assert plan.errors and plan.history[-1].step == "validation"
    runtime.explain.assert_not_called()


@pytest.mark.parametrize(("operation", "explains", "executes"),
                         [("explain", 1, 0), ("execute", 1, 1)])
def test_a_statement_is_explained_once_and_run_no_more_often_than_before(
    operation: str, explains: int, executes: int,
) -> None:
    runtime = MagicMock()
    runtime.explain.return_value = "scan"
    runtime.execute.return_value = {"columns": ["customer_name"], "rows": [], "row_count": 0}
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=GOOD)
    result = NL2SQLConsumer(dialect="duckdb").run(
        ConsumerRequest(question="who?", operation=operation), shop_sco(),
        ConsumerDeps(llm=llm, sql_runtime=runtime))
    assert result.valid
    assert (runtime.explain.call_count, runtime.execute.call_count) == (explains, executes)
    if operation == "explain":
        assert result.data == {"explain": "scan"}


def test_a_failing_check_is_a_programming_error_and_is_not_retried() -> None:
    llm = _llm(GOOD, GOOD, GOOD)
    with patch("sema.consumers.nl2sql.validation.validate_sql_against_sco",
               side_effect=TypeError("broken check")):
        with pytest.raises(TypeError, match="broken check"):
            _plan(llm)
    assert llm.invoke.call_count == 1


def test_a_model_failure_is_tried_again_with_no_statement_to_fix() -> None:
    llm = _llm(Exception("timeout"), GOOD)
    plan = _plan(llm)
    assert (plan.valid, plan.attempts) == (True, 2)
    assert _prompt(llm, 1) == _prompt(llm, 0)
    assert (plan.history[0].step, plan.history[0].errors) == ("model", ["LLM error: timeout"])


def test_the_repair_count_is_the_callers() -> None:
    llm = _llm(BAD, GOOD)
    plan = _plan(llm, max_repairs=0)
    assert (plan.valid, plan.attempts, llm.invoke.call_count) == (False, 1, 1)


def test_the_defaults_stay() -> None:
    consumer = NL2SQLConsumer()
    assert (consumer.dialect, consumer.max_prompt_chars, consumer.max_repairs) == (
        "databricks", 64000, 2)
