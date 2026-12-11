"""Arm S's executor keeps a quoted type signature in a failed statement's message, so a
repair can see a type mismatch. Every other quoted span and every free digit run of four or
more stays masked as the frozen harness masks it, and arm A keeps the frozen mask. The toy
harness only cuts a message, so the clients here carry the frozen harness's rule.
"""

import re
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest

from showcase.ontology_query_benchmark.runner_live_utils import arm_executors

pytestmark = pytest.mark.unit


def _frozen_mask(message: str | None) -> str:
    """The frozen harness's `sanitize_message`, copied as a stand-in."""
    text = message or ""
    text = re.sub(r"'(?:[^'\\]|\\.)*'", "'?'", text)
    text = re.sub(r'"(?:[^"\\]|\\.)*"', '"?"', text)
    text = re.sub(r"(?<![A-Za-z_])\d{4,}", "#", text)
    return re.sub(r"\s+", " ", text).strip()[:300]


def _classify(exc: BaseException) -> str:
    return "sql_error" if isinstance(exc, duckdb.Error) else "infrastructure"


def _frozen_clients(harness: SimpleNamespace) -> SimpleNamespace:
    def failed_execution(exc: BaseException, latency_s: float) -> Any:
        return harness.models.Execution(False, (), (), latency_s, _classify(exc),
                                        _frozen_mask(str(exc)))  # fmt: skip

    clients = SimpleNamespace(sanitize_message=_frozen_mask, classify_exception=_classify,
                              failed_execution=failed_execution)  # fmt: skip
    return SimpleNamespace(models=harness.models, clients=clients)


class _Failing:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def execute_query_with_columns(self, *_: object, **__: object) -> None:
        raise self.exc


def _failed(harness: SimpleNamespace, arm: str, exc: Exception) -> Any:
    executors = arm_executors(_frozen_clients(harness), _Failing(exc), 5.0, ("A", "S"))
    return executors[arm].execute("SELECT 1", 10)


def _binder_error() -> duckdb.Error:
    connection = duckdb.connect()
    connection.execute('CREATE TABLE t (n INTEGER, s VARCHAR, "Other" VARCHAR)')
    try:
        connection.execute("SELECT upper(n) FROM t WHERE s = 'PLAIN' AND n > 20240101")
    except duckdb.Error as exc:
        return exc
    raise AssertionError("the statement was expected to fail")


def test_arm_s_keeps_a_quoted_type_signature_and_masks_every_value(
    harness: SimpleNamespace,
) -> None:
    message = _failed(harness, "S", _binder_error()).message

    assert "'upper(INTEGER)'" in message
    assert [v for v in ("PLAIN", "20240101") if v in message] == []
    assert "s = '?'" in message and "n > #" in message


def test_arm_a_masks_the_type_signature_as_the_frozen_harness_does(
    harness: SimpleNamespace,
) -> None:
    exc = _binder_error()
    failed = _failed(harness, "A", exc)

    assert failed.message == _frozen_mask(str(exc)) and "upper(INTEGER)" not in failed.message


@pytest.mark.parametrize("exc", [_binder_error(), RuntimeError("a '>=(VARCHAR, DATE)'")])
def test_the_error_class_is_the_frozen_one(harness: SimpleNamespace, exc: Exception) -> None:
    kept, frozen = (_failed(harness, arm, exc) for arm in ("S", "A"))

    assert not kept.ok and kept.error_class == frozen.error_class == _classify(exc)


@pytest.mark.parametrize(("message", "masked"), [
    ("x" * 290 + " '<(DATE, BIGINT)'", "x" * 290 + " '<(DATE, "),
    ("bad '>=(VARCHAR, DATE)''<(DATE, BIGINT)'", "bad '>=(VARCHAR, DATE)''<(DATE, BIGINT)'"),
])  # fmt: skip
def test_the_cap_cuts_a_kept_signature_and_adjacent_signatures_stay_apart(
    harness: SimpleNamespace, message: str, masked: str,
) -> None:
    assert _failed(harness, "S", RuntimeError(message)).message == masked


@pytest.mark.parametrize("signature", ["'+(DECIMAL(18,3), VARCHAR)'", "'~~(VARCHAR, INTEGER)'",
                                       "'substr(DATE, INTEGER_LITERAL, INTEGER_LITERAL)'",
                                       '"list_sum(BIGINT[])"'])
def test_a_quoted_type_signature_survives(harness: SimpleNamespace, signature: str) -> None:
    message = _failed(harness, "S", RuntimeError(f"no match for {signature}")).message

    assert message == f"no match for {signature}"


@pytest.mark.parametrize("value", ["'PLAIN'", "'(PLAIN)'", "'Name(Value)'", "'1234(INTEGER)'",
                                   "'ACME(LLC)'", "'Smith(JR)'", "'SMITH(JOHN, MARY)'",
                                   "'Hello()'", "'f(A(12345))'", "'f(DECIMAL(1234,2))'",
                                   "\"ACME(LLC)\"", "\"x '>=(A)' y\""])
def test_a_quoted_value_that_is_not_a_signature_stays_masked(
    harness: SimpleNamespace, value: str,
) -> None:
    message = _failed(harness, "S", RuntimeError(f"bad value {value}")).message

    assert message == f"bad value {value[0]}?{value[0]}"


@pytest.mark.parametrize("value", ["'apt(PH)'", "'-(NONE)'", "'lot(REAR UNIT)'",
                                   '"apt(PH)"', '"-(NONE)"', '"lot(REAR UNIT)"'])
def test_a_stored_value_with_a_name_and_an_upper_case_word_stays_masked(
    harness: SimpleNamespace, value: str,
) -> None:
    message = _failed(harness, "S", RuntimeError(f"Could not convert {value}")).message

    assert message == f"Could not convert {value[0]}?{value[0]}"
