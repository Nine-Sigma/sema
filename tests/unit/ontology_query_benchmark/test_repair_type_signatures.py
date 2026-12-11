"""Arm S's executor keeps a quoted type signature in a failed statement's message, so a
repair can see a type mismatch. Every other quoted span and every free digit run of four or
more stays masked as the frozen harness masks it, and arm A keeps the frozen mask.
"""

from types import SimpleNamespace

import duckdb
import pytest

from showcase.ontology_query_benchmark.runner_live_utils import arm_executors

pytestmark = pytest.mark.unit

SIGNATURE = "'>=(VARCHAR, DATE)'"
MESSAGE = (f"Binder Error: No function matches the given name and argument types {SIGNATURE}."
           " LINE 1: WHERE kind = 'PLAIN' AND label = 'Some Value' AND \"Other\" > 20240101")


class _Failing:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def execute_query_with_columns(self, *_: object, **__: object) -> None:
        raise self.exc


def _failed(harness: SimpleNamespace, arm: str, exc: Exception) -> object:
    executors = arm_executors(harness, _Failing(exc), 5.0, ("A", "S"))  # type: ignore[arg-type]
    return executors[arm].execute("SELECT 1", 10)


def test_arm_s_keeps_a_quoted_type_signature_and_masks_every_value(
    harness: SimpleNamespace,
) -> None:
    message = _failed(harness, "S", duckdb.BinderException(MESSAGE)).message  # type: ignore[attr-defined]

    assert SIGNATURE in message
    assert [v for v in ("PLAIN", "Some Value", "Other", "20240101") if v in message] == []
    assert "'?'" in message and '"?"' in message and "> #" in message


def test_arm_a_masks_the_type_signature_as_the_frozen_harness_does(
    harness: SimpleNamespace,
) -> None:
    failed = _failed(harness, "A", duckdb.BinderException(MESSAGE))

    assert failed.message == harness.clients.sanitize_message(MESSAGE)  # type: ignore[attr-defined]
    assert "VARCHAR" not in failed.message  # type: ignore[attr-defined]


@pytest.mark.parametrize("exc", [duckdb.BinderException(MESSAGE), RuntimeError(MESSAGE)])
def test_the_error_class_and_the_length_cap_are_the_frozen_ones(
    harness: SimpleNamespace, exc: Exception,
) -> None:
    long = Exception(MESSAGE + " x" * 400)
    for failing in (exc, long):
        kept, frozen = (_failed(harness, arm, failing) for arm in ("S", "A"))
        assert not kept.ok and kept.error_class == frozen.error_class  # type: ignore[attr-defined]
        assert kept.error_class == harness.clients.classify_exception(failing)  # type: ignore[attr-defined]
        assert len(kept.message) == len(frozen.message)  # type: ignore[attr-defined]


@pytest.mark.parametrize("value", ["'PLAIN'", "'(PLAIN)'", "'Name(Value)'", "'1234(INTEGER)'"])
def test_a_quoted_value_that_is_not_a_signature_stays_masked(
    harness: SimpleNamespace, value: str,
) -> None:
    message = _failed(harness, "S", RuntimeError(f"bad value {value}")).message  # type: ignore[attr-defined]

    assert message == "bad value '?'"
