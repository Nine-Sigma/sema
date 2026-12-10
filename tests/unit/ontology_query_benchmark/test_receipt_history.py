"""A receipt keeps the repair history: one `{step, error_class, errors}` per attempt, in
order, so a run's receipts say which step refused each statement and why."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from showcase.ontology_query_benchmark import runner, scorer
from showcase.ontology_query_benchmark import runner_utils as ru
from showcase.ontology_query_benchmark.core_generation import CoreGeneration
from showcase.ontology_query_benchmark.profile import Profile
from tests.unit.ontology_query_benchmark.runner_env import (
    FakeExecutor,
    FakeModel,
    s_provider,
)
from tests.unit.ontology_query_benchmark.test_runner import run_r01, settings
from tests.unit.ontology_query_benchmark.test_sealed_set_core_generation import (
    COUNT,
    DENIED,
    OK_ROWS,
    STAR,
    UNLISTED,
    Executions,
    _model,
    _provider,
    _shop_sco,
)

pytestmark = pytest.mark.unit


def _core_receipt(harness: SimpleNamespace, frozen: Path, profile: Profile,
                  mp: pytest.MonkeyPatch, model: Any, executor: Any) -> dict[str, Any]:  # fmt: skip
    """One slot of arm S on core generation, written as the runner writes a receipt."""
    provider = _provider(_shop_sco(), mp)
    policy = harness.models.ColumnPolicy(denied=(DENIED,))
    runtime = harness.workflow.ArmRuntime(
        "S", ru.SArmContext(harness, provider, 12000, policy.is_denied), executor, policy,
        (), 1000, 4, 1.0)
    question = ru.public_questions(harness, frozen, profile.harness, ("R01",))[0]
    paths = ru.question_paths(frozen, profile.harness)
    contract = scorer.load_contracts(paths, profile.harness.retired_questions)["R01"]
    core = CoreGeneration(harness, provider, "duckdb")
    receipt = runner.run_slot(runner.Slot(0, "S", "R01", 1), question, runtime, model,
                              contract, harness, settings(profile),
                              run_question=core.run_question)  # fmt: skip
    return dict(json.loads(json.dumps(receipt)))


def test_a_receipt_holds_the_step_class_and_errors_of_every_attempt_in_order(
    harness: SimpleNamespace, frozen: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaked = (True, (DENIED,), (("T1",),))
    executor = Executions(harness, (False, (), (), 0.0, "sql_error", "Binder Error: boom"),
                          leaked, OK_ROWS)  # fmt: skip
    model = _model(harness, UNLISTED, STAR, COUNT, COUNT, COUNT)
    receipt = _core_receipt(harness, frozen, profile, monkeypatch, model, executor)
    history = receipt["history"]
    assert [(h["step"], h["error_class"]) for h in history] == [
        ("validation", "validation_error"), ("runtime", "select_star"),
        ("runtime", "sql_error"), ("runtime", "identifier_output"), (None, None)]
    assert all(set(h) == {"step", "error_class", "errors"} for h in history)
    assert history[0]["errors"] and any("nope" in e for e in history[0]["errors"])
    assert [h["errors"] for h in history[1:]] == [
        ["SQL runtime error: name the output columns; no SELECT *"],
        ["SQL runtime error: Binder Error: boom"],
        [f"SQL runtime error: result column '{DENIED}' is an identifier; return aggregates only"],
        []]
    assert receipt["repairs"] == len(history) - 1 == 4


def test_a_receipt_from_harness_generation_still_writes_with_its_history(
    harness: SimpleNamespace, frozen: Path, profile: Profile,
) -> None:
    model = FakeModel(harness, ["```sql\nDELETE FROM main.s.person\n```"])
    receipt = run_r01(harness, frozen, profile, model, FakeExecutor(harness, ((42,),)),
                      s_provider())  # fmt: skip
    json.dumps(receipt)
    assert receipt["outcome"] == "validation_failure"
    assert receipt["history"] == [
        {"step": None, "error_class": "write_statement", "errors": []}] * 3
