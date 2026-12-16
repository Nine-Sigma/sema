"""Unit Q1: arm S's provider and core generation share one character budget, so a budget
above the product's 16,000 tokens is not cut at the product's 64,000 characters.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt
from showcase.ontology_query_benchmark import runner_utils as ru
from showcase.ontology_query_benchmark.core_generation import CoreGeneration
from showcase.ontology_query_benchmark.core_s_provider import CoreSContextProvider
from tests.unit.ontology_query_benchmark.runner_env import FakeExecutor, FakeModel
from tests.unit.query_path_env import bays, candidate_set

pytestmark = pytest.mark.unit

QUESTION = "How many crates per bay?"
COUNT = "SELECT count(*) AS n FROM cat.main.bay00"


def test_arm_s_at_twenty_thousand_tokens_is_not_cut_at_sixty_four_thousand_chars(
    harness: SimpleNamespace,
) -> None:
    columns = [f"stacked_crate_measure_{i:03d}_in_the_bay" for i in range(110)]
    found = candidate_set(QUESTION, *bays(12, *columns))
    provider = CoreSContextProvider(MagicMock(), budget_tokens=20_000)
    provider.engine = SimpleNamespace(retrieve=lambda question: found)  # type: ignore[assignment]
    policy = harness.models.ColumnPolicy(denied=())
    runtime = harness.workflow.ArmRuntime(
        "S", ru.SArmContext(harness, provider, 20_000, policy.is_denied),
        FakeExecutor(harness, ((3,),)), policy, (), 1000, 2, 1.0)
    model = FakeModel(harness, [f"```sql\n{COUNT}\n```"])
    question = harness.models.Question("Q1", "count", QUESTION, "table", None)

    CoreGeneration(harness, provider, "duckdb").run_question(question, runtime, model, rep=1)

    assert provider.last_sco is not None
    assert len(provider.last_sco.physical_assets) == 12
    [prompt] = [m["content"] for m in model.calls[0] if m["role"] == "user"]
    uncut = build_sql_prompt(provider.last_sco, QUESTION, "duckdb", max_chars=sys.maxsize)
    assert 64_000 < len(uncut) <= 80_000
    assert prompt == uncut
