"""Unit Q1: `sema context` and `sema query` fit, admit and trim a context with arm S's core
fit and one budget, 16,000 tokens at 4 characters each, and `sema query` takes its budget
and SQL dialect from `QueryConfig`.

The neutral fixture in `query_path_env` stands in for retrieval, the driver, the embedder
and the model, so no graph, embedder or model is called.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from sema.consumers.nl2sql.consumer import NL2SQLConsumer
from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.models.config import QueryConfig
from sema.models.context import SemanticContextObject
from sema.pipeline.orchestrate import run_context, run_query
from tests.unit.query_path_env import (
    RecordingModel,
    bays,
    candidate_set,
    entity,
    offline,
    values,
)

pytestmark = pytest.mark.unit

QUESTION = "How many crates per bay?"
COUNT = "SELECT count(*) AS n FROM cat.main.bay00"
Seen = list[tuple[NL2SQLConsumer, SemanticContextObject]]


def _with_kinds(count: int) -> Any:
    """Twelve small tables, the first with a coded column of `count` values."""
    tables = bays(12, "crate_count")
    tables[0]["columns"].append({"property": "kind", "column": "kind",
                                 "semantic_type": "categorical", "data_type": "VARCHAR"})
    return candidate_set(QUESTION, *tables, *values("bay00", "kind", count))


def _wide() -> Any:
    """Twelve tables whose uncut prompt is between 12,000 and 64,000 characters."""
    columns = [f"stacked_crate_measure_{i:03d}_in_the_bay" for i in range(40)]
    return candidate_set(QUESTION, *bays(12, *columns))


def _consumers(mp: pytest.MonkeyPatch) -> Seen:
    """Each consumer `run_query` plans with, and the context it plans on."""
    seen: Seen = []
    plan = NL2SQLConsumer.plan

    def recording(self: NL2SQLConsumer, request: Any, sco: Any, deps: Any) -> Any:
        seen.append((self, sco))
        return plan(self, request, sco, deps)

    mp.setattr(NL2SQLConsumer, "plan", recording)
    return seen


def _missing_types(prompt: str) -> list[str]:
    typed = [*(["crate_count (type: VARCHAR)"] * 12), "kind (type: VARCHAR"]
    return [t for t in dict.fromkeys(typed) if prompt.count(t) < typed.count(t)]


class TestRunContextFit:
    def test_twelve_tables_that_fit_give_twelve_tables(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        offline(monkeypatch, candidate_set(QUESTION, *bays(12, "crate_count")))

        sco = run_context(QueryConfig(question=QUESTION))

        assert len(sco["physical_assets"]) == 12

    def test_an_over_budget_value_list_is_trimmed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        offline(monkeypatch, _with_kinds(5000))

        sco = SemanticContextObject.model_validate(run_context(QueryConfig(question=QUESTION)))

        (kinds,) = sco.governed_values
        assert kinds.truncated and 0 < len(kinds.values) < 5000
        assert len(sco.physical_assets) == 12


class TestSemaContextJson:
    def test_each_column_type_is_in_the_json_when_it_is_set(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        offline(monkeypatch, candidate_set(
            QUESTION, entity("bay", 0.9, "shipped_on", data_type="DATE"),
            entity("yard", 0.8, "note", data_type=None)))

        sco = run_context(QueryConfig(question=QUESTION))

        columns = {p["physical_column"]: p for e in sco["entities"] for p in e["properties"]}
        assert "data_type" not in columns["note"] and "data_type" not in columns["yard_id"]
        assert columns["shipped_on"]["data_type"] == "DATE"


class TestRunQueryOneBudget:
    def test_a_fitted_prompt_reaches_the_model_uncut(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model, seen = RecordingModel(COUNT), _consumers(monkeypatch)
        offline(monkeypatch, _wide(), model)

        run_query(QueryConfig(question=QUESTION))

        (consumer, sco), prompt = seen[0], model.prompts[0]
        assert 12_000 < len(prompt) <= 64_000
        assert consumer.max_prompt_chars == 64_000
        assert prompt == build_sql_prompt(sco, QUESTION, "databricks", max_chars=sys.maxsize)

    def test_the_fit_trims_values_and_no_column_type_drops(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model = RecordingModel(COUNT)
        offline(monkeypatch, _with_kinds(5000), model)

        run_query(QueryConfig(question=QUESTION))

        prompt = model.prompts[0]
        assert _missing_types(prompt) == []
        assert "[truncated]" in prompt and len(prompt) <= 64_000

    def test_the_dialect_and_budget_come_from_the_query_config(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = QueryConfig(question=QUESTION, query_sql_dialect="duckdb",
                             query_budget_tokens=2_000)  # fmt: skip
        model, seen = RecordingModel(COUNT), _consumers(monkeypatch)
        offline(monkeypatch, _with_kinds(5000), model)

        run_query(config)

        (consumer, sco), prompt = seen[0], model.prompts[0]
        assert (consumer.dialect, consumer.max_prompt_chars) == ("duckdb", 8_000)
        assert len(prompt) <= 8_000 and any(g.truncated for g in sco.governed_values)
        assert prompt == build_sql_prompt(sco, QUESTION, "duckdb", max_chars=sys.maxsize)
        assert _missing_types(prompt) == []

    @pytest.mark.parametrize("operation", ["explain", "execute"])
    def test_a_runtime_operation_is_refused_for_a_dialect_other_than_databricks(
        self, operation: str, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = QueryConfig(question=QUESTION, operation=operation,
                             query_sql_dialect="duckdb")  # fmt: skip
        model = RecordingModel(COUNT)
        runtime = offline(monkeypatch, _with_kinds(3), model)

        with pytest.raises(ValueError, match="(?i)databricks"):
            run_query(config)

        runtime.assert_not_called()
        assert model.prompts == []

    def test_the_new_fields_read_no_common_environment_variable(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for name, value in {"DIALECT": "duckdb", "SQL_DIALECT": "duckdb",
                            "BUDGET_TOKENS": "1", "BUDGET": "1"}.items():  # fmt: skip
            monkeypatch.setenv(name, value)

        config = QueryConfig(question=QUESTION)

        assert (config.query_sql_dialect, config.query_budget_tokens) == ("databricks", 16_000)
