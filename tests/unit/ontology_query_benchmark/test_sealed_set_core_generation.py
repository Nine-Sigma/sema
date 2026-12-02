"""Arm S on core generation: the profile knob routes arm S's question loop to
`CoreGeneration`, which gets the statement from `NL2SQLConsumer.plan()` on the provider's
filtered SCO and returns the harness's record, so the runner meters and scores it unchanged.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from sema.connectors.duckdb import DuckDBConnector
from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.models.config import DuckDBConfig
from sema.models.target.identity import EntityIdentity
from sema.models.context import (
    GovernedValue,
    JoinPath,
    JoinPredicate,
    PhysicalAsset,
    Provenance,
    ResolvedEntity,
    ResolvedProperty,
    SemanticContextObject,
)
from showcase.ontology_query_benchmark import core_s_provider
from showcase.ontology_query_benchmark import runner_utils as ru
from showcase.ontology_query_benchmark.core_generation import CoreGeneration
from showcase.ontology_query_benchmark.profile import load_sealed_profile
from tests.unit.ontology_query_benchmark.runner_env import FakeModel
from tests.unit.ontology_query_benchmark.sealed_set_env import (
    ARM_REPLIES,
    ScriptedModel,
    materialize,
    question_texts,
    read_jsonl,
    sealed_set_module,
)

pytestmark = pytest.mark.unit

DENIED = "tax_ref"
COUNT = "SELECT count(*) AS n FROM shop.customer"
UNLISTED = "SELECT nope FROM shop.customer"
RECORD_KEYS = {"sql", "attempts", "context_tokens", "repairs", "latency_s", "error_class",
               "answer", "outcome", "complete"}  # fmt: skip


def _asset(table: str, *columns: str) -> PhysicalAsset:
    return PhysicalAsset(catalog="fixcat", schema="shop", table=table, columns=list(columns))


def _shop_sco() -> SemanticContextObject:
    """Two relations; the column the policy denies sits in every kind of fact."""
    customer, account = "fixcat.shop.customer", "fixcat.shop.account"
    seen = Provenance(source="test", confidence=1.0)
    return SemanticContextObject(
        physical_assets=[_asset("customer", "customer_id", "region_code", DENIED),
                         _asset("account", "account_id", "customer_id", DENIED)],
        entities=[ResolvedEntity(name="customer", physical_table=customer, provenance=seen,
                                 properties=[ResolvedProperty(
                                     name="tax reference", semantic_type="identifier",
                                     physical_column=DENIED, physical_table=customer,
                                     provenance=seen)])],
        join_paths=[JoinPath(from_table=customer, to_table=account, confidence=1.0,
                             join_predicates=[JoinPredicate(
                                 left_table=customer, left_column=DENIED,
                                 right_table=account, right_column=DENIED)])],
        governed_values=[GovernedValue(property_name="tax reference", column=DENIED,
                                       table="customer", values=[{"code": "T1", "label": "one"}])],
        consumer="nl2sql",
    )  # fmt: skip


def _provider(sco: SemanticContextObject, mp: pytest.MonkeyPatch) -> Any:
    """The core S provider, with retrieval and pruning replaced by a fixed SCO."""
    mp.setattr(core_s_provider, "prune_to_sco", lambda found: found)
    provider = core_s_provider.CoreSContextProvider(MagicMock())
    provider.engine = SimpleNamespace(retrieve=lambda question: sco)  # type: ignore[assignment]
    return provider


class Executions:
    """An executor that returns the given executions in order."""

    def __init__(self, harness: SimpleNamespace, *results: tuple[Any, ...]) -> None:
        self.results = [harness.models.Execution(*r) for r in results]
        self.sqls: list[str] = []

    def execute(self, sql: str, row_limit: int) -> Any:
        self.sqls.append(sql)
        return self.results[len(self.sqls) - 1]


OK_ROWS = (True, ("n",), ((3,),))


def _ask(harness: SimpleNamespace, mp: pytest.MonkeyPatch, model: Any, executor: Any, *,
         sco: SemanticContextObject | None = None,
         budget: int = 12000) -> dict[str, Any]:  # fmt: skip
    provider = _provider(sco or _shop_sco(), mp)
    policy = harness.models.ColumnPolicy(denied=(DENIED,))
    runtime = harness.workflow.ArmRuntime(
        "S", ru.SArmContext(harness, provider, budget, policy.is_denied), executor, policy,
        (), 1000, 2, 1.0)
    question = harness.models.Question("Q1", "count", "How many customers?", "table", None)
    return CoreGeneration(provider, "duckdb").run_question(question, runtime, model, rep=1)


def _model(harness: SimpleNamespace, *statements: str) -> FakeModel:
    return FakeModel(harness, [f"```sql\n{s}\n```" for s in statements])


def _prompts(model: Any) -> list[str]:
    return ["\n".join(str(m["content"]) for m in call) for call in model.calls]


def test_the_knob_is_off_unless_the_profile_sets_it(frozen: Path, tmp_path: Path) -> None:
    assert load_sealed_profile(materialize(tmp_path / "s", frozen)).core_generation is False


def test_arm_s_statements_come_from_the_core_plan_and_score_as_they_deserve(
    frozen: Path, harness: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "sealed_set"
    profile_path = materialize(root, frozen)
    profile_path.write_text(yaml.safe_dump(
        {**yaml.safe_load(profile_path.read_text()), "core_generation": True}))
    connector = DuckDBConnector(DuckDBConfig(path=str(root / "fixcat.duckdb")))
    try:
        assets = [PhysicalAsset(
            catalog=t.catalog, schema=t.schema, table=t.table_name,
            columns=[c.name for c in connector.extract_columns_dto(
                t.catalog, t.schema, t.table_name)])
            for catalog in connector.list_catalogs() for t in connector.discover_tables(catalog)]
    finally:
        connector.close()
    provider = _provider(SemanticContextObject(physical_assets=assets, consumer="nl2sql"),
                         monkeypatch)  # fmt: skip
    model = ScriptedModel(harness, question_texts(root / "neutral"), arm="S")
    sealed_set_module().run_sealed_set(profile_path, ("S",), 1, model=model,
                                       s_provider=provider, report=root / "report.md")
    receipts = read_jsonl(next((root / "neutral" / "sealed").rglob("receipts.jsonl")))
    found = {r["question_id"]: (r["outcome"], r["strict"], r["order_free"], r["final_sql"],
                                r["generation_calls"], r["sql_executions"]) for r in receipts}
    assert found == {
        qid: ("correct" if reply["S"].strict else "wrong", reply["S"].strict,
              reply["S"].order_free, reply["S"].sql, 1, 1)
        for qid, reply in ARM_REPLIES.items()}
    assert all(len(call) == 1 and "You are a SQL expert" in call[0]["content"]
               for call in model.calls)


def test_a_denied_column_never_reaches_the_core_prompt(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(harness, UNLISTED, COUNT)
    record = _ask(harness, monkeypatch, model, Executions(harness, OK_ROWS))
    prompts = _prompts(model)
    assert len(prompts) == 2 and all("region_code" in p for p in prompts)
    assert not any(DENIED in p for p in prompts)
    assert (record["outcome"], record["repairs"], record["sql"]) == ("wrong", 1, COUNT)


def test_the_record_has_the_harness_shape_and_each_attempt(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(harness, UNLISTED, COUNT, COUNT)
    executor = Executions(harness, (False, (), (), 0.0, "sql_error", "Binder Error: boom"),
                          OK_ROWS)  # fmt: skip
    record = _ask(harness, monkeypatch, model, executor)
    assert RECORD_KEYS <= set(record)
    assert [(a["sql"], a["error_class"]) for a in record["attempts"]] == [
        (UNLISTED, "validation_error"), (COUNT, "sql_error"), (COUNT, None)]
    assert "Binder Error: boom" in _prompts(model)[2]
    assert (record["outcome"], record["complete"], record["error_class"], record["answer"],
            record["repairs"]) == ("wrong", True, None, [[3]], 2)
    assert executor.sqls == [COUNT, COUNT]


def test_a_one_row_refusal_is_recorded_as_its_own_attempt(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sco = _shop_sco()
    sco.entities[0] = sco.entities[0].model_copy(update={
        "key_columns": ["region_code"], "identity": EntityIdentity(key_columns=("region_code",))})
    executor = Executions(harness, OK_ROWS)
    record = _ask(harness, monkeypatch, _model(harness, COUNT), executor, sco=sco)
    assert [a["error_class"] for a in record["attempts"]] == ["one_row", None]
    assert (record["outcome"], record["sql"], executor.sqls) == ("wrong", COUNT, [COUNT])


def test_an_invalid_plan_is_never_scored(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = Executions(harness)
    record = _ask(harness, monkeypatch, _model(harness, UNLISTED), executor)
    assert (record["outcome"], record["error_class"], record["complete"]) == (
        "validation_failure", "validation_error", False)
    assert executor.sqls == [] and len(record["attempts"]) == 3


def test_a_failure_no_rewrite_fixes_ends_the_question(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(harness, COUNT)
    timed_out = Executions(harness, (False, (), (), 0.0, "timeout", "too slow"))
    record = _ask(harness, monkeypatch, model, timed_out)
    assert (record["outcome"], record["error_class"], len(model.calls)) == (
        "execution_failure", "timeout", 1)
    failing = MagicMock()
    failing.complete.side_effect = RuntimeError("model HTTP 500")
    record = _ask(harness, monkeypatch, failing, Executions(harness))
    assert (record["outcome"], record["error_class"]) == ("infrastructure_failure", "model_error")
    assert failing.complete.call_count == 1


def test_an_overflowing_context_makes_no_call(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(harness, COUNT)
    record = _ask(harness, monkeypatch, model, Executions(harness), budget=1)
    assert (record["outcome"], record["error_class"]) == ("context_overflow", "context_overflow")
    assert model.calls == []


def test_a_context_within_the_token_budget_reaches_the_model_whole(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wide = SemanticContextObject(consumer="nl2sql", physical_assets=[
        _asset(f"relation_{t}", *(f"relation_{t}_column_{c}" for c in range(40)))
        for t in range(20)])
    model = _model(harness, "SELECT count(*) AS n FROM shop.relation_0")
    _ask(harness, monkeypatch, model, Executions(harness, OK_ROWS), sco=wide, budget=12000)
    [prompt] = _prompts(model)
    whole = build_sql_prompt(wide, "How many customers?", dialect="duckdb", max_chars=10**9)
    assert len(whole) > 12000 and prompt == whole
