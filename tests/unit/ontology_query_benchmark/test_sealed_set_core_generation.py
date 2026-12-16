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
KEPT_TEXT = "stated text that names no withheld column"
STAR = "SELECT * FROM shop.customer"
COUNT = "SELECT count(*) AS n FROM shop.customer"
UNLISTED = "SELECT nope FROM shop.customer"
RECORD_KEYS = {"sql", "attempts", "context_tokens", "repairs", "latency_s", "error_class",
               "answer", "outcome", "complete"}  # fmt: skip


def _asset(table: str, *columns: str, definition: str | None = None) -> PhysicalAsset:
    return PhysicalAsset(catalog="fixcat", schema="shop", table=table, columns=list(columns),
                         definition=definition)


def _shop_sco() -> SemanticContextObject:
    """Two relations; the column the policy denies sits in every kind of fact, and in the
    stated text of a relation, an entity and a column that stay."""
    customer, account = "fixcat.shop.customer", "fixcat.shop.account"
    seen = Provenance(source="test", confidence=1.0)
    names_it = f"filed under {DENIED}, the national reference"

    def column(name: str, physical: str, description: str) -> ResolvedProperty:
        return ResolvedProperty(name=name, semantic_type="identifier", physical_column=physical,
                                physical_table=customer, description=description,
                                provenance=seen)  # fmt: skip

    return SemanticContextObject(
        physical_assets=[
            _asset("customer", "customer_id", "region_code", DENIED, definition=names_it),
            _asset("account", "account_id", "customer_id", DENIED, definition=KEPT_TEXT)],
        entities=[ResolvedEntity(
            name="customer", physical_table=customer, provenance=seen, description=names_it,
            properties=[column("tax reference", DENIED, names_it),
                        column("region", "region_code", names_it),
                        column("customer number", "customer_id", KEPT_TEXT)])],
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
    mp.setattr(core_s_provider, "prune_to_sco", lambda found, **_: found)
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
         sco: SemanticContextObject | None = None, budget: int = 12000,
         **rules: Any) -> dict[str, Any]:  # fmt: skip
    provider = _provider(sco or _shop_sco(), mp)
    policy = harness.models.ColumnPolicy(denied=(DENIED,))
    runtime = harness.workflow.ArmRuntime(
        "S", ru.SArmContext(harness, provider, budget, policy.is_denied), executor, policy,
        (), 1000, 2, 1.0, **rules)
    question = harness.models.Question("Q1", "count", "How many customers?", "table", None)
    core = CoreGeneration(harness, provider, "duckdb")
    return core.run_question(question, runtime, model, rep=1)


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
    assert [[m["role"] for m in call] for call in model.calls] == [
        ["system", "user"]] * len(model.calls)
    from sema.consumers.nl2sql.sql_rules import generic_sql_rules

    system = "SQL rules:\n" + "\n".join(f"- {r}" for r in generic_sql_rules())
    assert all(len(call) == 2 and call[0] == {"role": "system", "content": system}
               and "You are a SQL expert" in call[1]["content"] for call in model.calls)


def test_a_denied_column_never_reaches_the_core_prompt(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(harness, UNLISTED, COUNT)
    record = _ask(harness, monkeypatch, model, Executions(harness, OK_ROWS))
    prompts = _prompts(model)
    assert len(prompts) == 2 and all("region_code" in p for p in prompts)
    assert not any(DENIED in p for p in prompts)
    assert all(p.count(KEPT_TEXT) == 2 for p in prompts)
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


def test_the_harness_gate_refuses_a_star_over_a_denied_column_before_it_runs(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, executor = _model(harness, STAR, COUNT), Executions(harness, OK_ROWS)
    record = _ask(harness, monkeypatch, model, executor)
    assert [(a["sql"], a["error_class"]) for a in record["attempts"]] == [
        (STAR, "select_star"), (COUNT, None)]
    assert executor.sqls == [COUNT] and "no SELECT *" in _prompts(model)[1]
    assert (record["outcome"], record["sql"]) == ("wrong", COUNT)


def test_the_statement_runs_as_the_harness_gate_guards_it(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def guard(sql: str, **rules: Any) -> Any:
        seen.append(rules)
        return harness.models.Validation(True, f"{sql}\nLIMIT 7", guard_limit=7)

    monkeypatch.setattr(harness.workflow, "validate_sql", guard)
    executor = Executions(harness, OK_ROWS)
    record = _ask(harness, monkeypatch, _model(harness, COUNT), executor)
    assert executor.sqls == [f"{COUNT}\nLIMIT 7"] == [record["sql"]]
    assert record["outcome"] == "wrong" and record["attempts"][0]["sql"] == COUNT
    assert (seen[0]["arm"], seen[0]["row_limit"]) == ("S", 1000)
    assert seen[0]["policy"].is_denied(DENIED)


def test_a_result_that_holds_a_denied_or_identifier_column_is_never_scored(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaked = (True, (DENIED,), (("T1",),))
    executor = Executions(harness, leaked, leaked, leaked)
    record = _ask(harness, monkeypatch, _model(harness, COUNT), executor)
    assert {a["error_class"] for a in record["attempts"]} == {"identifier_output"}
    assert (record["outcome"], record["error_class"], record["complete"], record["answer"]) == (
        "validation_failure", "identifier_output", False, None)


def test_core_generation_refuses_a_harness_with_no_statement_gate(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(harness.workflow, "validate_sql")
    with pytest.raises(TypeError, match="gate"):
        CoreGeneration(harness, _provider(_shop_sco(), monkeypatch), "duckdb")


def test_an_entity_coarser_than_its_rows_adds_no_attempt(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sco = _shop_sco()
    sco.entities[0] = sco.entities[0].model_copy(update={
        "key_columns": ["region_code"], "identity": EntityIdentity(key_columns=("region_code",))})
    executor = Executions(harness, OK_ROWS)
    record = _ask(harness, monkeypatch, _model(harness, COUNT), executor, sco=sco)
    assert [a["error_class"] for a in record["attempts"]] == [None]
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
        "infrastructure_failure", "timeout", 1)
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
    [call] = model.calls
    [prompt] = [m["content"] for m in call if m["role"] == "user"]
    whole = build_sql_prompt(wide, "How many customers?", dialect="duckdb", max_chars=10**9)
    assert len(whole) > 12000 and prompt == whole

def test_the_harness_rules_and_checks_reach_the_core_loop(
    harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(harness.workflow, "empty_result",
                        lambda rows: all(v == 0 for row in rows for v in row), raising=False)
    monkeypatch.setattr(harness.workflow, "EMPTY_RESULT_MESSAGE", "came back empty",
                        raising=False)  # fmt: skip
    model = _model(harness, COUNT, COUNT)
    executor = Executions(harness, (True, ("n",), ((0,),)), OK_ROWS)
    record = _ask(harness, monkeypatch, model, executor,
                  conventions=("A shopper is one loyalty card.",),
                  sql_rules=("Filter after the window.",), sql_checks=("empty_result",))
    first = model.calls[0]
    assert [m["role"] for m in first] == ["system", "user"]
    from sema.consumers.nl2sql.sql_rules import generic_sql_rules

    rules = (*generic_sql_rules(), "Filter after the window.")
    assert first[0] == {"role": "system", "content": "SQL rules:\n" + "\n".join(
        f"- {r}" for r in rules)}
    user = first[1]["content"]
    assert user.index("- A shopper is one loyalty card.") < user.rindex("\nQuestion: ")
    assert model.calls[1][0] == first[0]
    assert "came back empty" in _prompts(model)[1]
    assert [a["error_class"] for a in record["attempts"]] == ["empty_result", None]
    assert (record["outcome"], record["repairs"], record["answer"]) == ("wrong", 1, [[3]])
