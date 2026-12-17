"""Routing of equal-name joins and the automated Join Judge (unit P2-08 core, Decision 1).

Every reply is a mock; replies reach the Judge through `LLMClient`'s native structured path and
its parsed-text path. The failure floor: Tier 1 survivors admitted, Tier 2 not.
"""
from __future__ import annotations

import json
import re
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.engine.join_detector import TIER_1, TIER_2, JoinDetector
from sema.llm_client import LLMClient
from sema.log import logger
from sema.models.extraction import ExtractedColumn

pytestmark = pytest.mark.unit


def _schema() -> str:
    return "main"


def _col(table: str, name: str, dtype: str = "VARCHAR") -> ExtractedColumn:
    return ExtractedColumn(
        name=name, table_name=table, catalog="g", schema=_schema(), data_type=dtype,
        ref=f"duckdb://x/g/{_schema()}/{table}/{name}", semantic_type=None,
    )


class Evidence:
    """`RelationEvidence.contained` keyed by (referencing table, owner table, column); an
    unlisted pair is an undecided read. `null_rows` is 0 unless listed."""

    def __init__(
        self, counts: dict[tuple[str, str, str], tuple[int, int]],
        nulls: dict[tuple[str, str], int] | None = None,
    ) -> None:
        self.counts, self.nulls = counts, nulls or {}

    def contained(
        self, relation: tuple[str, str], columns: Any, owner: tuple[str, str], owner_columns: Any,
    ) -> tuple[int, int] | None:
        (column,) = list(columns)
        assert list(owner_columns) == [column]
        return self.counts.get((relation[1], owner[1], column))

    def null_rows(self, relation: tuple[str, str], columns: Any) -> int | None:
        (column,) = list(columns)
        return self.nulls.get((relation[1], column), 0)


def _pair() -> tuple[dict[tuple[str, str, str], tuple[int, int]], Evidence]:
    """On alpha (20,001 rows) and beta (60,000 rows): `shared_ref` with a unique side (Tier 1)
    and `other_ref` with one duplicate in 20,001 (Tier 2)."""
    profiles = {
        (_schema(), "alpha", "shared_ref"): (20001, 20001),
        (_schema(), "beta", "shared_ref"): (15000, 60000),
        (_schema(), "alpha", "other_ref"): (20000, 20001),
        (_schema(), "beta", "other_ref"): (15000, 60000),
    }
    evidence = Evidence({
        ("beta", "alpha", "shared_ref"): (15000, 14000),
        ("alpha", "beta", "shared_ref"): (20001, 14000),
        ("beta", "alpha", "other_ref"): (15000, 15000),
        ("alpha", "beta", "other_ref"): (20000, 15000),
    })
    return profiles, evidence


def _suffix_join(profiled: bool = True) -> dict[tuple[str, str, str], tuple[int, int]]:
    """A suffix-named join `beta.alpha_id -> alpha.alpha_id`: Tier 2 when the referenced side is
    profiled, Tier 3 (below the materialization threshold) when it is not."""
    referenced = {(_schema(), "alpha", "alpha_id"): (20001, 20001)} if profiled else {}
    return {**referenced, (_schema(), "beta", "alpha_id"): (900, 60000)}


def _columns(*names: str, tables: tuple[str, ...] = ("alpha", "beta")) -> list[ExtractedColumn]:
    out = [_col(t, n) for t in tables for n in names]
    if "alpha_id" in names:
        out = [c for c in out if c.name != "alpha_id"]
        out += [_col(t, "alpha_id", "BIGINT") for t in tables]
    return out


def _detect(
    columns: list[ExtractedColumn], profiles: dict[tuple[str, str, str], tuple[int, int]],
    evidence: Evidence, judge: Any = None,
) -> list[Any]:
    extra = {} if judge is None else {"judge": judge}
    return JoinDetector().detect(
        columns=columns, source_schema=_schema(), profiles=profiles,
        contained=evidence.contained, null_rows=evidence.null_rows, **extra,
    )


def _shape(out: list[Any]) -> list[tuple[str, str, str, int, float, str | None]]:
    return sorted((f.candidate.pk_table, f.candidate.pk_column, f.candidate.fk_table, f.tier,
                   f.confidence, f.cardinality) for f in out)


def _tier_1() -> tuple[str, str, str, int, float, str]:
    return ("alpha", "shared_ref", "beta", 1, TIER_1, "one_to_many")


def _tier_2() -> tuple[str, str, str, int, float, str]:
    return ("alpha", "other_ref", "beta", 2, TIER_2, "many_to_many")


def _reply(**verdicts: str) -> dict[str, Any]:
    return {"verdicts": [{"column": c, "verdict": v, "reason": "names and counts"}
                         for c, v in verdicts.items()]}


def _judge(client: Any) -> Any:
    from sema.engine.join_judge import JoinJudge

    return JoinJudge(client)


def _client(reply: dict[str, Any] | str, path: str) -> LLMClient:
    """A real `LLMClient` on a mocked model answering `reply` on the given path; its
    `invoke` is wrapped so a test counts the Judge's calls."""
    text = reply if isinstance(reply, str) else json.dumps(reply)
    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema, **kw: MagicMock(**{
        "invoke.side_effect": lambda prompt: {"parsed": schema.model_validate_json(text),
                                              "raw": None}})
    llm.invoke.return_value = MagicMock(content=text)
    client = LLMClient(llm, retry_max_attempts=1,
                       use_structured_output="true" if path == "structured" else "false")
    client.invoke = MagicMock(wraps=client.invoke)  # type: ignore[method-assign]
    return client


def _calls(client: Any) -> int:
    return int(client.invoke.call_count)


def _prompts(client: Any) -> list[str]:
    return [str(call.args[0]) for call in client.invoke.call_args_list]


@pytest.fixture(params=["structured", "text"])
def path(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def test_a_lone_unique_side_with_nulls_is_admitted_with_no_judge_call() -> None:
    profiles, evidence = _pair()
    profiles[(_schema(), "alpha", "shared_ref")] = (18000, 20001)
    evidence.nulls[("alpha", "shared_ref")] = 2001
    client = _client(_reply(shared_ref="reject"), "structured")
    out = _detect(_columns("shared_ref"), profiles, evidence, _judge(client))
    assert _shape(out) == [_tier_1()] and _calls(client) == 0


def test_an_all_null_side_is_rejected_with_no_judge_call() -> None:
    profiles, evidence = _pair()
    profiles[(_schema(), "alpha", "shared_ref")] = (0, 20001)
    evidence.nulls[("alpha", "shared_ref")] = 20001
    client = _client(_reply(shared_ref="join"), "structured")
    assert _detect(_columns("shared_ref"), profiles, evidence, _judge(client)) == []
    assert _calls(client) == 0


def test_one_duplicate_in_twenty_thousand_routes_and_a_join_admits_tier_2(path: str) -> None:
    profiles, evidence = _pair()
    client = _client(_reply(other_ref="join"), path)
    out = _detect(_columns("other_ref"), profiles, evidence, _judge(client))
    assert _shape(out) == [_tier_2()] and _calls(client) == 1


@pytest.mark.parametrize("reply", [
    _reply(other_ref="reject"), "not a reply", _reply(other_ref="maybe"),
])
def test_a_routed_tier_2_without_a_valid_join_is_not_admitted(reply: Any, path: str) -> None:
    profiles, evidence = _pair()
    client = _client(reply, path)
    assert _detect(_columns("other_ref"), profiles, evidence, _judge(client)) == []
    assert _calls(client) == 1


def test_a_failing_or_absent_judge_leaves_tier_2_out() -> None:
    profiles, evidence = _pair()
    failing = MagicMock()
    failing.invoke.side_effect = TimeoutError("no answer from upstream")
    assert _detect(_columns("other_ref"), profiles, evidence, _judge(failing)) == []
    assert failing.invoke.call_count == 1
    assert _detect(_columns("other_ref"), profiles, evidence, _judge(None)) == []
    assert _detect(_columns("other_ref"), profiles, evidence) == []


def test_two_survivors_on_a_pair_take_one_call_and_tiers_come_from_the_counts(path: str) -> None:
    profiles, evidence = _pair()
    client = _client(_reply(shared_ref="join", other_ref="join"), path)
    out = _detect(_columns("shared_ref", "other_ref"), profiles, evidence, _judge(client))
    assert _shape(out) == [_tier_2(), _tier_1()] and _calls(client) == 1


@pytest.mark.parametrize(("verdicts", "admitted"), [
    ({"shared_ref": "reject", "other_ref": "join"}, [_tier_2()]),
    ({"other_ref": "join", "shared_ref": "reject"}, [_tier_2()]),
    ({"shared_ref": "join", "other_ref": "reject"}, [_tier_1()]),
    ({"other_ref": "reject", "shared_ref": "join"}, [_tier_1()]),
])
def test_each_verdict_applies_to_its_own_column(
    verdicts: dict[str, str], admitted: list[Any], path: str,
) -> None:
    profiles, evidence = _pair()
    client = _client(_reply(**verdicts), path)
    out = _detect(_columns("shared_ref", "other_ref"), profiles, evidence, _judge(client))
    assert _shape(out) == admitted and _calls(client) == 1


def test_a_reject_drops_a_routed_tier_1_survivor() -> None:
    profiles, evidence = _pair()
    client = _client(_reply(shared_ref="reject", other_ref="reject"), "structured")
    assert _detect(_columns("shared_ref", "other_ref"), profiles, evidence, _judge(client)) == []
    assert _calls(client) == 1


def _equal_named(out: list[Any]) -> list[tuple[str, str, str, int, float, str | None]]:
    return _shape([f for f in out if f.candidate.by_equal_name])


def _suffixed(out: list[Any]) -> list[tuple[str, str, int]]:
    return [(f.candidate.pk_column, f.candidate.fk_column, f.tier)
            for f in out if not f.candidate.by_equal_name]


def test_a_tier_1_beside_a_suffix_named_join_routes_and_a_reject_drops_it_alone() -> None:
    profiles, evidence = _pair()
    client = _client(_reply(shared_ref="reject"), "structured")
    columns = _columns("shared_ref", "alpha_id")
    out = _detect(columns, {**profiles, **_suffix_join()}, evidence, _judge(client))
    assert _equal_named(out) == [] and _calls(client) == 1
    assert _suffixed(out) == [("alpha_id", "alpha_id", 2)]


def test_a_tier_1_beside_a_suffix_named_join_is_admitted_when_the_judge_fails() -> None:
    profiles, evidence = _pair()
    failing = MagicMock()
    failing.invoke.side_effect = RuntimeError("upstream said no")
    columns = _columns("shared_ref", "alpha_id")
    out = _detect(columns, {**profiles, **_suffix_join()}, evidence, _judge(failing))
    assert _equal_named(out) == [_tier_1()] and failing.invoke.call_count == 1


def test_a_tier_1_beside_a_join_below_the_threshold_is_admitted_with_no_call() -> None:
    profiles, evidence = _pair()
    client = _client(_reply(shared_ref="reject"), "structured")
    columns = _columns("shared_ref", "alpha_id")
    out = _detect(columns, {**profiles, **_suffix_join(profiled=False)}, evidence, _judge(client))
    assert _equal_named(out) == [_tier_1()] and _calls(client) == 0
    assert _suffixed(out) == [("alpha_id", "alpha_id", 3)]


@pytest.mark.parametrize("reply", [
    _reply(shared_ref="reject"),
    _reply(shared_ref="join", other_ref="join", ghost_ref="join"),
    _reply(shared_ref="reject", other_ref="maybe"),
    {"verdicts": [{"column": "shared_ref", "verdict": "join", "reason": "r", "tier": 1},
                  {"column": "other_ref", "verdict": "join", "reason": "r", "tier": 1}]},
    {"verdicts": [{"column": c, "verdict": "join", "reason": "r" * 301}
                  for c in ("shared_ref", "other_ref")]},
    {"verdicts": [{"column": c, "verdict": v, "reason": "r"} for c, v in
                  (("shared_ref", "reject"), ("other_ref", "join"), ("other_ref", "join"))]},
], ids=["missing", "extra", "bad-literal", "extra-field", "long-reason", "duplicate"])
def test_an_invalid_reply_gives_the_floor(reply: dict[str, Any], path: str) -> None:
    profiles, evidence = _pair()
    client = _client(reply, path)
    out = _detect(_columns("shared_ref", "other_ref"), profiles, evidence, _judge(client))
    assert _shape(out) == [_tier_1()] and _calls(client) == 1


def test_a_pair_nominated_in_one_direction_only_joins_nothing_the_other_way() -> None:
    columns = [_col("alpha", "member id"), _col("beta", "member_id")]
    profiles = {(_schema(), "alpha", "member id"): (800, 800),
                (_schema(), "beta", "member_id"): (700, 4000)}
    evidence = Evidence({("beta", "alpha", "member_id"): (700, 700)})
    evidence.contained = lambda *args: (700, 700)  # type: ignore[method-assign]
    evidence.null_rows = lambda *args: 0  # type: ignore[method-assign]
    assert _detect(columns, profiles, evidence) == []


def test_one_call_per_routed_table_pair() -> None:
    profiles, evidence = _pair()
    profiles[(_schema(), "gamma", "other_ref")] = (15000, 60000)
    evidence.counts[("gamma", "alpha", "other_ref")] = (15000, 15000)
    evidence.counts[("alpha", "gamma", "other_ref")] = (20000, 15000)
    client = _client(_reply(other_ref="join"), "structured")
    columns = _columns("other_ref", tables=("alpha", "beta", "gamma"))
    out = _detect(columns, profiles, evidence, _judge(client))
    assert sorted((f.candidate.pk_table, f.candidate.fk_table) for f in out) == [
        ("alpha", "beta"), ("alpha", "gamma")]
    named = sorted(tuple(t for t in ("alpha", "beta", "gamma") if t in p) for p in _prompts(client))
    assert named == [("alpha", "beta"), ("alpha", "gamma")]


def test_the_prompt_states_the_pair_its_counts_and_its_other_joins() -> None:
    profiles, evidence = _pair()
    client = _client(_reply(shared_ref="join", other_ref="join"), "structured")
    columns = _columns("shared_ref", "other_ref", "alpha_id")
    _detect(columns, {**profiles, **_suffix_join()}, evidence, _judge(client))
    (prompt,) = _prompts(client)
    for word in ("alpha", "beta", "shared_ref", "other_ref", "alpha_id"):
        assert word in prompt
    assert re.search(r"20,?001", prompt) and re.search(r"60,?000", prompt)
    assert "example" not in prompt.lower()


def test_the_instructions_reject_a_compound_identifier_component_as_a_class() -> None:
    from sema.engine.join_judge import JoinJudge

    text = JoinJudge._instructions()
    assert "together with other columns" in text
    assert "example" not in text.lower() and "e.g." not in text.lower()
    assert re.findall(r"\d+", text) == ["300"]  # the reason's length limit, nothing else


def test_a_judge_failure_logs_one_warning_with_the_type_and_not_the_message() -> None:
    profiles, evidence = _pair()
    failing = MagicMock()
    failing.invoke.side_effect = RuntimeError("secret-detail from upstream")
    lines: list[str] = []
    handler = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        out = _detect(_columns("shared_ref", "other_ref"), profiles, evidence, _judge(failing))
    finally:
        logger.remove(handler)
    assert _shape(out) == [_tier_1()]
    assert len(lines) == 1 and "RuntimeError" in lines[0] and "secret-detail" not in lines[0]


def _repeating_pair() -> Any:
    """Two referencing columns that normalize equal (`member id`, `member_id`) against one
    referenced `member_id`: both offered under the referenced name."""
    from sema.engine.join_judge import SharedColumn, TablePair

    column = SharedColumn("member_id", "VARCHAR", 800, 800, 700, 700, 1.0, 1.0)
    return TablePair("alpha", 800, "beta", 4000, [column, column], [])


def test_a_prompt_formatting_bug_raises_and_asks_no_model() -> None:
    from sema.engine.join_judge import SharedColumn, TablePair

    column = SharedColumn("shared_ref", "VARCHAR", 1, 1, 1, 1, 1.0, 1.0)
    pair = TablePair("alpha", None, "beta", 60000, [column], [])  # type: ignore[arg-type]
    client = MagicMock()
    with pytest.raises(TypeError):
        _judge(client).decide(pair)
    assert client.invoke.call_count == 0


def test_repeated_offered_names_give_the_floor(path: str) -> None:
    twice = {"verdicts": [{"column": "member_id", "verdict": "join", "reason": "r"}] * 2}
    client = _client(twice, path)
    assert _judge(client).decide(_repeating_pair()) is None
    assert _calls(client) == 0
