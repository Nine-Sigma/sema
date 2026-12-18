"""Core SQL rules: the generic rules reach every request in a system message, the caller's
conventions sit before the question, and a line the caller already states is sent once."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, convert_to_messages

from sema.consumers import resolve_consumer
from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer
from sema.consumers.nl2sql.prompting import build_sql_prompt
from tests.unit.nl2sql_env import shop_sco

pytestmark = pytest.mark.unit

def _core() -> tuple[str, ...]:
    # Imported here, so a consumer test fails on what reaches the model, not at collection.
    from sema.consumers.nl2sql.sql_rules import generic_sql_rules

    return tuple(generic_sql_rules())


def _good() -> str:
    return "SELECT customer_name FROM shop.customer"


def _system(*rules: str) -> dict[str, str]:
    return {"role": "system", "content": "SQL rules:\n" + "\n".join(f"- {r}" for r in rules)}


def _llm(*replies: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.side_effect = [MagicMock(content=r) for r in replies]
    return llm


def _plan(llm: MagicMock, **consumer: Any) -> None:
    NL2SQLConsumer(dialect="duckdb", **consumer).plan(
        ConsumerRequest(question="who?", operation="plan"), shop_sco(), ConsumerDeps(llm=llm))


def _sent(llm: MagicMock, call: int) -> list[dict[str, str]]:
    sent = llm.invoke.call_args_list[call].args[0]
    assert isinstance(sent, list), f"the model got a {type(sent).__name__}, not messages"
    return sent


def _user(sent: list[dict[str, str]]) -> str:
    [user] = [m["content"] for m in sent if m["role"] == "user"]
    return user


def test_the_core_rules_are_two_generic_sql_rules() -> None:
    core = _core()
    assert len(core) == 2 and all(isinstance(r, str) and r != "" for r in core)
    assert _core() == core


def test_the_fanout_rule_reaches_the_system_message() -> None:
    from sema.consumers.nl2sql.sql_rules import sql_messages

    [fanout] = [r for r in _core() if "one-to-many" in r]
    assert "its own subquery or CTE" in fanout and "LEFT JOIN each to the parent" in fanout
    system = sql_messages("Question: who?")[0]
    assert system["role"] == "system" and f"- {fanout}" in system["content"]


def test_with_no_caller_lines_the_core_rules_reach_the_model_in_a_system_message() -> None:
    llm = _llm(_good())
    _plan(llm)
    sent = _sent(llm, 0)
    whole = build_sql_prompt(shop_sco(), "who?", dialect="duckdb", max_chars=64000)
    assert sent == [_system(*_core()), {"role": "user", "content": whole}]


def test_the_callers_rules_follow_the_core_rules() -> None:
    llm = _llm(_good())
    _plan(llm, sql_rules=("Name every output column.",))
    assert _sent(llm, 0)[0] == _system(*_core(), "Name every output column.")


def test_the_callers_conventions_sit_before_the_question() -> None:
    llm = _llm("SELECT nope FROM shop.customer", _good())
    _plan(llm, conventions=("A shopper is one loyalty card.",))
    block = "Conventions (apply to every query):\n- A shopper is one loyalty card.\n"
    for call in (0, 1):
        sent = _sent(llm, call)
        assert sent[0] == _system(*_core())
        user = _user(sent)
        assert user.count(block) == 1
        assert user.index(block) < user.rindex("\nQuestion: ")


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("stated_as", ["sql_rules", "conventions"])
def test_a_core_rule_the_caller_states_is_sent_once(stated_as: str, index: int) -> None:
    llm = _llm(_good())
    rule = _core()[index]
    _plan(llm, **{stated_as: (rule,)})
    sent = _sent(llm, 0)
    assert sum(m["content"].count(rule) for m in sent) == 1
    if stated_as == "sql_rules":
        assert sent[0] == _system(*(r for r in _core() if r != rule), rule)


def test_a_repair_keeps_the_system_message() -> None:
    bad = "SELECT nope FROM shop.customer"
    llm = _llm(bad, _good())
    _plan(llm)
    first, repair = _sent(llm, 0), _sent(llm, 1)
    assert first[0] == repair[0] == _system(*_core())
    assert _user(repair).startswith(_user(first)) and bad in _user(repair)


def test_the_sema_query_path_sends_the_rules_as_chat_messages() -> None:
    llm = _llm(_good())
    consumer = resolve_consumer("nl2sql", dialect="duckdb", max_prompt_chars=64000)
    result = consumer.run(ConsumerRequest(question="who?", operation="plan"), shop_sco(),
                          ConsumerDeps(llm=llm))  # fmt: skip
    assert result.valid
    sent = _sent(llm, 0)
    assert sent[0] == _system(*_core())
    assert [type(m) for m in convert_to_messages(sent)] == [SystemMessage, HumanMessage]


def test_sql_messages_places_rules_and_conventions_as_the_screen_did() -> None:
    from sema.consumers.nl2sql.sql_rules import sql_messages

    frame = "CONTEXT\nthe context\n\nQuestion: who?\n\nSQL:"
    sent = sql_messages(frame, ("first", "second"), ("Name every output column.",))
    block = "Conventions (apply to every query):\n- first\n- second\n"
    assert sent == [_system(*_core(), "Name every output column."), {"role": "user", "content": (
        "CONTEXT\nthe context\n\n" + block + "\nQuestion: who?\n\nSQL:")}]


def test_sql_messages_puts_conventions_first_when_the_prompt_has_no_question_line() -> None:
    from sema.consumers.nl2sql.sql_rules import sql_messages

    sent = sql_messages("no question line", ("A shopper is one loyalty card.",), ())
    assert sent == [_system(*_core()), {"role": "user", "content": (
        "Conventions (apply to every query):\n- A shopper is one loyalty card.\nno question line")}]


def test_sql_messages_with_every_core_rule_stated_by_the_caller_has_no_system_message() -> None:
    from sema.consumers.nl2sql.sql_rules import sql_messages

    sent = sql_messages("CONTEXT\n\nQuestion: who?\n\nSQL:", _core(), ())
    assert [m["role"] for m in sent] == ["user"]
