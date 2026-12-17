"""A failed role-map call of the agreement pair is re-asked once; one answer never settles (S1).

Pinned contract, over invented relations and a mocked model:

- Under agreement a role map is asked twice. A call of the pair that exhausts the client's
  chain is re-asked once with the same prompt, so the same call key.
- When the re-ask fails too, the ask ends and every role stays open: one order's answer
  claims no agreement, so it settles nothing, and no later order is asked.
- A budget refusal is never re-asked and settles nothing.
- A reference or tie ask is re-asked the same way and never settles from one answer.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.intake.resolve.output_models import REFERENCE_PREFIX
from sema.llm_client import LLMStageError
from tests.unit.intake.resolve.role_agreement_env import (
    AGREEMENT_ENV,
    WIDE,
    WIDE_COLUMNS,
    Ask,
    agreement_of,
    answers_for,
    asking,
    resolve_under,
    wide,
)
from tests.unit.intake.resolve_roles_env import DICTIONARY, REFERENCE_TABLES, Synthetic
from tests.unit.intake.role_map_env import Scenario, chosen, subject_entry

pytestmark = pytest.mark.unit

ANSWER = Ask(answers_for(WIDE_COLUMNS), 0.8, "the label column reads as names")


@pytest.fixture(autouse=True)
def agreement_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(AGREEMENT_ENV, raising=False)


@pytest.fixture
def scene(tmp_path: Path) -> Iterator[Scenario]:
    found = wide(tmp_path / "wide")
    yield found
    found.con.close()


def _failing_on(client: MagicMock, failed: Collection[int]) -> MagicMock:
    """``client`` raises on the invokes numbered in ``failed`` (from 1)."""
    answer = client.invoke.side_effect
    count = [0]

    def _invoke(*args: Any, **kwargs: Any) -> Any:
        count[0] += 1
        if count[0] in failed:
            raise LLMStageError("", "intake", [("plain_invoke", ValueError("extra keys"))])
        return answer(*args, **kwargs)

    client.invoke.side_effect = _invoke
    return client


def _prompts(client: MagicMock) -> list[str]:
    return [str(call.args[0]) for call in client.invoke.call_args_list]


def test_a_failed_call_of_the_pair_is_re_asked_once_with_the_same_prompt(
    scene: Scenario,
) -> None:
    client = _failing_on(asking(ANSWER), {2})

    result, _ = resolve_under(scene, client)

    prompts = _prompts(client)
    assert len(prompts) == 3, len(prompts)
    assert prompts[1] == prompts[2]
    assert prompts[0] != prompts[1]
    name = chosen(result, WIDE, "name")
    assert (name.choice, name.source) == ("quax", "model"), name
    assert agreement_of(subject_entry(result, f"{WIDE}.name")) == "2/2"


def _left_open(result: Any) -> None:
    for role in ("concept_id", "name"):
        entry = subject_entry(result, f"{WIDE}.{role}")
        assert (entry.choice, entry.source, entry.agreement) == (None, None, None), entry
        assert entry.reason is not None and "failed" in entry.reason, entry.reason


def test_a_twice_failed_second_ask_leaves_every_role_open(scene: Scenario) -> None:
    client = _failing_on(asking(ANSWER), {2, 3})

    result, _ = resolve_under(scene, client)

    assert client.invoke.call_count == 3
    _left_open(result)


def test_a_twice_failed_first_ask_leaves_every_role_open_and_asks_no_more(
    scene: Scenario,
) -> None:
    client = _failing_on(asking(ANSWER), {1, 2})

    result, _ = resolve_under(scene, client)

    prompts = _prompts(client)
    assert len(prompts) == 2 and prompts[0] == prompts[1], len(prompts)
    _left_open(result)


def test_a_budget_refusal_is_not_re_asked_and_settles_nothing(scene: Scenario) -> None:
    """Regression guard: holds before B3; the refused second ask ends the ask."""
    client = asking(ANSWER)

    result, _ = resolve_under(scene, client, max_calls=1)

    assert client.invoke.call_count == 1
    for role in ("concept_id", "name"):
        entry = subject_entry(result, f"{WIDE}.{role}")
        assert (entry.choice, entry.source) == (None, None), entry
        assert entry.reason is not None and "budget" in entry.reason, entry.reason



def _failing_references(client: MagicMock, failed: Collection[int]) -> MagicMock:
    """``client`` raises on the reference-shaped invokes numbered in ``failed`` (from 1)."""
    answer = client.invoke.side_effect
    count = [0]

    def _invoke(prompt: str, output_model: Any, **kwargs: Any) -> Any:
        if _reference(output_model):
            count[0] += 1
            if count[0] in failed:
                raise LLMStageError("", "intake", [("plain_invoke", ValueError("extra keys"))])
        return answer(prompt, output_model, **kwargs)

    client.invoke.side_effect = _invoke
    return client


def _reference(output_model: Any) -> bool:
    return any(name.startswith(REFERENCE_PREFIX) for name in output_model.model_fields)


def _resolved_references(root: Path, failed: Collection[int]) -> tuple[Any, list[str]]:
    built = Synthetic(REFERENCE_TABLES, root, dictionaries=frozenset({DICTIONARY}))
    found = Scenario(built.con, built.source, built.structure, built.roles, root, {})
    asked = Ask({"property": "property", "description": "description"}, 0.9, "fits")
    client = _failing_references(asking(asked), failed)
    result, _ = resolve_under(found, client)
    built.close()
    calls = client.invoke.call_args_list
    return result, [str(call.args[0]) for call in calls if _reference(call.args[1])]


def test_a_failed_reference_call_is_re_asked_once_with_the_same_prompt(tmp_path: Path) -> None:
    _, sent = _resolved_references(tmp_path, {1})

    assert len(sent) == 3, len(sent)
    assert sent[0] == sent[1] != sent[2]


def test_a_reference_ask_never_settles_from_one_answer(tmp_path: Path) -> None:
    result, sent = _resolved_references(tmp_path, {2, 3})

    assert len(sent) == 3, len(sent)
    (entry,) = [a for a in result.ambiguities if "ribs" in a.members]
    assert (entry.choice, entry.source) == (None, None), entry
    assert entry.reason is not None and "failed" in entry.reason, entry.reason
