"""Required roles the two asks disagree on go to B2's tie ask (S1 B4).

Pinned contract, over one invented relation and a mocked model:

- A required role whose two role-map asks name different columns is offered to the tie
  ask over the competing columns that pass its role's checks, and ``none``.
- It settles only when both orders of the tie ask name the same competing column, which
  is re-proved on the data; the reason says the tie ask settled it.
- A tie-ask disagreement, a ``none`` answer, a failed call, or no passing column leaves
  it open (never ``none``), with a reason that says which.
- Optional entries keep B2's rules in the same ask.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.intake.resolve.output_models import REFERENCE_PREFIX
from sema.intake.resolve.output_models_utils import ABSTAIN
from tests.unit.intake.model_calls_env import reasoned
from tests.unit.intake.resolve.role_agreement_env import AGREEMENT_ENV, Ask, asking, calls_with
from tests.unit.intake.resolve.test_role_agreement import _failing_after, _resolved_reading_values
from tests.unit.intake.role_entries_env import concept_list
from tests.unit.intake.role_map_env import Scenario, chosen, scenario, subject_entry, table

pytestmark = pytest.mark.unit

REL = "rm.req"
# `wim` and `zeb` both read as names; `quib` and `drel` are low-cardinality decoys.
SQL = table(
    REL, kelt="'K' || lpad(CAST(i AS VARCHAR), 2, '0')", wim="'Term entry ' || i",
    zeb="'Other label ' || i", quib="CASE WHEN i % 2 = 0 THEN 'Y' ELSE 'N' END",
    drel="CHR(65 + CAST(i % 3 AS INTEGER))",
)
FIRST = Ask({"concept_id": "kelt", "name": "wim"}, 0.9, "one")
SECOND = Ask({"concept_id": "kelt", "name": "zeb"}, 0.6, "two")


@pytest.fixture(autouse=True)
def agreement_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(AGREEMENT_ENV, raising=False)


def _scene(root: Path) -> Scenario:
    return scenario([SQL], [concept_list(REL, "concepts")], root)


def _enum(output_model: Any, name: str) -> tuple[str, ...]:
    return tuple(output_model.model_json_schema()["properties"][name]["enum"])


def _tie(client: MagicMock, *picks: Sequence[str]) -> MagicMock:
    """Reference call ``n`` answers each field with the first of ``picks[n]`` it offers
    (the last repeats), else abstains; every enum offered is kept on ``client.offered``."""
    answer = client.invoke.side_effect
    client.offered = []

    def _invoke(prompt: str, output_model: Any, **kwargs: Any) -> Any:
        fields = [
            n for n in output_model.model_fields
            if n.startswith(REFERENCE_PREFIX) and not n.endswith("_reason")
        ]
        if not fields:
            return answer(prompt, output_model, **kwargs)
        client.models.append(output_model)
        enums = {name: _enum(output_model, name) for name in fields}
        client.offered.append(enums)
        wanted = picks[min(len(client.offered), len(picks)) - 1]
        chosen = {
            name: next((w for w in wanted if w in enum), ABSTAIN) for name, enum in enums.items()
        }
        return reasoned(output_model, chosen, 0.8, "tie")

    client.invoke.side_effect = _invoke
    return client


def _resolved(root: Path, client: MagicMock) -> Any:
    return _resolved_reading_values(_scene(root), client)


def _name(root: Path, client: MagicMock) -> Any:
    return subject_entry(_resolved(root, client), f"{REL}.name")


def test_a_required_role_settles_when_both_tie_asks_name_one_competing_column(
    tmp_path: Path,
) -> None:
    client = _tie(asking(FIRST, SECOND), ("zeb",))

    result = _resolved(tmp_path, client)

    entry = subject_entry(result, f"{REL}.name")
    assert (entry.choice, entry.source) == ("zeb", "model"), entry
    assert chosen(result, REL, "name").choice == "zeb"
    assert "tie ask" in entry.reason and "disagree" in entry.reason, entry.reason
    assert len(calls_with(client, "reference_")) == 2
    offered = set(client.offered[0]["reference_0"])
    assert {"wim", "zeb", "none"} <= offered and "kelt" not in offered, offered


def test_a_required_role_stays_open_when_the_tie_asks_disagree(tmp_path: Path) -> None:
    client = _tie(asking(FIRST, SECOND), ("wim",), ("zeb",))

    entry = _name(tmp_path, client)

    assert (entry.choice, entry.source) == (None, None), entry
    assert "tie ask" in entry.reason and entry.reason.count("disagree") >= 2, entry.reason


def test_a_required_role_stays_open_on_a_none_answer(tmp_path: Path) -> None:
    client = _tie(asking(FIRST, SECOND), ("none",))

    entry = _name(tmp_path, client)

    assert (entry.choice, entry.source) == (None, None), entry
    assert "tie ask" in entry.reason and "none" in entry.reason, entry.reason


def test_a_required_role_stays_open_on_a_failed_tie_call(tmp_path: Path) -> None:
    client = _failing_after(_tie(asking(FIRST, SECOND), ("zeb",)), answered=2)

    entry = _name(tmp_path, client)

    # The failed tie call is re-asked once with the same prompt (S1 B3), then stops.
    assert client.invoke.call_count == 4
    assert (entry.choice, entry.source) == (None, None), entry
    assert "tie ask" in entry.reason and "failed" in entry.reason, entry.reason


def test_a_competing_column_that_fails_its_checks_is_not_offered_or_settled(
    tmp_path: Path,
) -> None:
    """`kelt` holds `concept_id`, so as `name` it fails `one_role_per_column`."""
    keyed = Ask({"concept_id": "kelt", "name": "kelt"}, 0.6, "two")
    client = _tie(asking(FIRST, keyed), ("kelt",))

    entry = _name(tmp_path, client)

    assert (entry.choice, entry.source) == (None, None), entry
    assert "tie ask" in entry.reason, entry.reason
    assert len(calls_with(client, "reference_")) == 2
    assert all("kelt" not in enums["reference_0"] for enums in client.offered), client.offered


def test_two_required_roles_the_tie_ask_names_one_column_for_both_stay_open(
    tmp_path: Path,
) -> None:
    """`concept_id` and `name` split over the same two columns; each column passes alone,
    so the tie ask may name one column for both, and then neither settles."""
    swapped = Ask({"concept_id": "wim", "name": "kelt"}, 0.6, "two")
    client = _tie(asking(FIRST, swapped), ("wim",))

    result = _resolved(tmp_path, client)

    for role in ("concept_id", "name"):
        entry = subject_entry(result, f"{REL}.{role}")
        assert (entry.choice, entry.source) == (None, None), entry
        assert "tie ask" in entry.reason and "checks" in entry.reason, entry.reason


def _optional_ask(root: Path, second_name: str) -> tuple[Any, MagicMock]:
    first = Ask({**FIRST.roles, "sensitive": "quib"}, 0.9, "one")
    second = Ask({**SECOND.roles, "name": second_name, "sensitive": "drel"}, 0.6, "two")
    client = _tie(asking(first, second), ("zeb", "drel"))
    return _resolved(root, client), client


def test_an_optional_tie_is_asked_first_and_unchanged_by_a_required_tie(
    tmp_path: Path,
) -> None:
    """The optional `sensitive` split keeps B2's own ask (same fields, same members);
    the required split gets a second tie ask after it."""
    alone, alone_client = _optional_ask(tmp_path / "alone", "wim")
    both, both_client = _optional_ask(tmp_path / "both", "zeb")

    assert len(calls_with(alone_client, "reference_")) == 2
    assert len(calls_with(both_client, "reference_")) == 4
    assert both_client.offered[:2] == alone_client.offered[:2], both_client.offered
    for result in (alone, both):
        sensitive = subject_entry(result, f"{REL}.sensitive")
        assert (sensitive.choice, sensitive.source) == ("drel", "model"), sensitive
    name = subject_entry(both, f"{REL}.name")
    assert (name.choice, name.source) == ("zeb", "model"), name
