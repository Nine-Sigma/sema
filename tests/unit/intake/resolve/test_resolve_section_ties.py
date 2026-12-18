"""A section the two role-map asks split goes to the tie ask (S1).

A concept list bound with no section is asked its section with its column roles. When the
two asks name different sections, the section is a required choice like any other split
required role: one tie ask over the section members and ``none``, settled only when both
orders name one member.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.intake.resolve.role_agreement_env import AGREEMENT_ENV, Ask, asking, calls_with
from tests.unit.intake.resolve.test_resolve_required_ties import REL, SQL, _tie
from tests.unit.intake.resolve.test_role_agreement import _resolved_reading_values
from tests.unit.intake.role_entries_env import concept_list
from tests.unit.intake.role_map_env import scenario, subject_entry

pytestmark = pytest.mark.unit

ROLES = {"concept_id": "kelt", "name": "wim"}
FIRST = Ask({**ROLES, "section": "concepts"}, 0.9, "one")
SECOND = Ask({**ROLES, "section": "code_lists"}, 0.6, "two")
SECTION = f"{REL}.section"


@pytest.fixture(autouse=True)
def agreement_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(AGREEMENT_ENV, raising=False)


def _resolved(root: Path, *picks: tuple[str, ...]) -> tuple[Any, Any]:
    client = _tie(asking(FIRST, SECOND), *picks)
    scene = scenario([SQL], [concept_list(REL, None)], root)
    return _resolved_reading_values(scene, client), client


def test_a_split_section_settles_when_both_tie_asks_name_one_member(tmp_path: Path) -> None:
    result, client = _resolved(tmp_path, ("concepts",))

    entry = subject_entry(result, SECTION)
    assert (entry.choice, entry.source) == ("concepts", "model"), entry
    assert "tie ask" in entry.reason and "disagree" in entry.reason, entry.reason
    assert len(calls_with(client, "reference_")) == 2
    assert set(client.offered[0]["reference_0"]) >= {"concepts", "code_lists", "none"}


def test_a_split_section_stays_open_when_the_tie_asks_disagree(tmp_path: Path) -> None:
    result, _ = _resolved(tmp_path, ("concepts",), ("code_lists",))

    entry = subject_entry(result, SECTION)
    assert (entry.choice, entry.source) == (None, None), entry
    assert "tie ask" in entry.reason, entry.reason
