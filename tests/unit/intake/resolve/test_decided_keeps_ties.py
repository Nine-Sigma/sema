"""A decided re-run keeps the ties Resolve bound by code (S1 close, Decision 6).

Pinned contract, over one invented CSV code list and a mocked model, through the graph:
the two role-map orders split ``lang`` (one names a proved column) and ``valid_from``
(one names a column that is not proved), so Resolve's tie step binds ``lang`` to its
column and ``valid_from`` to ``none``, both with ``source: code``. The contested ``code``
stops the run at Review. A decisions file then re-enters through ``decide``:

- A. Deciding ``code`` keeps ``lang`` on its column with ``source: code``, and the column
  lands in the assembled spec.
- B. Deciding ``code`` keeps ``valid_from`` settled on ``none``; it does not reopen.
- C. A human decision on ``lang`` still overrides the code-bound tie.
- D. A section the singleton rule settled by code is not restated: once a human moves
  the other list off ``concepts``, that section is worked out again and reopens.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sema.intake.calls.ledger import Ledger
from sema.intake.resolve.output_models import ROLE_PREFIX
from sema.intake.resolve.output_models_utils import NONE
from sema.intake.verify.base import Ambiguity
from tests.unit.intake.decisions_env import ROLES, presented, write_decisions
from tests.unit.intake.graph_env import (
    APPROVER,
    MAX_CALLS,
    ROLE_MAP,
    STRUCTURE_BATCH,
    Answer,
    GraphRun,
    choose_flat_lists,
    graph,
    routed_client,
)
from tests.unit.intake.model_calls_env import intake_config, reasoned

pytestmark = pytest.mark.unit

RELATION = "glim_tokens"
DESCRIPTOR = "id: glim\nidentity_system: glim\nrelease: '2026-10-23'\n"
LEXICON_CODE, MODEL_CODE, LANG = "item_code", "zorb", "tongue"
ROWS = 20
CODE, HUMAN = "code", "human"
# The model contests the lexicon's code column, so the run stops at Review.
SETTLED = {"code": MODEL_CODE, "display": "item_label", "section": "code_lists"}
# One order names a column for each optional role; the other names none for both.
SPLIT = {"lang": LANG, "valid_from": "vell"}


def _source(root: Path) -> Path:
    directory = root / "inputs"
    directory.mkdir(parents=True)
    header = f"{LEXICON_CODE},{MODEL_CODE},item_label,vell,{LANG}"
    rows = [
        f"T{i:02d},Z{i:02d},Term entry {i},Vell says a long sentence about item {i},"
        f"{('en', 'fr', 'de')[i % 3]}"
        for i in range(1, ROWS + 1)
    ]
    (directory / f"{RELATION}.csv").write_text("\n".join([header, *rows]) + "\n")
    return directory


def _map(answers: dict[str, str]) -> Answer:
    def _answer(model: type[BaseModel]) -> BaseModel:
        fields = {
            name: answers.get(name.removeprefix(ROLE_PREFIX), NONE)
            for name in model.model_fields
            if name.startswith(ROLE_PREFIX)
        }
        return reasoned(model, fields, 0.8, "the column facts fit the role")

    return _answer


def _config() -> Any:
    return intake_config(max_calls=MAX_CALLS, agreement=True)


def _discovered(root: Path) -> GraphRun:
    client = routed_client(
        {STRUCTURE_BATCH: [choose_flat_lists], ROLE_MAP: [_map({**SETTLED, **SPLIT})]},
        defaults={ROLE_MAP: _map(SETTLED)},
    )
    descriptor = root / "glim.run.yaml"
    descriptor.write_text(DESCRIPTOR)
    outcome = graph().discover(
        _source(root), descriptor=descriptor, client=client, root=root / "runs",
        config=_config(),
    )
    assert outcome.node == "review", outcome.node
    return GraphRun(root / "runs", outcome.run_id, client, outcome)


def _listed(run: GraphRun) -> dict[str, Ambiguity]:
    entries = presented(Ledger(run.root).run(run.run_id))
    return {entry.subject.rpartition(".")[2]: entry for entry in entries}


def _decide(run: GraphRun, root: Path, chosen: dict[str, str]) -> dict[str, Ambiguity]:
    before = _listed(run)
    rows = [(ROLES, before[role].subject, choice) for role, choice in chosen.items()]
    calls = run.client.invoke.call_count
    run.outcome = graph().approve(
        run.run_id, approver=APPROVER, client=run.client, root=run.root, config=_config(),
        decisions=write_decisions(root / "decisions.yaml", rows),
    )
    assert run.client.invoke.call_count == calls, "the decided re-run asked the model"
    return _listed(run)


def _settled(entry: Ambiguity) -> tuple[str | None, str | None]:
    return entry.choice, entry.source


def _spec_roles(run: GraphRun) -> dict[str, str | None]:
    (code_list,) = run.artifact("spec")["code_lists"]
    roles: dict[str, str | None] = code_list["roles"]
    return roles


def _open_roles(run: GraphRun) -> int:
    return int(run.artifact("run_metrics")["open_roles"])


def test_resolve_binds_both_split_roles_by_code(tmp_path: Path) -> None:
    """Regression guard: passes on HEAD."""
    listed = _listed(_discovered(tmp_path))

    assert _settled(listed["lang"]) == (LANG, CODE)
    assert _settled(listed["valid_from"]) == (NONE, CODE)
    assert listed["code"].choice is None


def test_a_column_bound_tie_stays_settled_and_lands_in_the_spec(tmp_path: Path) -> None:
    run = _discovered(tmp_path)

    after = _decide(run, tmp_path, {"code": MODEL_CODE})

    # A code-bound tie settles as an eligibility on the re-run, so Review no longer lists it.
    assert "lang" not in after
    assert _spec_roles(run)["lang"] == LANG
    assert _open_roles(run) == 0


def test_a_none_bound_tie_stays_settled_on_none(tmp_path: Path) -> None:
    run = _discovered(tmp_path)

    after = _decide(run, tmp_path, {"code": MODEL_CODE})

    assert "valid_from" not in after
    assert _spec_roles(run)["valid_from"] is None
    assert _open_roles(run) == 0


def _two_lists(root: Path) -> GraphRun:
    """Two concept lists; the model puts both in ``concepts``, so the second settles
    ``code_lists`` by code."""
    directory = root / "inputs"
    directory.mkdir(parents=True)
    for relation, extra in (("glim_a", ""), ("glim_b", ",kerp")):
        rows = [
            f"T{i:02d},Term {relation} {i},Vell says a long sentence {i}{extra and ',K'}"
            for i in range(1, ROWS + 1)
        ]
        header = f"item_code,item_label,vell{extra}"
        (directory / f"{relation}.csv").write_text("\n".join([header, *rows]) + "\n")
    answers = {
        "code": "item_code", "display": "item_label", "concept_id": "item_code",
        "name": "item_label", "section": "concepts",
    }
    client = routed_client(
        {STRUCTURE_BATCH: [choose_flat_lists]}, defaults={ROLE_MAP: _map(answers)}
    )
    descriptor = root / "glim.run.yaml"
    descriptor.write_text(DESCRIPTOR)
    outcome = graph().discover(
        directory, descriptor=descriptor, client=client, root=root / "runs", config=_config()
    )
    return GraphRun(root / "runs", outcome.run_id, client, outcome)


def _sections(run: GraphRun) -> dict[str, Ambiguity]:
    entries = presented(Ledger(run.root).run(run.run_id))
    return {
        entry.subject.split(".")[-2]: entry for entry in entries
        if entry.subject.endswith(".section")
    }


def test_a_code_settled_section_is_worked_out_again_after_a_decision(tmp_path: Path) -> None:
    run = _two_lists(tmp_path)
    before = _sections(run)
    assert _settled(before["glim_a"]) == ("concepts", "model")
    assert _settled(before["glim_b"]) == ("code_lists", CODE)

    rows = [(ROLES, before["glim_a"].subject, "code_lists")]
    run.outcome = graph().approve(
        run.run_id, approver=APPROVER, client=run.client, root=run.root, config=_config(),
        decisions=write_decisions(tmp_path / "decisions.yaml", rows),
    )

    after = _sections(run)
    assert _settled(after["glim_a"]) == ("code_lists", HUMAN)
    assert _settled(after["glim_b"]) == (None, None)


def test_a_human_decision_overrides_a_code_bound_tie(tmp_path: Path) -> None:
    run = _discovered(tmp_path)

    after = _decide(run, tmp_path, {"code": MODEL_CODE, "lang": NONE})

    assert _settled(after["lang"]) == (NONE, HUMAN)
    assert _spec_roles(run)["lang"] is None
