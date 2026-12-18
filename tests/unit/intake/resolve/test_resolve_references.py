"""Per-property reference entries settled by a mocked model: one call per relation.

A dictionary property whose text names two code lists leaves its ``domain`` entry open
with both lists and ``none`` as members. After the column roles, each relation with open
reference entries is one call whose output model is ``ReferenceChoice_v2``: one enum field
per open entry over that entry's own members, each followed by its own ``<field>_reason``
field, at most 32 entries a call. The model states no confidence, so a choice takes the
model source's ordinal value. A reference choice is never inherited through signature
memory. Resolve asks in Roles' order: the entity models' role maps, then the reference
asks, then every other role map, so a code list a reference settles is never asked as a
concept list first and no section a reference reopens is left unasked.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.intake.calls.ledger_utils import prompt_hash
from sema.intake.resolve.output_models import REFERENCE_CHOICE, reason_field, references_model
from sema.intake.resolve.output_models_utils import ABSTAIN
from sema.intake.roles.eligibility_utils import SOURCE_CONFIDENCE
from tests.unit.intake.model_calls_env import MODEL, WiredRun, wired_run
from tests.unit.intake.resolve_roles_env import (
    CONFIDENCE,
    DICTIONARY,
    REASON,
    REFERENCE_TABLES,
    SLANT,
    Synthetic,
    answering,
    distinct,
    enum_of,
    lines_with,
    output_models,
    prompts,
    reference_fields,
    relation,
    run_roles,
)
from tests.unit.intake.structure_env import fresh_tools

pytestmark = pytest.mark.unit

PROMPT_VERSION = "# prompt: roles v2"
REASON_RULE = (
    "- Each `<field>_reason` field is not a role and names no column: fill it with the reason"
    " for\n  that field's answer.\n"
)
MODEL_ORDINAL = SOURCE_CONFIDENCE["model"]
BATCH_LIMIT = 32
DOMAIN = "domain"
SUBJECT = f"{relation(DICTIONARY)}.{DOMAIN}.{SLANT}"


def resolve() -> Any:
    return importlib.import_module("sema.intake.resolve.resolve")


@pytest.fixture(scope="module")
def references(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Synthetic]:
    root = tmp_path_factory.mktemp("resolve_references")
    built = Synthetic(REFERENCE_TABLES, root, dictionaries=frozenset({DICTIONARY}))
    yield built
    built.close()


def _resolved(built: Synthetic, client: MagicMock, root: Path) -> tuple[Any, WiredRun]:
    wired = wired_run(root / "calls", client)
    tools = fresh_tools(
        built.source, root / "ledger" / "resolve", stage="roles", structure=built.structure
    )
    result = resolve().resolve_roles(
        built.roles, built.structure, built.source.land, tools, wired.calls,
        provider=built.source.provider,
    )
    return result, wired


def _reference_calls(client: MagicMock) -> list[tuple[str, Any]]:
    sent = zip(prompts(client), output_models(client), strict=True)
    return [(prompt, model) for prompt, model in sent if model.__name__ == REFERENCE_CHOICE]


def _domain(result: Any) -> Any:
    (found,) = [
        e for e in result.eligibilities
        if e.relation == relation(DICTIONARY) and e.role == DOMAIN and e.subject == SLANT
    ]
    return found


def _entry(result: Any) -> Any:
    (found,) = [a for a in result.ambiguities if a.subject == SUBJECT]
    return found


def test_the_open_domain_entry_starts_open_with_both_lists(references: Synthetic) -> None:
    opened = _entry(references.roles)

    assert opened.choice is None
    assert set(opened.members) == {"ribs", "fens", "none"}


def test_open_domain_entry_is_settled_by_one_reference_call(
    references: Synthetic, tmp_path: Path
) -> None:
    client = answering(distinct(), reference=lambda members: "fens")

    result, wired = _resolved(references, client, tmp_path)

    ((prompt, model),) = _reference_calls(client)
    (field,) = reference_fields(model)
    assert set(enum_of(model, field)) == {"ribs", "fens", "none"}
    assert ABSTAIN in model.model_json_schema()["properties"][field]["enum"]
    assert set(model.model_fields) == {field, reason_field(field)}
    assert model.__name__ == "ReferenceChoice_v2"
    assert prompt.splitlines()[0] == PROMPT_VERSION
    assert REASON_RULE in prompt and "confidences" not in prompt
    assert lines_with(prompt, SLANT, DOMAIN)
    assert lines_with(prompt, "Coded by the ribs list or by the fens list")
    chosen = _entry(result)
    assert (chosen.choice, chosen.source, chosen.confidence) == ("fens", "model", MODEL_ORDINAL)
    assert chosen.reason == REASON
    assert chosen.call_key == prompt_hash(MODEL, prompt, REFERENCE_CHOICE)
    assert f"{chosen.call_key}.json" in wired.call_files()
    settled = _domain(result)
    assert (settled.choice, settled.source, settled.confidence) == (
        "fens", "model", MODEL_ORDINAL,
    )


def _unsectioned(binding: Any) -> Any:
    return binding.model_copy(update={"section": None})


@pytest.fixture
def unsectioned(tmp_path: Path) -> Iterator[Synthetic]:
    """``ribs`` and ``fens`` as concept lists with no section and distinct signatures."""
    rows = [(f"F{i:02d}", f"Fen {i}", f"Fen note {i}") for i in range(1, 21)]
    fens = (("code", "label", "note"), rows)
    built = Synthetic(
        {**REFERENCE_TABLES, "fens": fens}, tmp_path, dictionaries=frozenset({DICTIONARY})
    )
    bound = tuple(
        entry if entry.binding.template != "concept_list"
        else entry.model_copy(update={"binding": _unsectioned(entry.binding)})
        for entry in built.structure.bound
    )
    built.structure = built.structure.model_copy(update={"bound": bound})
    built.roles = run_roles(built.source, built.structure, tmp_path / "ledger" / "unsectioned")
    yield built
    built.close()


def test_references_are_asked_before_the_code_lists_they_name(
    unsectioned: Synthetic, tmp_path: Path
) -> None:
    client = answering(distinct(), reference=lambda members: "fens")

    result, _ = _resolved(unsectioned, client, tmp_path)

    names = [model.__name__ for model in output_models(client)]
    assert names.index(REFERENCE_CHOICE) == 0, names
    silent = [
        entry.subject for entry in result.ambiguities
        if entry.choice is None and entry.source is None and not entry.reason
    ]
    assert silent == []


def test_a_reference_call_holds_at_most_32_entries() -> None:
    entries = [[f"t_{index}", "u"] for index in range(BATCH_LIMIT)]

    assert len(references_model(entries).model_fields) == 2 * BATCH_LIMIT
    with pytest.raises(ValueError, match="batch limit"):
        references_model([*entries, ["t_extra", "u"]])


def test_abstained_reference_stays_open_with_the_reason(
    references: Synthetic, tmp_path: Path
) -> None:
    client = answering(distinct(), reference=lambda members: ABSTAIN)

    result, _ = _resolved(references, client, tmp_path)

    assert len(_reference_calls(client)) == 1
    left = _entry(result)
    assert (left.choice, left.source, left.call_key) == (None, None, None)
    assert left.reason == REASON
    assert _domain(result).choice is None
