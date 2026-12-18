"""A concept list cannot take a single-valued section another binding already fills (S1).

``concepts`` takes one binding; ``code_lists`` merges many. Once any binding fills
``concepts`` (bound so by Structure, or settled by a stated choice), every other concept
list still open on its section is a code list, settled by code whatever the binding order.
A stated choice is never overridden. Resolve asks each relation's role map over what is
still open when its turn comes, so the second list is never asked a section.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sema.intake.roles.eligibility_utils import StatedChoice
from sema.intake.resolve.output_models import role_field
from sema.intake.resolve.output_models_utils import ABSTAIN
from tests.unit.intake.resolve_roles_env import asked_columns
from tests.unit.intake.role_entries_env import (
    LOOSE,
    PLAIN,
    TERMS_SQL,
    answering,
    concept_list,
    entry,
    output_models,
    pinned,
    prompts,
    resolved,
    roles_of,
    source_of,
)

pytestmark = pytest.mark.unit

CONCEPTS, CODE_LISTS = "concepts", "code_lists"


def _scene(root: Path, sections: dict[str, str | None]) -> Iterator[tuple[Any, Any]]:
    con, source = source_of(TERMS_SQL, "cc", root)
    bindings = [concept_list(relation, section) for relation, section in sections.items()]
    yield source, pinned(source, bindings, root / "pinned")
    con.close()


@pytest.fixture
def unsectioned(tmp_path: Path) -> Iterator[tuple[Any, Any]]:
    yield from _scene(tmp_path, {LOOSE: None, PLAIN: None})


def _stated(choice: str, source: str = "model") -> StatedChoice:
    return StatedChoice(choice=choice, source=source, confidence=0.8)  # type: ignore[arg-type]


def _section(roles: Any, relation: str) -> tuple[Any, Any, Any]:
    listed = entry(roles, f"{relation}.section")
    (bound,) = [e for e in roles.structure.bound if relation in e.binding.relations]
    return listed.choice, listed.source, bound.binding.section


@pytest.mark.parametrize(("stated", "other"), [(LOOSE, PLAIN), (PLAIN, LOOSE)])
def test_a_list_left_open_beside_settled_concepts_is_a_code_list(
    unsectioned: tuple[Any, Any], tmp_path: Path, stated: str, other: str
) -> None:
    source, structure = unsectioned
    choices = {f"{stated}.section": _stated(CONCEPTS)}

    roles = roles_of(source, structure, tmp_path / "roles", choices=choices)

    assert _section(roles, stated) == (CONCEPTS, "model", CONCEPTS)
    choice, by, section = _section(roles, other)
    assert (choice, by) == (CODE_LISTS, "code")
    assert str(section).startswith(f"{CODE_LISTS}.")


def test_a_list_beside_a_binding_structure_put_in_concepts_is_a_code_list(
    tmp_path: Path,
) -> None:
    for source, structure in _scene(tmp_path, {LOOSE: CONCEPTS, PLAIN: None}):
        roles = roles_of(source, structure, tmp_path / "roles")
        choice, by, section = _section(roles, PLAIN)
        assert (choice, by) == (CODE_LISTS, "code")
        assert str(section).startswith(f"{CODE_LISTS}.")


@pytest.mark.parametrize("plain", [_stated(CONCEPTS), _stated("none", "human")])
def test_a_stated_section_is_never_overridden(
    unsectioned: tuple[Any, Any], tmp_path: Path, plain: StatedChoice
) -> None:
    source, structure = unsectioned
    choices = {f"{LOOSE}.section": _stated(CONCEPTS), f"{PLAIN}.section": plain}

    roles = roles_of(source, structure, tmp_path / "roles", choices=choices)

    choice, by, _ = _section(roles, PLAIN)
    assert by == plain.source
    assert choice == (CONCEPTS if plain.choice == CONCEPTS else None)


def test_no_list_settles_while_no_binding_fills_concepts(
    unsectioned: tuple[Any, Any], tmp_path: Path
) -> None:
    source, structure = unsectioned
    choices = {f"{LOOSE}.section": _stated(CODE_LISTS)}

    roles = roles_of(source, structure, tmp_path / "roles", choices=choices)

    assert _section(roles, PLAIN) == (None, None, None)


def _concepts_or_abstain(field: str, members: tuple[str, ...]) -> str:
    return CONCEPTS if set(members) == {CONCEPTS, CODE_LISTS} else ABSTAIN


def test_the_second_list_is_never_asked_a_section_once_the_first_takes_concepts(
    unsectioned: tuple[Any, Any], tmp_path: Path
) -> None:
    source, structure = unsectioned
    roles = roles_of(source, structure, tmp_path / "roles")
    client = answering(_concepts_or_abstain)

    result, _ = resolved(source, structure, roles, client, tmp_path)

    sectioned = [
        prompt for model, prompt in zip(output_models(client), prompts(client), strict=True)
        if role_field("section") in model.model_fields
    ]
    assert sectioned and all("quax" in asked_columns(p) for p in sectioned)
    assert _section(result, LOOSE) == (CONCEPTS, "model", CONCEPTS)
    choice, by, section = _section(result, PLAIN)
    assert (choice, by) == (CODE_LISTS, "code")
    assert str(section).startswith(f"{CODE_LISTS}.")
