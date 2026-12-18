"""A bound code_map assembles the mappings section from its slots (S2 node T)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sema.intake.roles.eligibility_utils import RunDescriptor
from sema.intake.run.decisions import Decision, apply_structure_decisions
from sema.intake.structure.shapes.precedence import member
from tests.unit.intake.eligibility_env import eligibility, memory_source, run_roles
from tests.unit.intake.structure.shapes.shapes_env import Source
from tests.unit.intake.structure_env import fresh_tools, run

pytestmark = pytest.mark.unit

ID = "code_map"
MAP = "cm.lib__map"
LIBRARY_SQL = (
    "CREATE SCHEMA cm",
    "CREATE TABLE cm.lib__concepts AS SELECT * FROM (VALUES (101, 'Alpha concept'),"
    " (102, 'Beta concept'), (103, 'Gamma concept'), (104, 'Delta concept'))"
    " t(concept_id, concept_name)",
    "CREATE TABLE cm.lib__map AS SELECT * FROM (VALUES ('S01', 101, 'maps to'),"
    " ('S02', 101, 'maps to'), ('S03', 102, 'maps to'), ('S04', 103, 'maps to'),"
    " ('S05', 104, 'maps to')) t(source_code, target_id, relationship)",
)
DESCRIPTOR = RunDescriptor(id="library", identity_system="lib", release="1")


@pytest.fixture
def library(tmp_path: Path) -> Iterator[Source]:
    con, source = memory_source(LIBRARY_SQL, "cm", tmp_path)
    yield source
    con.close()


def _map_member(structure: Any) -> str:
    (ambiguity,) = [a for a in structure.ambiguities if a.subject == MAP]
    (found,) = [m for m in ambiguity.members if m.startswith(f"{ID}(")]
    return str(found)


def test_the_map_relation_lists_a_code_map_member(library: Source, tmp_path: Path) -> None:
    structure = run(library, fresh_tools(library, tmp_path / "structure"))

    assert _map_member(structure).startswith(ID)


def test_a_decided_code_map_assembles_the_mappings_section(
    library: Source, tmp_path: Path
) -> None:
    structured = run(library, fresh_tools(library, tmp_path / "structure"))
    decision = Decision(stage="structure", subject=MAP, choice=_map_member(structured))
    decided = apply_structure_decisions(
        structured, [decision], library.land, fresh_tools(library, tmp_path / "decided"),
        provider=library.provider,
    )
    only_map = decided.model_copy(update={
        "bound": tuple(e for e in decided.bound if e.binding.template == ID),
        "ambiguities": (),
    })

    roles = run_roles(library, only_map, tmp_path / "roles")
    spec = eligibility().assemble_spec(DESCRIPTOR, roles)

    assert spec is not None and spec.mappings is not None
    assert spec.mappings.relation.name == MAP
    found = spec.mappings.roles
    assert (found.subject_id, found.predicate_id, found.object_id) == (
        "source_code", "relationship", "target_id",
    )
    assert [(e.section, e.template) for e in spec.shape or []] == [("mappings", ID)]
