"""A bound code_map assembles the mappings section from its slots (S2 node T)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sema.intake.land.profile import EvidencePolicy, ProfileTools
from sema.intake.roles.eligibility_utils import RunDescriptor
from sema.intake.run.decisions import Decision, apply_structure_decisions
from sema.intake.structure.shapes.base import SlotBinding
from sema.intake.structure.structure import BoundEntry
from sema.intake.verify.roles import verify_roles
from tests.unit.intake.eligibility_env import eligibility, memory_source, run_roles
from tests.unit.intake.structure.shapes.shapes_env import Source
from tests.unit.intake.structure_env import fresh_tools, run

pytestmark = pytest.mark.unit

ID = "code_map"
MAP = "cm.lib__map"
CODES = "cm.lib__codes"
LIBRARY_SQL = (
    "CREATE SCHEMA cm",
    "CREATE TABLE cm.lib__concepts AS SELECT * FROM (VALUES (101, 'Alpha concept'),"
    " (102, 'Beta concept'), (103, 'Gamma concept'), (104, 'Delta concept'))"
    " t(concept_id, concept_name)",
    "CREATE TABLE cm.lib__codes AS SELECT * FROM (VALUES ('S01', 'First source code'),"
    " ('S02', 'Second source code'), ('S03', 'Third source code'),"
    " ('S04', 'Fourth source code'), ('S05', 'Fifth source code')) t(code, label)",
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
    (found,) = [
        m for m in ambiguity.members
        if m.startswith(f"{ID}(") and "target_relation=cm.lib__concepts" in m
    ]
    return str(found)


def _map_entries(structure: Any) -> tuple[Any, ...]:
    return tuple(e for e in structure.bound if e.binding.template == ID)


def _code_list_entry() -> BoundEntry:
    """The code list bound as a concept_list with its section stated."""
    binding = SlotBinding(
        template="concept_list", section="code_lists.Source_Codes",
        slots={"relation": CODES}, relations=(CODES,),
    )
    return BoundEntry(binding=binding, source="human")


def test_the_map_relation_lists_a_code_map_member(library: Source, tmp_path: Path) -> None:
    structure = run(library, fresh_tools(library, tmp_path / "structure"))

    assert _map_member(structure).startswith(ID)


def _reading(tools: ProfileTools, tier: str) -> ProfileTools:
    """The same tools under the evidence tier `tier`."""
    return ProfileTools(tools.provider, EvidencePolicy(tier=tier), tools.ledger,
                        stage=tools.stage, land=tools.land)


def _assembled(library: Source, tmp_path: Path, tier: str) -> tuple[Any, Any, ProfileTools]:
    """The roles and spec of a decided code_map, its decision taken under `tier`."""
    structured = run(library, fresh_tools(library, tmp_path / "structure"))
    decision = Decision(stage="structure", subject=MAP, choice=_map_member(structured))
    tools = _reading(fresh_tools(library, tmp_path / "decided"), tier)
    decided = apply_structure_decisions(
        structured, [decision], library.land, tools, provider=library.provider,
    )
    kept = decided.model_copy(update={
        "bound": (*_map_entries(decided), _code_list_entry()),
        "ambiguities": (),
    })
    roles = run_roles(library, kept, tmp_path / "roles")
    return roles, eligibility().assemble_spec(DESCRIPTOR, roles), tools


def test_a_decided_code_map_assembles_the_mappings_section(
    library: Source, tmp_path: Path
) -> None:
    roles, spec, _ = _assembled(library, tmp_path, "full")

    assert spec is not None and spec.mappings is not None
    assert spec.mappings.relation.name == MAP
    found = spec.mappings.roles
    assert (found.subject_id, found.predicate_id, found.object_id) == (
        "source_code", "relationship", "target_id",
    )
    assert spec.mappings.exact_predicates == ["maps to"]
    assert ("mappings", ID) in [(e.section, e.template) for e in spec.shape or []]
    verdict = verify_roles(roles, fresh_tools(library, tmp_path / "verify"), spec=spec)
    assert verdict.failures == ()


def test_the_read_predicate_is_the_one_the_import_reads(library: Source, tmp_path: Path) -> None:
    from sema.binding.importer import import_concept_source

    _, spec, _ = _assembled(library, tmp_path, "full")
    mappings = import_concept_source(spec, library.tools.provider, dataset_map={}).authored.mappings

    assert mappings
    assert {m.predicate_id for m in mappings} == set(spec.mappings.exact_predicates)


def test_a_policy_that_withholds_values_reads_none_and_asks_for_none(
    library: Source, tmp_path: Path
) -> None:
    _, spec, tools = _assembled(library, tmp_path, "metadata_only")

    assert spec is not None and spec.mappings is not None
    assert spec.mappings.exact_predicates == ["skos:exactMatch"]
    assert [r for r in tools.value_requests if r.relation == MAP] == []
