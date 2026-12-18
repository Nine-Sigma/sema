"""A bound edge_list_hierarchy assembles the hierarchy section in its bound form (S2 node H2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sema.binding.spec_sections import ParentColumnHierarchy, RelationRef
from sema.intake.roles.eligibility_spec_utils import BUILDERS
from sema.intake.structure.shapes import edge_list_hierarchy as template
from sema.intake.structure.shapes.base import SlotBinding

pytestmark = pytest.mark.unit

NODES = "land.nodes"
LINKS = "land.links"
REFS = {name: RelationRef(provider="staging", name=name) for name in (NODES, LINKS)}


def _built(slots: dict[str, str], *relations: str) -> object:
    binding = SlotBinding(template=template.ID, slots=slots, relations=relations)
    part = BUILDERS[template.ID](binding, SimpleNamespace(refs=REFS))  # type: ignore[arg-type]
    assert part is not None
    return part["hierarchy"]


def test_an_edge_relation_keeps_its_verified_child_and_parent_columns() -> None:
    slots = {template.CONCEPT_RELATION: NODES, template.IDENTIFIER: "id",
             template.EDGE_RELATION: LINKS, template.CHILD: "x", template.PARENT: "y"}

    assert _built(slots, NODES, LINKS) == ParentColumnHierarchy(
        parent_column="y", child_column="x", relation=REFS[LINKS]
    )


def test_a_parent_column_reads_the_concept_ids_of_the_concepts_relation() -> None:
    slots = {template.CONCEPT_RELATION: NODES, template.IDENTIFIER: "id", template.PARENT: "up"}

    assert _built(slots, NODES) == ParentColumnHierarchy(parent_column="up")
