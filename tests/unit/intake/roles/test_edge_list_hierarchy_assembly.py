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


def test_the_assembled_edge_form_imports_child_to_parent_pairs() -> None:
    from sema.binding.importer import import_concept_source
    from tests.unit.binding.fixtures.concept_library_v2 import (
        build_library_v2,
        provider_v2,
        spec_v2,
    )

    levels = RelationRef(provider="warehouse", name="land.levels")
    binding = SlotBinding(template=template.ID, relations=("land.level_concepts", levels.name), slots={
        template.CONCEPT_RELATION: "land.level_concepts", template.IDENTIFIER: "code",
        template.EDGE_RELATION: levels.name, template.CHILD: "l2", template.PARENT: "l1",
    })
    (hierarchy,) = template.assembled(binding, {levels.name: levels}).values()
    concepts = {"relation": "land.level_concepts", "group_by": "code",
                "roles": {"concept_id": "code", "name": "label"}}
    spec = spec_v2(concepts=concepts, hierarchy=hierarchy.model_dump(mode="json"))
    con = build_library_v2()
    try:
        imported = import_concept_source(spec, provider_v2(con), dataset_map={})
    finally:
        con.close()

    pairs = {(r["from"]["id"], r["to"]["id"]) for r in imported.manifest["relationships"]}
    assert pairs == {("B", "A"), ("C", "A")}
