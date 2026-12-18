"""code_map: source codes paired with the ids of another relation under one predicate."""

from __future__ import annotations

import pytest

from tests.unit.intake.structure.shapes.shapes_env import (
    Memory,
    Source,
    binding,
    candidates,
    over,
    verify,
)

pytestmark = pytest.mark.unit

ID = "code_map"
CONCEPTS_SQL = (
    "CREATE TABLE cm.lib__concepts AS SELECT * FROM (VALUES (101, 'Alpha concept'),"
    " (102, 'Beta concept'), (103, 'Gamma concept'), (104, 'Delta concept'))"
    " t(concept_id, concept_name)"
)
MAP_SQL = (
    "CREATE TABLE cm.lib__map AS SELECT * FROM (VALUES ('S01', 101, 'maps to'),"
    " ('S02', 101, 'maps to'), ('S03', 102, 'maps to'), ('S04', 103, 'maps to'),"
    " ('S05', 104, 'maps to')) t(source_code, target_id, relationship)"
)


@pytest.fixture
def library(memory: Memory) -> Source:
    return memory("cm", CONCEPTS_SQL, MAP_SQL)


def test_a_map_relation_binds_source_target_and_predicate(library: Source) -> None:
    relation = library.ref("lib__map")

    found = candidates(ID, library.profiles(), library)

    (only,) = found
    assert only.relations == (relation,)
    assert only.slots == {
        "relation": relation,
        "subject": "source_code",
        "object": "target_id",
        "predicate": "relationship",
        "target_relation": library.ref("lib__concepts"),
        "target_id": "concept_id",
    }
    assert only.evidence["resolve_rate"] == 1.0
    assert library.value_bearing() == []


def test_the_map_binding_verifies(library: Source) -> None:
    group = library.profiles()
    (found,) = candidates(ID, group, library)

    assert verify(ID, found, group, library).status == "pass"


def test_swapped_subject_and_object_fail_verify(library: Source) -> None:
    relation = library.ref("lib__map")
    forced = binding(
        ID, (relation,), relation=relation, subject="target_id", object="source_code",
        predicate="relationship", target_relation=library.ref("lib__concepts"),
        target_id="concept_id",
    )

    verdict = verify(ID, forced, library.profiles(), library)

    assert verdict.status == "fail"


def test_a_subject_resolving_into_the_same_ids_is_no_map(memory: Memory) -> None:
    source = memory(
        "cm",
        CONCEPTS_SQL,
        "CREATE TABLE cm.lib__pairs AS SELECT * FROM (VALUES (101, 102, 'is a'),"
        " (103, 101, 'is a'), (104, 102, 'is a')) t(child_id, parent_id, relationship)",
    )

    assert over(candidates(ID, source.profiles(), source), source.ref("lib__pairs")) == []


def test_a_relation_without_a_constant_predicate_is_no_map(memory: Memory) -> None:
    source = memory(
        "cm",
        CONCEPTS_SQL,
        "CREATE TABLE cm.lib__map AS SELECT * FROM (VALUES ('S01', 101), ('S02', 102),"
        " ('S03', 103)) t(source_code, target_id)",
    )

    assert candidates(ID, source.profiles(), source) == []


def test_beside_a_code_list_both_directions_are_listed(memory: Memory) -> None:
    source = memory(
        "cm",
        CONCEPTS_SQL,
        MAP_SQL,
        "CREATE TABLE cm.lib__codes AS SELECT * FROM (VALUES ('S01', 'First'),"
        " ('S02', 'Second'), ('S03', 'Third'), ('S04', 'Fourth'), ('S05', 'Fifth'))"
        " t(code, label)",
    )

    found = candidates(ID, source.profiles(), source)

    readings = {(b.slots["subject"], b.slots["target_relation"]) for b in found}
    assert readings == {
        ("source_code", source.ref("lib__concepts")),
        ("target_id", source.ref("lib__codes")),
    }
