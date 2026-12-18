"""code_map: a relation pairing source codes with the ids of another relation.

Two columns vary and one holds a single value, the predicate. The object column resolves
into an id column of another relation in the group at the join floor; the subject column
does not, which tells a map from an edge list. The binding spans the map relation only,
so the target relation keeps its own binding. It declares no slots, so no layout proposal
offers it; a decision or the Structure resolver chooses it among the candidates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import permutations

from sema.binding.spec_sections import MappingRoles, MappingsSpec, RelationRef
from sema.intake.land.profile import ProfileTools
from sema.intake.land.profile_utils import ColumnProfile, ValueSample
from sema.intake.structure.shapes.base import (
    JOIN_RESOLVE_FLOOR,
    RelationProfile,
    SlotBinding,
    is_id,
)
from sema.intake.structure.shapes.base_utils import (
    ID_FLOOR,
    JOIN_FLOOR,
    failure,
    may_resolve,
    section_of,
    slot_columns,
    slot_relations,
    verdict,
)
from sema.intake.verify.base import Failure, FloorValue, Verdict, classed

ID = "code_map"
SECTION = section_of(MappingsSpec)
FLOORS: dict[str, FloorValue] = {**JOIN_FLOOR, **ID_FLOOR}
CLASSES = classed(frozenset({"JOIN_RESOLVE_FLOOR"}), frozenset({"ID_DISTINCT_RATIO_FLOOR"}))


def candidates(group: Sequence[RelationProfile], tools: ProfileTools) -> list[SlotBinding]:
    found = []
    for mapped in group:
        split = _split(mapped)
        if split is None:
            continue
        bindings = [
            binding
            for target in (p for p in group if p.ref.name != mapped.ref.name)
            for key in (c for c in target.columns if is_id(target, c))
            for binding in _bindings(mapped, split, target, key, tools)
        ]
        found += _with_predicate(bindings, mapped, split[1], tools)
    return found


def verify(
    binding: SlotBinding, group: Sequence[RelationProfile], tools: ProfileTools
) -> Verdict:
    found, failures = slot_relations(group, binding, ("relation", "target_relation"))
    if failures:
        return verdict(failures, FLOORS, CLASSES)
    mapped, target = found
    columns, failures = slot_columns(mapped, binding, ("subject", "object", "predicate"))
    keys, missing = slot_columns(target, binding, ("target_id",))
    if failures or missing:
        return verdict(failures + missing, FLOORS, CLASSES)
    subject, obj, predicate = columns
    key = keys[0]
    split = _split(mapped)
    pair = {subject.name, obj.name}
    if split is None or split[1] is not predicate or pair != {c.name for c in split[0]}:
        failures.append(failure("map_columns", mapped.ref.name, predicate=predicate.name))
    if not is_id(target, key):
        failures.append(failure("id_is_unique", target.ref.name, key.name))
    resolved = _resolve_rate(mapped, obj, target, key, tools)
    if resolved < JOIN_RESOLVE_FLOOR:
        failures.append(failure("join_resolves", mapped.ref.name, obj.name, resolve=resolved))
    unresolved = _resolve_rate(mapped, subject, target, key, tools)
    if unresolved >= JOIN_RESOLVE_FLOOR:
        failures.append(
            failure("subject_unresolved", mapped.ref.name, subject.name, resolve=unresolved)
        )
    return verdict(failures, FLOORS, CLASSES)


def assembled(binding: SlotBinding, refs: Mapping[str, RelationRef]) -> dict[str, MappingsSpec]:
    """The mappings section, every role read from the binding's slots."""
    slots = binding.slots
    roles = MappingRoles(
        subject_id=slots["subject"], predicate_id=slots["predicate"], object_id=slots["object"]
    )
    relation, predicate = refs[slots["relation"]], binding.evidence.get("predicate_value")
    if predicate is None:
        return {SECTION: MappingsSpec(relation=relation, roles=roles)}
    exact = [str(predicate)]
    return {SECTION: MappingsSpec(relation=relation, roles=roles, exact_predicates=exact)}


def _with_predicate(
    bindings: list[SlotBinding], mapped: RelationProfile, predicate: ColumnProfile,
    tools: ProfileTools,
) -> list[SlotBinding]:
    """Each binding with the predicate column's one value, read from the data: the map's exact
    predicate. A policy that withholds values leaves the bindings without it, and asks for no
    values: the check comes before the read."""
    if not bindings or not tools.values_approved(mapped.ref, predicate.name):
        return bindings
    sample = tools.sample_values(mapped.ref, predicate.name, 1)
    if not isinstance(sample, ValueSample) or not sample.values:
        return bindings
    value = str(sample.values[0])
    return [b.model_copy(update={"evidence": {**b.evidence, "predicate_value": value}})
            for b in bindings]


def _split(profile: RelationProfile) -> tuple[list[ColumnProfile], ColumnProfile] | None:
    """The two varying columns and the one-valued predicate, when that is every column."""
    varying = [c for c in profile.columns if not c.is_constant]
    constant = [c for c in profile.columns if c.is_constant and c.null_rate == 0.0]
    if profile.row_count == 0 or len(varying) != 2 or len(constant) != 1:
        return None
    if len(profile.columns) != len(varying) + 1:
        return None
    return varying, constant[0]


def _bindings(
    mapped: RelationProfile,
    split: tuple[list[ColumnProfile], ColumnProfile],
    target: RelationProfile,
    key: ColumnProfile,
    tools: ProfileTools,
) -> list[SlotBinding]:
    varying, predicate = split
    rates = {c.name: _resolve_rate(mapped, c, target, key, tools) for c in varying}
    found = []
    for subject, obj in permutations(varying, 2):
        if rates[obj.name] >= JOIN_RESOLVE_FLOOR > rates[subject.name]:
            slots = {
                "relation": mapped.ref.name,
                "subject": subject.name,
                "object": obj.name,
                "predicate": predicate.name,
                "target_relation": target.ref.name,
                "target_id": key.name,
            }
            evidence: dict[str, float | str] = {"resolve_rate": rates[obj.name]}
            found.append(SlotBinding(
                template=ID, slots=slots, evidence=evidence, relations=(mapped.ref.name,)
            ))
    return found


def _resolve_rate(
    mapped: RelationProfile,
    column: ColumnProfile,
    target: RelationProfile,
    key: ColumnProfile,
    tools: ProfileTools,
) -> float:
    if not may_resolve(column, key):
        return 0.0
    return tools.check_join(mapped.ref, column.name, target.ref, key.name).resolve_a_to_b
