"""concept_with_values_denormalized: one relation grouped by a column, codes unique per group.

A non-null key that repeats, in at least two groups, is a gate: a unique key makes every
group one row and every per-group test vacuous (S5 decision 28). A group ratio above the
floor is the finding ``group_by_ratio`` on the binding (S5 decisions 3, 18).
"""

from __future__ import annotations

from collections.abc import Sequence

from sema.binding.spec_sections import ConceptsSpec
from sema.intake.land.profile import ProfileTools
from sema.intake.land.profile_utils import ColumnProfile
from sema.intake.structure.shapes.base import RelationProfile, Slot, SlotBinding
from sema.intake.structure.shapes.base_utils import (
    failure,
    finding,
    section_of,
    slot_columns,
    slot_relations,
    verdict,
)
from sema.intake.verify.base import Failure, Finding, FloorValue, Verdict, classed

ID = "concept_with_values_denormalized"
SECTION = section_of(ConceptsSpec)
RELATION, GROUP_BY = "relation", "group_by"
SLOTS = (Slot(RELATION, "relation"), Slot(GROUP_BY, "column"))
# Measured: syn-library data_element.data_element_id holds 4 distinct values over 9 rows
# (0.444); every other syn and A2 id column is 1.0.
DENORMALIZED_GROUP_RATIO_FLOOR = 0.5
MIN_GROUPS = 2
FLOORS: dict[str, FloorValue] = {
    "DENORMALIZED_GROUP_RATIO_FLOOR": DENORMALIZED_GROUP_RATIO_FLOOR,
    "MIN_GROUPS": MIN_GROUPS,
}
GATES = frozenset({"MIN_GROUPS"})
FINDINGS = frozenset({"DENORMALIZED_GROUP_RATIO_FLOOR"})
CLASSES = classed(GATES, FINDINGS)
GROUP_BY_RATIO = "group_by_ratio"


def candidates(group: Sequence[RelationProfile], tools: ProfileTools) -> list[SlotBinding]:
    found = []
    for profile in group:
        for column in profile.columns:
            if not _failures(profile, column, tools):
                found.append(_binding(profile, column))
    return found


def verify(
    binding: SlotBinding, group: Sequence[RelationProfile], tools: ProfileTools
) -> Verdict:
    found, failures = slot_relations(group, binding, (RELATION,))
    findings: list[Finding] = []
    for profile in found:
        columns, missing = slot_columns(profile, binding, (GROUP_BY,))
        failures += missing + [f for c in columns for f in _failures(profile, c, tools)]
        findings += [f for column in columns for f in _findings(profile, column)]
    return verdict(failures, FLOORS, CLASSES, findings)


def _failures(
    profile: RelationProfile, group_by: ColumnProfile, tools: ProfileTools
) -> list[Failure]:
    relation = profile.ref.name
    if profile.row_count == 0 or group_by.null_rate > 0.0:
        return [failure("group_by_non_null", relation, group_by.name)]
    if group_by.distinct_count < MIN_GROUPS:
        return [failure("group_by_groups", relation, group_by.name, groups=MIN_GROUPS)]
    if group_by.is_unique:
        return [failure("group_by_repeats", relation, group_by.name)]
    codes = [c for c in profile.columns if _unique_per_group(profile, group_by, c, tools)]
    if not codes:
        return [failure("code_unique_per_group", relation, group_by.name)]
    if not _is_entity(profile, group_by, codes, tools):
        return [failure("group_is_entity", relation, group_by.name)]
    return []


def _findings(profile: RelationProfile, group_by: ColumnProfile) -> list[Finding]:
    ratio = group_by.distinct_ratio
    if ratio <= DENORMALIZED_GROUP_RATIO_FLOOR:
        return []
    return [finding(GROUP_BY_RATIO, profile.ref.name, group_by.name, ratio)]


def _is_entity(
    profile: RelationProfile,
    group_by: ColumnProfile,
    codes: Sequence[ColumnProfile],
    tools: ProfileTools,
) -> bool:
    """A group scopes its codes (a weak key) or carries an attribute of its own."""
    if any(not code.is_unique for code in codes):
        return True
    return any(
        determines(profile, group_by.name, column.name, tools)
        for column in profile.columns
        if column.name != group_by.name and column.distinct_count > 1
    )


def determines(profile: RelationProfile, group_by: str, column: str, tools: ProfileTools) -> bool:
    """``group_by`` functionally determines ``column`` over the rows where it is non-null."""
    keys, values = profile.column(group_by), profile.column(column)
    if keys and values and keys.null_rate == 0 and values.distinct_count > keys.distinct_count:
        return False
    ref = profile.ref
    present = f"{tools.provider.quote(ref, column)} IS NOT NULL"
    groups = tools.count_distinct(ref, [group_by], where=present)
    return tools.count_distinct(ref, [group_by, column]) == groups


def _unique_per_group(
    profile: RelationProfile, group_by: ColumnProfile, code: ColumnProfile, tools: ProfileTools
) -> bool:
    if code.name == group_by.name or code.null_rate > 0.0:
        return False
    if code.is_unique:
        return True
    if group_by.distinct_count * code.distinct_count < profile.row_count:
        return False
    return tools.count_distinct(profile.ref, [group_by.name, code.name]) == profile.row_count


def _binding(profile: RelationProfile, group_by: ColumnProfile) -> SlotBinding:
    ref_name = profile.ref.name
    return SlotBinding(
        template=ID,
        slots={RELATION: ref_name, GROUP_BY: group_by.name},
        evidence={"groups": float(group_by.distinct_count)},
        relations=(ref_name,),
        findings=tuple(_findings(profile, group_by)),
    )
