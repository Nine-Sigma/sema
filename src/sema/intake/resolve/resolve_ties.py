"""Open roles settled after the asks: data evidence first, then one member ask.

An optional role (its members include ``none``) that the asks left open with ranked answers,
because two asks disagreed or a check dropped the choice, is settled here. Each ranked column
is re-proved with the role checks, and a status column must also read as status values.
Exactly one proved column binds with ``source: code``; two or more go to one member ask per
relation over the proved columns and ``none``, shaped as a reference ask, and a column it
names is re-proved before it stands. Every other entry binds ``none`` with its reason.

A required role the two asks split between two named columns goes, after the optional
ask, to its own member ask over those of the two that pass its checks, and ``none``. It
settles only to a column the ask names (under agreement, both orders) that is re-proved
with every other settled choice; a ``none`` answer, a split, a failed call or a failed
proof leaves it open and says which. A lexicon or code binding is never touched.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from sema.intake.resolve.output_models import reference_field
from sema.intake.resolve.output_models_utils import NONE
from sema.intake.resolve.resolve_answer_utils import RolesRun
from sema.intake.resolve.resolve_roles_utils import (
    OpenRole,
    RoleAsk,
    open_sections,
    ranked_first,
)
from sema.intake.roles import lexicon
from sema.intake.roles.eligibility_text_utils import SECTION_SUBJECT, STAGE
from sema.intake.roles.eligibility_utils import (
    SOURCE_CONFIDENCE,
    RoleEligibility,
    StatedChoice,
    scope_of,
    subject_of,
)
from sema.intake.verify.base import Ambiguity, Failure

Verify = Callable[
    [RolesRun, RoleAsk, Mapping[str, StatedChoice]],
    tuple[tuple[Failure, ...], dict[str, tuple[str, ...]]],
]
Settle = Callable[[RoleAsk], None]


@dataclass(frozen=True)
class _Open:
    entry: Ambiguity
    role: RoleEligibility
    ranked: tuple[str, ...]


def settle_ties(run: RolesRun, settle: Settle, verify: Verify) -> list[Ambiguity]:
    """Settle every open optional role; returns the entries code bound, which Roles no
    longer lists, and those a failed member ask leaves open. ``settle`` makes one member
    ask; ``verify`` is the role-check verifier."""
    bound: list[Ambiguity] = []
    tied: dict[str, list[tuple[_Open, tuple[str, ...]]]] = {}
    for found in _open_optional(run):
        proved = tuple(c for c in found.ranked if _proved(run, found, c, verify))
        if len(proved) == 1:
            reason = "code: the only ranked column that passes its role's checks"
            bound.append(_bind(run, found, proved[0], reason))
        elif proved:
            tied.setdefault(found.role.relation, []).append((found, proved))
        else:
            reason = "none: no ranked column passes its role's checks"
            bound.append(_bind(run, found, NONE, reason))
    for relation, entries in tied.items():
        bound += _member_ask(run, relation, entries, settle, verify)
    return bound + _required_ties(run, settle, verify)


def with_ties(entries: Sequence[Ambiguity], bound: Sequence[Ambiguity]) -> list[Ambiguity]:
    """``entries`` with each code-bound tie in place of its listed entry, or added."""
    by_subject = {entry.subject: entry for entry in bound}
    listed = [by_subject.pop(entry.subject, entry) for entry in entries]
    return [*listed, *by_subject.values()]


def _opened(run: RolesRun) -> list[tuple[Ambiguity, RoleEligibility]]:
    """Open column roles and open sections; a section is a required choice like a role."""
    current = run.roles()
    roles = {subject_of(e): e for e in current.eligibilities if e.subject is None}
    roles |= open_sections(current)
    return [
        (entry, roles[entry.subject])
        for entry in current.ambiguities
        if entry.stage == STAGE and entry.choice is None and entry.source is None
        and entry.subject in roles and entry.subject in run.ranked
    ]


def _open_optional(run: RolesRun) -> list[_Open]:
    """A column an open required role ranks stays that role's, so no optional role takes it."""
    opened = _opened(run)
    held = {
        (role.relation, column)
        for entry, role in opened
        if NONE not in entry.members and role.role != SECTION_SUBJECT
        for column in run.ranked[entry.subject]
    }
    return [
        _Open(entry, role, tuple(
            c for c in run.ranked[entry.subject]
            if c != NONE and c in entry.members and (role.relation, c) not in held
        ))
        for entry, role in opened
        if NONE in entry.members and entry.subject not in run.contested
    ]


def _proved(run: RolesRun, found: _Open, column: str, verify: Verify) -> bool:
    stated = {found.entry.subject: _code(column)}
    failures, _ = verify(run, RoleAsk(found.role.relation, (), False), stated)
    if failures:
        return False
    if found.role.role != lexicon.STATUS_ROLE:
        return True
    return scope_of(found.role.relation, found.role.section) in run.roles(stated).statuses


def _code(choice: str) -> StatedChoice:
    return StatedChoice(choice=choice, source="code", confidence=SOURCE_CONFIDENCE["code"])


def _bind(run: RolesRun, found: _Open, choice: str, reason: str) -> Ambiguity:
    """A ``none`` binding is a default, not evidence, so it carries confidence 0.0."""
    stated = _code(choice)
    if choice == NONE:
        stated = stated.model_copy(update={"confidence": 0.0})
    run.accepted[found.entry.subject] = stated
    members = ranked_first(found.entry.members, run.ranked.get(found.entry.subject, ()))
    update = dict(
        choice=choice, source=stated.source, confidence=stated.confidence,
        reason=reason, members=members,
    )
    return found.entry.model_copy(update=update)


def _member_ask(
    run: RolesRun,
    relation: str,
    entries: Sequence[tuple[_Open, tuple[str, ...]]],
    settle: Settle,
    verify: Verify,
) -> list[Ambiguity]:
    """One reference-shaped ask over each entry's proved columns and ``none``; an entry
    the ask leaves open, or whose named column fails its checks, binds ``none``. A failed
    or refused ask is no evidence for ``none``, so its entries stay open."""
    run.failed.difference_update(found.entry.subject for found, _ in entries)
    settle(_tie_ask(relation, entries))
    bound = []
    for found, _ in entries:
        subject = found.entry.subject
        stated = run.accepted.get(subject)
        if stated is None and subject in run.failed:
            bound.append(_kept_open(run, found, run.left[subject]))
            continue
        if stated is None:
            left = run.left.get(subject, "no answer named a member")
            bound.append(_bind(run, found, NONE, f"none: the member ask left it open ({left})"))
            continue
        column_ask = RoleAsk(relation, (), False)
        if stated.choice != NONE and verify(run, column_ask, {subject: stated})[0]:
            del run.accepted[subject]
            reason = f"none: `{stated.choice}` from the member ask fails its role's checks"
            bound.append(_bind(run, found, NONE, reason))
    return bound


def _tie_ask(relation: str, entries: Sequence[tuple[_Open, tuple[str, ...]]]) -> RoleAsk:
    listed = tuple(
        OpenRole(
            found.entry.subject, found.role.role, reference_field(index), (*proved, NONE),
            found.entry, reference_field(index),
        )
        for index, (found, proved) in enumerate(entries)
    )
    return RoleAsk(relation, listed, True)


def _split_required(run: RolesRun) -> list[_Open]:
    """Two ranked columns come only from two asks naming different members; a choice a
    check dropped, or a column against an abstention, ranks at most one."""
    return [
        _Open(_with_split(run, entry), role, run.ranked[entry.subject])
        for entry, role in _opened(run)
        if NONE not in entry.members and len(run.ranked[entry.subject]) == 2
        and entry.subject not in run.contested
    ]


def _with_split(run: RolesRun, entry: Ambiguity) -> Ambiguity:
    """The entry with the asks' split as its reason, which the tie ask's own answer would
    otherwise overwrite in ``run.left``."""
    return entry.model_copy(update={"reason": run.left.get(entry.subject, entry.reason)})


def _required_ties(run: RolesRun, settle: Settle, verify: Verify) -> list[Ambiguity]:
    """Each split required role through one member ask per relation; returns the entries
    left open, each with the split's reason and the ask's outcome."""
    left: list[Ambiguity] = []
    tied: dict[str, list[tuple[_Open, tuple[str, ...]]]] = {}
    for found in _split_required(run):
        proved = tuple(c for c in found.ranked if _proved(run, found, c, verify))
        if proved:
            tied.setdefault(found.role.relation, []).append((found, proved))
        else:
            left.append(_kept_open(run, found, "neither competing column passes its checks"))
    for relation, entries in tied.items():
        left += _required_ask(run, relation, entries, settle, verify)
    return left


def _required_ask(
    run: RolesRun,
    relation: str,
    entries: Sequence[tuple[_Open, tuple[str, ...]]],
    settle: Settle,
    verify: Verify,
) -> list[Ambiguity]:
    """Every named column is re-proved with all the others in force before any is dropped,
    so two roles named to one column both stay open."""
    split = {found.entry.subject: found.entry.reason or "" for found, _ in entries}
    settle(_tie_ask(relation, entries))
    column_ask = RoleAsk(relation, (), False)
    outcomes: dict[str, str] = {}
    for subject in split:
        stated = run.accepted.get(subject)
        if stated is None:
            outcomes[subject] = run.left.get(subject, "no answer named a member")
        elif stated.choice == NONE:
            outcomes[subject] = "it answered `none`, which never settles a required role"
        elif verify(run, column_ask, {subject: stated})[0]:
            outcomes[subject] = f"`{stated.choice}` fails its role's checks"
    for subject, reason in split.items():
        if subject not in outcomes:
            key, said = run.recorded[subject]
            run.recorded[subject] = (key, f"the tie ask settled the split ({reason}): {said}")
    return [_kept_open(run, found, outcomes[found.entry.subject])
            for found, _ in entries if found.entry.subject in outcomes]


def _kept_open(run: RolesRun, found: _Open, outcome: str) -> Ambiguity:
    subject = found.entry.subject
    run.accepted.pop(subject, None)
    run.recorded.pop(subject, None)
    run.agreed.discard(subject)
    said = f"the tie ask left it open: {outcome}"
    reason = f"{found.entry.reason}; {said}" if found.entry.reason else said
    run.left[subject] = reason
    members = ranked_first(found.entry.members, run.ranked.get(subject, ()))
    return found.entry.model_copy(update={"reason": reason, "members": members})
