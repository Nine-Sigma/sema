"""A neutral warehouse for the grain gate and the current relations: a versioned root, its
children, groupings of child rows, and a decoy for each branch of the gate.

Built on `IdentityTable`, so the DuckDB write is the identity fixture's. Every row is spelled
out here; a test derives each expected number from these rows in Python. `read_rows` gives
what the physical-mapping read returns for them, in the form `_write_entities` writes.

The shapes, by mechanism:
- a versioned root (`plan_rev`) with a child joined on its key and ordering column
  (`plan_line`);
- a grouping of child rows by a sequence column, once `proven` with a share of the root's
  entity (`plan_event`) and once `supported` (`pump_log`);
- an embedded entity key whose owner is another relation (`plan_link`).

The decoys: a child joined on the key alone (`plan_note`), a child key whose rows sit only at
an older version (plan 2 in `plan_line`), a denied ordering column (`DENIED_V`), and a
root with NULL-key rows (`hoist_rev`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sema.models.assertions import STATED_GRADES
from sema.models.target.identity import EntityIdentity, ResolutionRule, ResolvedAttribute
from tests.support.connector_fixture import DeclaredKey
from tests.support.connector_fixture_identity import (
    IDENTITY_CATALOG,
    IDENTITY_SCHEMA,
    IdentityTable,
    Proposal,
    write_identity_database,
)

_INT, _TEXT = "INTEGER", "VARCHAR"

# The versioned root: one plan per plan_no, one row per revision. The title changes between
# revisions, the site never does.
PLAN_REV = IdentityTable(
    "plan_rev", (("plan_no", _INT), ("rev_no", _INT), ("plan_title", _TEXT), ("site_no", _INT)),
    ((1, 1, "draft", 10), (1, 2, "review", 10), (1, 3, "final", 10),
     (2, 1, "draft", 20), (2, 2, "final", 20),
     (3, 1, "draft", 30)),
    ("plan_no", "rev_no"),
)
# A child joined on (plan_no, rev_no). Plan 1 has two equal lines at its current revision;
# plan 2's only line sits at an older revision (the older-V decoy).
PLAN_LINE = IdentityTable(
    "plan_line", (("line_no", _INT), ("plan_no", _INT), ("rev_no", _INT), ("line_qty", _INT)),
    ((1, 1, 2, 4), (2, 1, 3, 5), (3, 1, 3, 5), (4, 2, 1, 7), (5, 3, 1, 2)),
    ("line_no",),
    references=(DeclaredKey(("plan_no", "rev_no"), "plan_rev", ("plan_no", "rev_no")),),
)
# A child joined on plan_no alone (the K-only decoy).
PLAN_NOTE = IdentityTable(
    "plan_note", (("note_no", _INT), ("plan_no", _INT), ("note_text", _TEXT)),
    ((1, 1, "late"), (2, 2, "early"), (3, 2, "held")),
    ("note_no",),
)
# A grouping of a child's rows by a sequence column, keyed by the root's entity key.
PLAN_EVENT = IdentityTable(
    "plan_event", (("event_no", _INT), ("plan_no", _INT), ("event_seq", _INT),
                   ("event_kind", _TEXT), ("zone_no", _INT)),
    ((1, 1, 1, "open", 5), (2, 1, 2, "shut", 5), (3, 2, 1, "open", 6), (4, 2, 2, "hold", 6)),
    ("event_no",),
)
# A grouping by a sequence column whose key no other relation holds.
PUMP_LOG = IdentityTable(
    "pump_log", (("log_no", _INT), ("pump_no", _INT), ("log_seq", _INT), ("pump_flow", _INT),
                 ("make_no", _INT)),
    ((1, 7, 1, 30, 3), (2, 7, 2, 35, 3), (3, 8, 1, 20, 4), (4, 8, 2, 25, 4)),
    ("log_no",),
)
# An entity key embedded in a relation: the root's key, with no ordering.
PLAN_LINK = IdentityTable(
    "plan_link", (("link_no", _INT), ("plan_no", _INT), ("kind_no", _INT)),
    ((1, 1, 1), (2, 1, 1), (3, 2, 2)),
    ("link_no",),
)
# A versioned root with rows that hold no hoist (the NULL-key decoy), and a child that
# corroborates its key.
HOIST_REV = IdentityTable(
    "hoist_rev", (("hoist_rev_id", _INT), ("hoist_no", _INT), ("rev_no", _INT),
                  ("hoist_load", _INT)),
    ((1, 1, 1, 5), (2, 1, 2, 8), (3, 2, 1, 10), (4, None, 1, 3)),
    ("hoist_rev_id",),
)
HOIST_JOB = IdentityTable(
    "hoist_job", (("job_no", _INT), ("hoist_no", _INT), ("job_hours", _INT), ("bay_no", _INT)),
    ((1, 1, 4, 1), (2, 2, 6, 2), (3, 2, 1, 2)),
    ("job_no",),
)

GRAIN_TABLES: tuple[IdentityTable, ...] = (
    PLAN_REV, PLAN_LINE, PLAN_NOTE, PLAN_EVENT, PUMP_LOG, PLAN_LINK, HOIST_REV, HOIST_JOB,
)
GRAIN = {table.name: table for table in GRAIN_TABLES}

GRAIN_PROPOSALS: dict[str, Proposal] = {
    "plan_rev": Proposal("Plan", ("plan_no",), "rev_no"),
    "plan_line": Proposal("Plan Line", ("line_no",)),
    "plan_note": Proposal("Plan Note", ("note_no",)),
    "plan_event": Proposal("Event Trail", ("plan_no",), "event_seq"),
    "pump_log": Proposal("Pump Trail", ("pump_no",), "log_seq"),
    "plan_link": Proposal("Linked Plan", ("plan_no",)),
    "hoist_rev": Proposal("Hoist", ("hoist_no",), "rev_no"),
    "hoist_job": Proposal("Hoist Job", ("job_no",)),
}

# The edges run_identity writes on these rows with GRAIN_PROPOSALS and a model stand-in that
# answers each relation's proposal (a run on the stand-in graph of
# `connector_fixture_identity_runs`): the owner of each entity, its ordering column, and the
# grade of each edge. Build writes every key above as `proven`.
OWNERS: dict[str, tuple[str, tuple[str, ...], str | None, str]] = {
    "Plan": ("plan_rev", ("plan_no",), "rev_no", "proven"),
    "Event Trail": ("plan_event", ("plan_no",), "event_seq", "proven"),
    "Pump Trail": ("pump_log", ("pump_no",), "log_seq", "supported"),
    "Linked Plan": ("plan_link", ("plan_no",), None, "proven"),
    "Hoist": ("hoist_rev", ("hoist_no",), "rev_no", "proven"),
}
SHARES: dict[tuple[str, str], str] = {
    ("plan_line", "Plan"): "proven", ("plan_note", "Plan"): "proven",
    ("plan_event", "Plan"): "proven", ("plan_link", "Plan"): "proven",
    ("plan_note", "Event Trail"): "proven", ("plan_link", "Event Trail"): "proven",
    ("plan_note", "Linked Plan"): "proven", ("plan_event", "Linked Plan"): "proven",
    ("hoist_job", "Hoist"): "proven",
}
# Authored by hand: Build grades a share by its owner's grade, and on these rows no supported
# owner has a share. `read_rows(SUPPORTED_SHARE)` grades this one share `supported`.
SUPPORTED_SHARE = {("hoist_job", "Hoist"): "supported"}
# The deny filter's decoy: the root's ordering column.
DENIED_V = "rev_no"
# Each child's join to the root, as the context's join path states it.
CHILD_JOINS: dict[str, tuple[tuple[str, str], ...]] = {
    "plan_line": (("plan_no", "plan_no"), ("rev_no", "rev_no")),
    "plan_note": (("plan_no", "plan_no"),),
}


def fqn(table: str) -> str:
    return f"{IDENTITY_CATALOG}.{IDENTITY_SCHEMA}.{table}"


def column_values(table: str, column: str) -> list[Any]:
    index = GRAIN[table].column_names.index(column)
    return [row[index] for row in GRAIN[table].rows]


def tuples(table: str, columns: Sequence[str]) -> list[tuple[Any, ...]]:
    return list(zip(*(column_values(table, c) for c in columns), strict=True))


def key_groups(table: str, key: Sequence[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """The rows with a complete key, per key, each row as a column-to-value map."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in GRAIN[table].rows:
        named = dict(zip(GRAIN[table].column_names, row, strict=True))
        if all(named[k] is not None for k in key):
            groups.setdefault(tuple(named[k] for k in key), []).append(named)
    return groups


def identity(entity: str) -> EntityIdentity:
    """The rule Build derives: each column whose values differ within a key takes the row
    of the greatest ordering value, when that value picks exactly one row of each key."""
    table, key, by, _ = OWNERS[entity]
    rows = GRAIN[table].rows
    ordered = by is not None and len(set(tuples(table, (*key, by)))) == len(rows) and (
        None not in column_values(table, by))
    attributes = tuple(
        ResolvedAttribute(column=c, rule=ResolutionRule.MAX_BY, by=by)
        for c in GRAIN[table].column_names
        if c not in key and ordered and _differs(table, key, c)
    )
    return EntityIdentity(key_columns=key, attributes=attributes)


def _differs(table: str, key: Sequence[str], column: str) -> bool:
    return any(len({r[column] for r in held}) > 1 for held in key_groups(table, key).values())


def entities_on(table: str, regrade: Mapping[tuple[str, str], str]) -> dict[tuple[str, ...], list[str]]:
    """Each entity key with a stated edge on the relation, and the entities it keys."""
    keyed: dict[tuple[str, ...], list[str]] = {}
    for entity, (owner, key, _, grade) in OWNERS.items():
        share = regrade.get((table, entity), SHARES.get((table, entity)))
        if (grade if owner == table else share) in STATED_GRADES:
            keyed.setdefault(key, []).append(entity)
    return keyed


def constant_per(table: str, column: str, regrade: Mapping[tuple[str, str], str]) -> list[str]:
    """The entities Build writes on a numeric column: some key holds several rows, and no key
    holds two values of the column, a NULL counting as a value."""
    if dict(GRAIN[table].columns)[column] != _INT:
        return []
    found = []
    for key, entities in entities_on(table, regrade).items():
        groups = key_groups(table, key).values()
        if column not in key and any(len(held) > 1 for held in groups) and (
                not _differs(table, key, column)):
            found.extend(entities)
    return sorted(found)


def _shared(table: str, regrade: Mapping[tuple[str, str], str]) -> list[dict[str, Any]]:
    return [
        {"entity": entity, "key_columns": list(OWNERS[entity][1]),
         "verification": regrade.get((held, entity), grade), "identity": None,
         "owners": [{"catalog": IDENTITY_CATALOG, "schema": IDENTITY_SCHEMA,
                     "table": OWNERS[entity][0]}]}
        for (held, entity), grade in SHARES.items() if held == table
    ]


def _row(table: str, regrade: Mapping[tuple[str, str], str], **edge: Any) -> dict[str, Any]:
    fixture = GRAIN[table]
    columns = [{"property": c.replace("_", " "), "column": c, "data_type": data_type,
                "semantic_type": "free_text",
                "constant_per": constant_per(table, c, regrade) or None}
               for c, data_type in fixture.columns]
    return {
        "table_name": table, "schema_name": IDENTITY_SCHEMA, "catalog": IDENTITY_CATALOG,
        "columns": columns, "table_definition": None,
        "table_key_columns": list(fixture.primary_key), "table_key_verification": "proven",
        "owner": None, "key_columns": None, "verification": None, "identity": None,
        "null_key_rows": None, "shared_entities": _shared(table, regrade), **edge,
    }


def read_rows(
    regrade: Mapping[tuple[str, str], str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Per entity, the rows the physical-mapping read returns: the owner edge, then each share
    edge (`owner = false`, which retrieval drops). A relation that owns no entity is read
    under its proposal's name through the edge L2 wrote, which carries no key."""
    regrade = regrade or {}
    rows: dict[str, list[dict[str, Any]]] = {}
    for entity, (table, key, _, grade) in OWNERS.items():
        null_rows = sum(None in t for t in tuples(table, key))
        rows[entity] = [_row(table, regrade, owner=True, key_columns=list(key),
                             verification=grade, identity=identity(entity).model_dump_json(),
                             null_key_rows=null_rows or None)]
        rows[entity] += [
            _row(held, regrade, owner=False, key_columns=list(key),
                 verification=regrade.get((held, entity), share))
            for (held, named), share in SHARES.items() if named == entity
        ]
    owning = {table for table, *_ in OWNERS.values()}
    for table in GRAIN:
        if table not in owning:
            rows[GRAIN_PROPOSALS[table].entity] = [_row(table, regrade)]
    return rows


def write_grain_database(directory: Path) -> Path:
    """The warehouse as a DuckDB file whose catalog is `IDENTITY_CATALOG`."""
    return write_identity_database(directory, GRAIN_TABLES)
