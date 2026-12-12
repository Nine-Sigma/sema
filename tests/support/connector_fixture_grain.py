"""A neutral warehouse for the grain gate and the current relations: a versioned root, its
children, groupings of child rows, and a decoy for each branch of the gate.

Built on `IdentityTable`, so the DuckDB write is the identity fixture's. Every row is spelled
out here; a test derives each expected number from these rows in Python. `read_rows` gives
what the physical-mapping read returns for them, in the form `_write_entities` writes.

The shapes, by mechanism:
- a versioned root (`sail_rev`) with a child joined on its key and ordering column
  (`sail_seam`);
- a grouping of child rows by a sequence column, once `proven` with a share of the root's
  entity (`sail_mend`) and once `supported` (`bilge_log`);
- an embedded entity key whose owner is another relation (`sail_link`).

The decoys: a child joined on the key alone (`sail_note`), a child key whose rows sit only at
an older version (sail 2 in `sail_seam`), a denied ordering column (`DENIED_V`), and a
root with NULL-key rows (`winch_rev`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Imported whole: the literal guard reads every string a public name of this module holds.
from sema.models import assertions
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

# The versioned root: one sail per sail_no, one row per revision. The cloth changes between
# revisions, the loft never does.
PLAN_REV = IdentityTable(
    "sail_rev", (("sail_no", _INT), ("rev_no", _INT), ("sail_cloth", _TEXT), ("loft_no", _INT)),
    ((1, 1, "luff", 10), (1, 2, "leech", 10), (1, 3, "clew", 10),
     (2, 1, "luff", 20), (2, 2, "clew", 20),
     (3, 1, "luff", 30)),
    ("sail_no", "rev_no"),
)
# A child joined on (sail_no, rev_no). Sail 1 has two equal seams at its current revision;
# sail 2's only seam sits at an older revision (the older-V decoy).
PLAN_LINE = IdentityTable(
    "sail_seam", (("seam_no", _INT), ("sail_no", _INT), ("rev_no", _INT), ("seam_len", _INT)),
    ((1, 1, 2, 4), (2, 1, 3, 5), (3, 1, 3, 5), (4, 2, 1, 7), (5, 3, 1, 2)),
    ("seam_no",),
    references=(DeclaredKey(("sail_no", "rev_no"), "sail_rev", ("sail_no", "rev_no")),),
)
# A child joined on sail_no alone (the K-only decoy).
PLAN_NOTE = IdentityTable(
    "sail_note", (("note_no", _INT), ("sail_no", _INT), ("remark", _TEXT)),
    ((1, 1, "reef"), (2, 2, "tack"), (3, 2, "furl")),
    ("note_no",),
)
# A grouping of a child's rows by a sequence column, keyed by the root's entity key.
PLAN_EVENT = IdentityTable(
    "sail_mend", (("mend_no", _INT), ("sail_no", _INT), ("mend_seq", _INT),
                   ("mend_kind", _TEXT), ("zone_no", _INT)),
    ((1, 1, 1, "ease", 5), (2, 1, 2, "trim", 5), (3, 2, 1, "ease", 6), (4, 2, 2, "heave", 6)),
    ("mend_no",),
)
# A grouping by a sequence column whose key no other relation holds.
PUMP_LOG = IdentityTable(
    "bilge_log", (("log_no", _INT), ("bilge_no", _INT), ("log_seq", _INT), ("bilge_flow", _INT),
                 ("make_no", _INT)),
    ((1, 7, 1, 30, 3), (2, 7, 2, 35, 3), (3, 8, 1, 20, 4), (4, 8, 2, 25, 4)),
    ("log_no",),
)
# An entity key embedded in a relation: the root's key, with no ordering.
PLAN_LINK = IdentityTable(
    "sail_link", (("link_no", _INT), ("sail_no", _INT), ("kind_no", _INT)),
    ((1, 1, 1), (2, 1, 1), (3, 2, 2)),
    ("link_no",),
)
# A versioned root with rows that hold no winch (the NULL-key decoy), and a child that
# corroborates its key.
HOIST_REV = IdentityTable(
    "winch_rev", (("winch_rev_id", _INT), ("winch_no", _INT), ("rev_no", _INT),
                  ("winch_load", _INT)),
    ((1, 1, 1, 5), (2, 1, 2, 8), (3, 2, 1, 10), (4, None, 1, 3)),
    ("winch_rev_id",),
)
HOIST_JOB = IdentityTable(
    "winch_job", (("job_no", _INT), ("winch_no", _INT), ("job_hours", _INT), ("bay_no", _INT)),
    ((1, 1, 4, 1), (2, 2, 6, 2), (3, 2, 1, 2)),
    ("job_no",),
)

GRAIN_TABLES: tuple[IdentityTable, ...] = (
    PLAN_REV, PLAN_LINE, PLAN_NOTE, PLAN_EVENT, PUMP_LOG, PLAN_LINK, HOIST_REV, HOIST_JOB,
)
GRAIN = {table.name: table for table in GRAIN_TABLES}

GRAIN_PROPOSALS: dict[str, Proposal] = {
    "sail_rev": Proposal("Sail", ("sail_no",), "rev_no"),
    "sail_seam": Proposal("Sail Seam", ("seam_no",)),
    "sail_note": Proposal("Sail Note", ("note_no",)),
    "sail_mend": Proposal("Mend Trail", ("sail_no",), "mend_seq"),
    "bilge_log": Proposal("Bilge Trail", ("bilge_no",), "log_seq"),
    "sail_link": Proposal("Linked Sail", ("sail_no",)),
    "winch_rev": Proposal("Winch", ("winch_no",), "rev_no"),
    "winch_job": Proposal("Winch Job", ("job_no",)),
}

# The edges run_identity writes on these rows with GRAIN_PROPOSALS and a model stand-in that
# answers each relation's proposal (a run on the stand-in graph of
# `connector_fixture_identity_runs`): each entity's owner, key and ordering column. The
# grades live in `grades`, out of the literal guard's reach.
OWNERS: dict[str, tuple[str, tuple[str, ...], str | None]] = {
    "Sail": ("sail_rev", ("sail_no",), "rev_no"),
    "Mend Trail": ("sail_mend", ("sail_no",), "mend_seq"),
    "Bilge Trail": ("bilge_log", ("bilge_no",), "log_seq"),
    "Linked Sail": ("sail_link", ("sail_no",), None),
    "Winch": ("winch_rev", ("winch_no",), "rev_no"),
}


def grades() -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Each owner edge's grade, and each share edge's, by relation and entity, as that run
    wrote them; Build writes every key above as proven."""
    owners = dict.fromkeys(OWNERS, assertions.PROVEN) | {"Bilge Trail": assertions.SUPPORTED}
    shared = [("sail_seam", "Sail"), ("sail_note", "Sail"), ("sail_mend", "Sail"),
              ("sail_link", "Sail"), ("sail_note", "Mend Trail"), ("sail_link", "Mend Trail"),
              ("sail_note", "Linked Sail"), ("sail_mend", "Linked Sail"), ("winch_job", "Winch")]
    return owners, dict.fromkeys(shared, assertions.PROVEN)


def supported_share() -> dict[tuple[str, str], str]:
    """Authored by hand: Build grades a share by its owner's grade, and on these rows no
    supported owner has a share. `read_rows(supported_share())` grades this one so."""
    return {("winch_job", "Winch"): assertions.SUPPORTED}


# The deny filter's decoy: the root's ordering column.
DENIED_V = "rev_no"
# Each child's join to the root, as the context's join path states it.
CHILD_JOINS: dict[str, tuple[tuple[str, str], ...]] = {
    "sail_seam": (("sail_no", "sail_no"), ("rev_no", "rev_no")),
    "sail_note": (("sail_no", "sail_no"),),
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
    table, key, by = OWNERS[entity]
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


def entities_on(
    table: str, regrade: Mapping[tuple[str, str], str],
) -> dict[tuple[str, ...], list[str]]:
    """Each entity key with a stated edge on the relation, and the entities it keys."""
    keyed: dict[tuple[str, ...], list[str]] = {}
    owned, shares = grades()
    for entity, (owner, key, _) in OWNERS.items():
        share = regrade.get((table, entity), shares.get((table, entity)))
        if (owned[entity] if owner == table else share) in assertions.STATED_GRADES:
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
        for (held, entity), grade in grades()[1].items() if held == table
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
        "table_key_columns": list(fixture.primary_key),
        "table_key_verification": assertions.PROVEN,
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
    owned, shares = grades()
    rows: dict[str, list[dict[str, Any]]] = {}
    for entity, (table, key, _) in OWNERS.items():
        null_rows = sum(None in t for t in tuples(table, key))
        rows[entity] = [_row(table, regrade, owner=True, key_columns=list(key),
                             verification=owned[entity],
                             identity=identity(entity).model_dump_json(),
                             null_key_rows=null_rows or None)]
        rows[entity] += [
            _row(held, regrade, owner=False, key_columns=list(key),
                 verification=regrade.get((held, entity), share))
            for (held, named), share in shares.items() if named == entity
        ]
    owning = {table for table, _, _ in OWNERS.values()}
    for table in GRAIN:
        if table not in owning:
            rows[GRAIN_PROPOSALS[table].entity] = [_row(table, regrade)]
    return rows


def write_grain_database(directory: Path) -> Path:
    """The warehouse as a DuckDB file whose catalog is `IDENTITY_CATALOG`."""
    return write_identity_database(directory, GRAIN_TABLES)
