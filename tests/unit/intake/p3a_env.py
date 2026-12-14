"""Shared setup for the unit P3a tests: one synthetic relation, every statement Intake
issues over it, DuckDB hierarchies and paths, and the recursion check.

The tests reach new names (the dialect field, the memo, ``bound_reached``) inside each test,
so a missing name fails that test, not collection.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import sqlglot
from sqlglot import exp

from sema.binding.importer_utils import fetch, fetch_in_order, read_details, select_sql
from sema.binding.spec_sections import (
    CodeListRoles,
    DetailRoles,
    DetailsSpec,
    RelationRef,
    StatusRole,
)
from sema.ingest.duckdb_staging import Staging
from sema.intake.calls.ledger import Ledger, RunLedger
from sema.intake.land.landing import LandedRelation, LandResult, Provenance
from sema.intake.land.profile import EvidencePolicy, ProfileTools
from sema.intake.land.relations import RelationProvider
from sema.intake.report.report_utils import _NullQuery
from sema.intake.verify import roles_utils
from sema.intake.verify.roles_contained import outside_counts

Rows = list[tuple[Any, ...]]
Respond = Callable[[str], Rows]

WAREHOUSE_REF = RelationRef(provider="warehouse", name="sch.items")
STAGING_REF = RelationRef(provider="staging", name="land.items")
COLUMNS = (("item_id", "STRING"), ("parent_id", "STRING"), ("label", "STRING"), ("rank", "INT"))
CATALOG_ROWS: Rows = [(name, kind, None) for name, kind in COLUMNS]
REWRITTEN = frozenset({"check_hierarchy", "check_paths"})
PROVENANCE = Provenance("synthetic://items", "test", "1", "2026-01-01", "open", "row")


@dataclass
class Recorder:
    """A query callable that keeps every statement it receives."""

    respond: Respond = field(default=lambda sql: [(1,) * 20])
    issued: list[str] = field(default_factory=list)

    def __call__(self, sql: str) -> Rows:
        self.issued.append(sql)
        return self.respond(sql)


@dataclass(frozen=True)
class SchemaBound:
    schema_relations: frozenset[str]


def land_of(ref: RelationRef, columns: tuple[tuple[str, str], ...] = COLUMNS) -> LandResult:
    schema, _, name = ref.name.rpartition(".")
    landed = LandedRelation(schema, name, columns, 5, PROVENANCE)
    return LandResult("warehouse", (), (landed,), "open")


def staging_mock(recorder: Recorder) -> MagicMock:
    staging = MagicMock()
    staging.execute.side_effect = lambda sql, *_: MagicMock(
        fetchall=MagicMock(return_value=recorder(sql))
    )
    return staging


def tools_for(
    provider: RelationProvider,
    ref: RelationRef,
    policy: EvidencePolicy | None = None,
    ledger: Any = None,
    **kwargs: Any,
) -> ProfileTools:
    return ProfileTools(
        provider, policy or EvidencePolicy(tier="full"), ledger or MagicMock(),
        stage="structure", land=land_of(ref), structure=SchemaBound(frozenset({ref.name})),
        **kwargs,
    )


def _fixed(rows: Rows) -> Respond:
    return lambda sql: rows


def _describe_or(rows: Rows) -> Respond:
    def respond(sql: str) -> Rows:
        if sql.upper().startswith("DESCRIBE"):
            return [(name, kind, "") for name, kind in COLUMNS]
        return CATALOG_ROWS if "duckdb_columns()" in sql else rows

    return respond


def _hierarchy(tools: ProfileTools, ref: RelationRef) -> None:
    try:
        tools.check_hierarchy(ref, "item_id", "parent_id")
    except ValueError:
        pass  # the statement is already recorded; base and B1 return a different row width


def scenarios(
    provider: RelationProvider, ref: RelationRef
) -> dict[str, tuple[Callable[[], object], Respond]]:
    """Every statement shape Intake issues over ``ref``, each with the rows it answers."""
    tools = tools_for(provider, ref)
    bounded = tools_for(
        provider, ref,
        EvidencePolicy(tier="bounded_values", allowlist=frozenset({(ref.name, "label")})),
    )
    q = provider.quote
    present = f"{q(ref, 'rank')} IS NOT NULL"
    null_query = _NullQuery(provider, MagicMock(), "report", ref, CodeListRoles(
        code="item_id", display="label"))
    return {
        "count_rows": (lambda: tools.count_rows(ref), _fixed([(5,)])),
        "describe_relation": (lambda: tools.describe_relation(ref), _describe_or([(1,) * 13])),
        "check_join": (lambda: tools.check_join(ref, "item_id", ref, "parent_id"),
                       _fixed([(1,) * 6])),
        "overlapping_ranges": (lambda: tools.overlapping_ranges(ref, [["item_id", "parent_id"]]),
                               _fixed([(0, 1)])),
        "check_hierarchy": (lambda: _hierarchy(tools, ref), _fixed([(0, 1, 1, False)])),
        "count_distinct": (lambda: tools.count_distinct(ref, ["label", "item_id"], where=present),
                           _fixed([(3,)])),
        "count_where": (lambda: tools.count_where(
            ref, [f"{q(ref, 'label')} IS NULL"], where=f"{q(ref, 'rank')} = 1"),
            _fixed([(2, 1)])),
        "check_levels": (lambda: tools.check_levels(ref, ["item_id", "parent_id", "label"]),
                         _fixed([(0, 0)])),
        "check_paths": (lambda: tools.check_paths(ref, "item_id", "."), _fixed([(1,) * 5])),
        "sample_values": (lambda: tools.sample_values(ref, "label", 5), _fixed([("a",)])),
        "bounded_sample_values": (lambda: bounded.sample_values(ref, "label", 5),
                                  _fixed([(1,)])),
        "sample_rows": (lambda: tools.sample_rows(ref, ["label", "rank"], 5),
                        _fixed([("a", 1)])),
        "read_schema_text": (lambda: tools.read_schema_text(ref, ["label", "rank"], 5),
                             _fixed([("a", 1)])),
        "read_schema_text_all": (lambda: tools.read_schema_text(ref, ["label"]),
                                 _fixed([("a",)])),
        "count_listed_names": (lambda: tools.count_listed_names(
            ref, "label", ["alpha beta", "gamma"]), _fixed([(1, 1, 0)])),
        "select_sql": (lambda: provider.query(ref)(
            select_sql(provider, ref, ["item_id", "label"], present)), _fixed([])),
        "fetch": (lambda: fetch(provider, ref, ["item_id", "label"], present), _fixed([])),
        "fetch_in_order": (lambda: fetch_in_order(provider, ref, ["item_id", "label"]),
                           _describe_or([])),
        "null_rows": (lambda: null_query.rows(present), _fixed([])),
        **_caller_scenarios(provider, ref, tools),
    }


def _caller_scenarios(
    provider: RelationProvider, ref: RelationRef, tools: ProfileTools
) -> dict[str, tuple[Callable[[], object], Respond]]:
    """Statements whose conditions a caller writes and a builder above only wraps."""
    status = StatusRole(column="label", active_values=["a"], retired_values=["b"])
    section = roles_utils.BoundSection("code_lists", ref, CodeListRoles(
        code="item_id", display="label", status=status))
    dates = {"valid_from": "label", "valid_to": "rank"}
    details = DetailsSpec(relation=ref, on=["item_id", "parent_id"],
                          roles=DetailRoles(definition="label"))
    scope = select_sql(provider, ref, ["item_id"])
    return {
        "valid_dates": (lambda: roles_utils._valid_dates(section, dates, tools),
                        _fixed([(5, 0)])),
        "role_value_checks": (lambda: (
            roles_utils._status_values(section, {"status": "label"}, tools),
            roles_utils._lang_tags(section, {"lang": "label"}, tools),
            roles_utils._display_nulls(section, "label", tools),
            outside_counts(tools, ref, "item_id", ["parent_id"]),
        ), _fixed([(5, 0)])),
        "read_details": (lambda: read_details(provider, details, scope), _fixed([])),
    }


def statements(provider: RelationProvider, ref: RelationRef, recorder: Recorder) -> dict[
    str, list[str]
]:
    """Each scenario's statements, in the order the provider ran them."""
    issued: dict[str, list[str]] = {}
    for name, (call, respond) in scenarios(provider, ref).items():
        recorder.respond, recorder.issued = respond, []
        call()
        issued[name] = list(recorder.issued)
    return issued


def recursive_distinct_unions(sql: str, dialect: str) -> list[str]:
    """Each distinct ``UNION`` inside a ``WITH RECURSIVE`` CTE, as SQL text."""
    found = []
    for with_ in sqlglot.parse_one(sql, read=dialect).find_all(exp.With):
        if not with_.args.get("recursive"):
            continue
        for cte in with_.expressions:
            found += [u.sql(dialect) for u in cte.find_all(exp.Union) if u.args.get("distinct")]
    return found


def spy_on(staging: Staging, monkeypatch: Any) -> list[str]:
    """Every statement ``staging`` executes from now on."""
    issued: list[str] = []
    original = staging.execute

    def recorded(sql: str, params: Any = None) -> Any:
        issued.append(sql)
        return original(sql, params)

    monkeypatch.setattr(staging, "execute", recorded)
    return issued


def make_stages(root: Path, warehouse: Any = None) -> Any:
    """A session's ``Stages`` with no model client and no descriptor read."""
    from sema.intake.run.graph_stages import RunInputs, Stages
    from sema.models.config import IntakeModelConfig

    inputs = RunInputs(run_id="r1", source=None, descriptor=root / "descriptor.yaml",
                       schema="land", tier="metadata_only", hint=None, enrich=False)
    config = IntakeModelConfig(model="m", max_calls=0, max_cost=0)
    return Stages(inputs, root / "root", config, MagicMock(), warehouse=warehouse)


def make_ledger(root: Path) -> RunLedger:
    return Ledger(root).run("r1")


def ledger_statements(ledger: RunLedger) -> list[str]:
    path = ledger.directory / "sql.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line)["statement"] for line in path.read_text().splitlines() if line]


def edge_table(staging: Staging, table: str, rows: list[tuple[str | None, str | None]]) -> None:
    staging.execute('CREATE SCHEMA IF NOT EXISTS "land"')
    staging.execute(f'CREATE OR REPLACE TABLE "land"."{table}" (child VARCHAR, parent VARCHAR)')
    for row in rows:
        staging.execute(f'INSERT INTO "land"."{table}" VALUES (?, ?)', list(row))


def diamond(layers: int, width: int = 2) -> list[tuple[str | None, str | None]]:
    """Every node of a layer has every node of the layer above as a parent."""
    rows: list[tuple[str | None, str | None]] = [(f"n0_{i}", None) for i in range(width)]
    for k in range(1, layers):
        rows += [(f"n{k}_{i}", f"n{k - 1}_{j}") for i in range(width) for j in range(width)]
    return rows


def chain(edges: int) -> list[tuple[str | None, str | None]]:
    return [("c0", None)] + [(f"c{k}", f"c{k - 1}") for k in range(1, edges + 1)]


def cycle(length: int, rooted: bool = False) -> list[tuple[str | None, str | None]]:
    rows: list[tuple[str | None, str | None]] = [
        (f"y{k}", f"y{(k + 1) % length}") for k in range(length)
    ]
    return [("r", None), ("y0", "r"), *rows] if rooted else rows


HIERARCHIES: dict[str, list[tuple[str | None, str | None]]] = {
    "diamond20": diamond(20),
    "diamond12w3": diamond(12, 3),
    "skip_edge": [("a", None), ("b", "a"), ("c", "b"), ("c", "a")],
    "self_loop": [("a", None), ("b", "a"), ("b", "b"), ("c", "b")],
    "dups_nulls_orphans": [
        ("b", "a"), ("b", "a"), (None, "x"), ("c", "b"), ("d", "q"), ("e", None),
    ],
    "cycle_off_root": [("r", None), ("a", "r"), ("b", "a"), ("c", "b"), ("a", "c"), ("d", "c")],
    "pure_cycle": [("x", "y"), ("y", "z"), ("z", "x")],
    "chain10": chain(10),
    "tree": [("t", None), ("u", "t"), ("v", "t"), ("w", "u"), ("x", "u"), ("y", "w")],
}

PATH_CODES: list[str | None] = [
    "a", "a.b", "a.b.c", "a", "x.y.z", "x.y.w", ".lead", "trail.", "dou..ble",
    "sp ace", "t\tab", None, ".".join(f"d{k}" for k in range(40)),
]
