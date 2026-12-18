"""A warehouse dictionary under a tier that does not approve it: an open ask, no rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from sema.binding.spec_sections import Provider
from sema.intake.calls.ledger import Ledger
from sema.intake.land.profile import EvidencePolicy, ProfileTools
from sema.intake.resolve.resolve import resolve_roles
from sema.intake.resolve.resolve_utils import render_relations
from tests.unit.intake.model_calls_env import wired_run
from tests.unit.intake.role_entries_env import source_of
from tests.unit.intake.role_map_env import (
    SCHEMA,
    TALLY_FIELDS,
    mapped,
    per_file,
    scenario,
    tally_fields_sql,
)

pytestmark = pytest.mark.unit


def test_roles_ask_for_the_values_of_an_unapproved_warehouse_dictionary(tmp_path: Path) -> None:
    scene = scenario([tally_fields_sql()], [per_file(TALLY_FIELDS)], tmp_path)
    ledger_dir = tmp_path / "ledger" / "unapproved"
    tools = ProfileTools(
        scene.source.tools.provider, EvidencePolicy(),
        Ledger(ledger_dir.parent).run(ledger_dir.name),
        stage="roles", structure=scene.structure, land=scene.source.land,
    )
    client = mapped({"property": "field_name", "description": "field_description"})
    try:
        resolve_roles(
            scene.roles, scene.structure, scene.source.land, tools,
            wired_run(tmp_path / "calls", client).calls,
            provider=cast(Provider, scene.source.provider),
        )
    finally:
        scene.con.close()

    sent = [str(call.args[0]) for call in client.invoke.call_args_list]
    assert sent and not [prompt for prompt in sent if "schema text:" in prompt]
    asked = [request for request in tools.value_requests if request.relation == TALLY_FIELDS]
    assert asked and len(set(asked)) == len(asked), tools.value_requests
    sql = ledger_dir / "sql.jsonl"
    lines = [json.loads(line) for line in sql.read_text().splitlines()] if sql.is_file() else []
    assert not [line for line in lines if line["value_bearing"]]


def test_a_relation_with_no_schema_rows_claims_none_hidden(tmp_path: Path) -> None:
    con, source = source_of((f"CREATE SCHEMA {SCHEMA}", tally_fields_sql()), SCHEMA, tmp_path)
    (profile,) = [p for p in source.profiles() if p.ref.name == TALLY_FIELDS]
    con.close()

    rendered = render_relations([profile], {TALLY_FIELDS: []}, hidden={TALLY_FIELDS: 5})

    assert "not shown" not in rendered
