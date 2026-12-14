"""A stage that raises leaves its registry row at ``<stage>`` / ``failed`` and re-raises."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.unit.intake.graph_env import (
    ACRIS_DESCRIPTOR,
    STRUCTURE_BATCH,
    GraphRun,
    choose_flat_lists,
    code_tables,
    graph,
    routed_client,
    settings,
)

pytestmark = pytest.mark.unit

GRAPH_MODULE, RUN_ID = "sema.intake.run.graph", "run-raises-inside-resolve-roles"


def test_a_raising_stage_leaves_the_stage_failed(tmp_path: Path) -> None:
    client = routed_client({STRUCTURE_BATCH: [choose_flat_lists]})
    with (
        patch(f"{GRAPH_MODULE}.verify_roles", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        graph().discover(
            code_tables(tmp_path), descriptor=ACRIS_DESCRIPTOR, client=client, run_id=RUN_ID,
            **settings(tmp_path),
        )

    row = GraphRun(tmp_path, RUN_ID, client).row()
    assert (row.stage, row.status, row.reason) == ("resolve_roles", "failed", None)
