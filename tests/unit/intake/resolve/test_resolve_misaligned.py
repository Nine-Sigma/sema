"""A misaligned answer keeps its choices: its lists do not end the ask (S1 B1).

A strict schema cannot tie the ``confidences`` and ``reasons`` lengths to the field count, so an
answer whose lists differ from its fields is read with each choice at confidence 0.0, and the
verifier and the agreement between asks decide. Only a failed check re-asks.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from tests.unit.intake.resolve.resolve_structure_env import CONFLICT_SQL
from tests.unit.intake.resolve.test_resolve_call_failures import (
    misaligned,
    resolved_roles,
    resolved_structure,
    watched,
)
from tests.unit.intake.resolve_roles_env import CONFLICT_TABLES, Synthetic
from tests.unit.intake.structure.shapes.shapes_env import Source, warehouse_source

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def tmp_module(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("resolve_misaligned")


@pytest.fixture(scope="module")
def roles_conflict(tmp_module: Path) -> Iterator[Synthetic]:
    built = Synthetic(CONFLICT_TABLES, tmp_module / "roles_conflict")
    yield built
    built.close()


@pytest.fixture(scope="module")
def structure_conflict(tmp_module: Path) -> Iterator[Source]:
    con = duckdb.connect(":memory:")
    for statement in CONFLICT_SQL:
        con.execute(statement)
    yield warehouse_source(con, "tc", tmp_module / "structure_conflict" / "landing")
    con.close()


def test_roles_misaligned_answer_is_read_and_not_re_asked(
    roles_conflict: Synthetic, tmp_path: Path
) -> None:
    client = misaligned()
    watch = watched(tmp_path, client)

    result = resolved_roles(roles_conflict, watch, tmp_path)

    assert client.invoke.call_count == 1
    model_settled = [a for a in result.ambiguities if a.source == "model"]
    assert model_settled, result.ambiguities
    assert {a.confidence for a in model_settled} == {0.0}


def test_structure_misaligned_answer_reaches_the_verifier(
    structure_conflict: Source, tmp_path: Path
) -> None:
    client = misaligned()
    watch = watched(tmp_path, client)

    _, result = resolved_structure(structure_conflict, watch, tmp_path)

    # The choices reach the verifier, so the entries open on its checks, not on the lists.
    reasons = [a.reason or "" for a in result.ambiguities]
    assert reasons and all("precedence_applied" in reason for reason in reasons), reasons
