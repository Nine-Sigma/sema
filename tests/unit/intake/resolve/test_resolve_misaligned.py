"""A misaligned answer fails its call: its lists never reach the reading (S1).

A strict schema cannot tie the ``confidences`` and ``reasons`` lengths to the field count,
so the batch models refuse an answer whose lists differ from its fields; a role map takes
one reason field per role and refuses the lists outright. The client reads
that as a parse failure, and the resolver handles it as a failed call: no choice from it is
read at any confidence, and under agreement the call is re-asked once.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pytest
from pydantic import BaseModel, ValidationError

from sema.intake.resolve.output_models import ROLE_PREFIX
from sema.intake.resolve.output_models_utils import ABSTAIN
from sema.llm_client import LLMStageError
from tests.unit.intake.model_calls_env import stats
from tests.unit.intake.resolve.resolve_structure_env import CONFLICT_SQL
from tests.unit.intake.resolve.test_resolve_call_failures import (
    resolved_roles,
    resolved_structure,
    watched,
)
from tests.unit.intake.resolve_roles_env import CONFLICT_TABLES, Synthetic
from tests.unit.intake.structure.shapes.shapes_env import Source, warehouse_source

pytestmark = pytest.mark.unit


def misaligned() -> MagicMock:
    """A mocked `LLMClient` choosing a member for every field but listing no confidence;
    the answer fails its model, so the call fails as the real client's chain does."""
    client = MagicMock()
    client.last_stats = stats()
    client.last_path = None

    def _invoke(prompt: str, output_model: type[BaseModel], **_: Any) -> BaseModel:
        properties = output_model.model_json_schema()["properties"]
        chosen = {
            name: next(value for value in field["enum"] if value != ABSTAIN)
            for name, field in properties.items()
            if "enum" in field
        } | {name: "none" for name in properties if name.startswith(ROLE_PREFIX)}
        try:
            return output_model(**chosen, confidences=[], reasons=[])
        except ValidationError as error:
            raise LLMStageError("", "intake", [("structured_output", error)]) from error

    client.invoke.side_effect = _invoke
    return client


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


def test_roles_misaligned_answer_settles_nothing(
    roles_conflict: Synthetic, tmp_path: Path
) -> None:
    client = misaligned()
    watch = watched(tmp_path, client)

    result = resolved_roles(roles_conflict, watch, tmp_path)

    assert client.invoke.call_count == 1
    assert not [a for a in result.ambiguities if a.source == "model"], result.ambiguities


def test_structure_misaligned_answer_fails_its_call(
    structure_conflict: Source, tmp_path: Path
) -> None:
    client = misaligned()
    watch = watched(tmp_path, client)

    _, result = resolved_structure(structure_conflict, watch, tmp_path)

    assert client.invoke.call_count == 1
    reasons = [a.reason or "" for a in result.ambiguities]
    assert reasons and all("failed" in reason for reason in reasons), reasons
    assert not any("precedence_applied" in reason for reason in reasons), reasons
