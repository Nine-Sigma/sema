"""A neutral candidate set and an offline query path for the one-budget tests.

Retrieval returns a fixed candidate set, the driver and embedder factories return stand-ins,
and the model records each prompt. Nothing reaches a graph, an embedder or a model.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.models.context import SemanticCandidateSet
from sema.pipeline.retrieval import RetrievalEngine


def entity(table: str, confidence: float, *columns: str,
           data_type: str | None = "VARCHAR") -> dict[str, Any]:  # fmt: skip
    """One table's entity candidate; every column but the key has `data_type`."""
    listed: list[dict[str, Any]] = [{"property": f"{table}_id", "column": f"{table}_id",
                                     "semantic_type": "identifier"}]  # fmt: skip
    for column in columns:
        typed = {} if data_type is None else {"data_type": data_type}
        listed.append({"property": column, "column": column, "semantic_type": "free_text",
                       **typed})  # fmt: skip
    return {
        "type": "entity", "name": table.title(), "catalog": "cat", "schema": "main",
        "table": table, "confidence": confidence, "source": "retrieval", "status": "auto",
        "confidence_policy": "semantic", "columns": listed,
    }


def values(table: str, column: str, count: int) -> list[dict[str, Any]]:
    return [{"type": "value", "property_name": column.title(), "column": column,
             "table": table, "code": f"K{i:05d}", "label": f"{column} number {i:05d}",
             "confidence": 0.9} for i in range(count)]  # fmt: skip


def bays(count: int, *columns: str) -> list[dict[str, Any]]:
    return [entity(f"bay{i:02d}", 0.95 - i * 0.01, *columns) for i in range(count)]


def candidate_set(question: str, *candidates: dict[str, Any]) -> SemanticCandidateSet:
    return SemanticCandidateSet(query=question, candidates=list(candidates))


class RecordingModel:
    """A model client that records each request's user prompt and answers with one fixed
    statement."""

    def __init__(self, reply: str) -> None:
        self.reply, self.prompts = reply, list[str]()

    def invoke(self, messages: list[dict[str, str]]) -> str:
        [prompt] = [m["content"] for m in messages if m["role"] == "user"]
        self.prompts.append(prompt)
        return f"```sql\n{self.reply}\n```"


def offline(mp: pytest.MonkeyPatch, found: SemanticCandidateSet,
            model: RecordingModel | None = None) -> MagicMock:  # fmt: skip
    """Route `run_context` and `run_query` to `found` and `model`; returns the runtime
    class stand-in, so a test can tell whether a Databricks runtime was built."""
    mp.setattr(RetrievalEngine, "retrieve", lambda self, question: found)
    for module in ("sema.pipeline.orchestrate", "sema.pipeline.orchestrate_utils",
                   "sema.cli_factories"):  # fmt: skip
        mp.setattr(f"{module}._get_neo4j_driver", lambda *_a, **_k: MagicMock(), raising=False)
        mp.setattr(f"{module}._get_embedder", lambda *_a, **_k: None, raising=False)
        mp.setattr(f"{module}._get_llm", lambda *_a, **_k: model, raising=False)
    runtime = MagicMock()
    mp.setattr("sema.runtimes.databricks.DatabricksRuntime", runtime)
    return runtime
