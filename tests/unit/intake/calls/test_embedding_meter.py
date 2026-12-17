"""Embedding calls are metered into the run ledger and counted in ``run_metrics`` (S1).

Pinned contract, over invented texts and a mocked embedder:

- Every embedding call an Intake run makes is one ledger event with its text count and the
  client's token estimate, so a later process (approve) adds to the count.
- ``run_metrics`` carries the calls, texts, estimated tokens and cost beside the model
  calls. The cost uses the run's price for the embedding model when one is named, else 0.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from sema.intake.calls.ledger import Ledger
from sema.llm_client_utils import approx_tokens
from sema.models.config import ModelPrice
from tests.unit.intake.eligibility_env import clear_embedder
from tests.unit.intake.graph_env import A2_DESCRIPTOR, STRUCTURE_BATCH, choose_flat_lists
from tests.unit.intake.graph_env import routed_client
from tests.unit.intake.graph_sources_env import discover_with, ranked_source

pytestmark = pytest.mark.unit

EMBEDDING_MODEL = "embedding-under-test"
TEXTS = ("alpha column", "beta column", "gamma")


def meter() -> Any:
    return importlib.import_module("sema.intake.calls.embedding_meter")


class Encoding:
    """A sentence-transformers-shaped embedder: ``encode`` only."""

    model = EMBEDDING_MODEL

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]


def _metered(tmp_path: Path, inner: Any) -> tuple[Any, Any]:
    ledger = Ledger(tmp_path).run("run-a")
    return meter().MeteredEmbedder(inner, ledger, "roles"), ledger


def test_each_call_is_one_event_and_the_vectors_pass_through(tmp_path: Path) -> None:
    inner = clear_embedder()
    metered, ledger = _metered(tmp_path, inner)

    first = metered.embed_documents(list(TEXTS))
    metered.embed_documents(list(TEXTS[:1]))

    assert first == inner.embed_documents(list(TEXTS))
    use = meter().embedding_use(ledger, {})
    tokens = approx_tokens(sum(map(len, TEXTS))) + approx_tokens(len(TEXTS[0]))
    assert (use.embedding_calls, use.embedding_texts, use.embedding_tokens) == (2, 4, tokens)
    assert use.embedding_cost == 0.0


def test_an_encoder_is_metered_and_priced_by_its_model(tmp_path: Path) -> None:
    metered, ledger = _metered(tmp_path, Encoding())

    vectors = metered.embed_documents(list(TEXTS))

    assert vectors == [[float(len(text)), 1.0] for text in TEXTS]
    prices = {EMBEDDING_MODEL: ModelPrice(input_per_1k=2.0, output_per_1k=0.0)}
    use = meter().embedding_use(ledger, prices)
    tokens = approx_tokens(sum(map(len, TEXTS)))
    assert use.embedding_calls == 1
    assert use.embedding_cost == pytest.approx(tokens / 1000 * 2.0)


def test_a_run_without_an_embedder_counts_none(tmp_path: Path) -> None:
    use = meter().embedding_use(Ledger(tmp_path).run("run-a"), {})

    assert (use.embedding_calls, use.embedding_texts, use.embedding_cost) == (0, 0, 0.0)


def test_run_metrics_count_the_embedding_calls_of_a_run(tmp_path: Path) -> None:
    embedder = clear_embedder()
    embedder.model = EMBEDDING_MODEL  # type: ignore[attr-defined]
    client = routed_client(defaults={STRUCTURE_BATCH: choose_flat_lists})
    prices = {EMBEDDING_MODEL: {"input_per_1k": 1.0, "output_per_1k": 0.0}}

    run = discover_with(
        tmp_path, ranked_source(tmp_path), A2_DESCRIPTOR, client, embedder=embedder,
        config={"prices": prices},
    )

    metrics = run.artifact("run_metrics")
    assert embedder.calls >= 1
    assert metrics["embedding_calls"] == embedder.calls
    assert metrics["embedding_texts"] >= embedder.calls
    assert metrics["embedding_cost"] > 0.0
    assert "model_calls" in metrics
