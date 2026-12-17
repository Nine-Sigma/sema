"""Embedding calls metered into the run ledger, so a run's metrics count them in every process.

An embedder returns vectors only, so each event holds the text count and the client's
token estimate; the cost uses the run's price for the embedding model when one is named.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from pydantic import BaseModel

from sema.intake.calls.ledger import EVENTS_FILE, RunLedger
from sema.intake.calls.model_calls_utils import TOKENS_PER_PRICE_UNIT
from sema.intake.roles.eligibility_utils import Embedder, embed
from sema.llm_client_utils import approx_tokens
from sema.models.config import ModelPrice


class EmbeddingUse(BaseModel):
    embedding_calls: int = 0
    embedding_texts: int = 0
    embedding_tokens: int = 0
    embedding_cost: float = 0.0


class MeteredEmbedder:
    """``inner`` behind ``embed_documents``, one ledger event per call."""

    def __init__(self, inner: Embedder, ledger: RunLedger, stage: str) -> None:
        self._inner, self._ledger, self._stage = inner, ledger, stage

    @staticmethod
    def kind() -> str:
        return "embedding"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = embed(self._inner, texts)
        payload = {
            "model": self._model(),
            "texts": len(texts),
            "approx_tokens": approx_tokens(sum(map(len, texts))),
        }
        self._ledger.event(self._stage, self.kind(), payload)
        return vectors

    def _model(self) -> str | None:
        """The model id the SEMA embedders carry (``model``, or ``endpoint`` on Databricks)."""
        for name in ("model", "endpoint"):
            value = getattr(self._inner, name, None)
            if isinstance(value, str):
                return value
        return None


def embedding_use(ledger: RunLedger, prices: Mapping[str, ModelPrice]) -> EmbeddingUse:
    path = ledger.directory / EVENTS_FILE
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    events = [e["payload"] for e in map(json.loads, lines) if e["kind"] == MeteredEmbedder.kind()]
    cost = 0.0
    for event in events:
        price = prices.get(event["model"]) if event["model"] else None
        if price is not None:
            cost += event["approx_tokens"] / TOKENS_PER_PRICE_UNIT * price.input_per_1k
    return EmbeddingUse(
        embedding_calls=len(events),
        embedding_texts=sum(event["texts"] for event in events),
        embedding_tokens=sum(event["approx_tokens"] for event in events),
        embedding_cost=cost,
    )
