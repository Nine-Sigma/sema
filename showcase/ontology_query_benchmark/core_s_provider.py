"""Arm S's context from SEMA's own query path, for a connector-built graph.

The text is the core prompt's context sections for the question's pruned SCO, without the
core frame, rules or question (the harness adds its own). The dialect defaults to
DuckDB's, through whose connector the sealed-set runner executes.
"""

import hashlib
import re
import sys
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sema.connectors.duckdb import DuckDBConnector
from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.models.context import (
    JoinPredicate,
    PhysicalAsset,
    ResolvedEntity,
    ResolvedProperty,
    SemanticContextObject,
)
from sema.models.target.identity import EntityIdentity
from sema.pipeline.context import prune_to_sco
from sema.pipeline.retrieval import RetrievalEngine
from sema.pipeline.value_budget import budget_chars, fit_values


@dataclass(frozen=True)
class CoreSContext:
    text: str
    identity: str
    findings: tuple[Any, ...] = ()
    embedded: tuple[str, ...] = ()


class CoreSContextProvider:
    """An `SProvider`: `(question, is_denied) -> SContextLike` through the core query path."""

    def __init__(self, driver: Any, embedder: Any = None, budget_tokens: int | None = None,
                 estimate_tokens: Callable[[str], int] | None = None,
                 frame: Callable[[str], str] = str,
                 dialect: str = DuckDBConnector.sql_dialect or "") -> None:  # fmt: skip
        self.embedder = None if embedder is None else CountingEmbedder(embedder)
        self.engine = RetrievalEngine(driver, embedder=self.embedder)
        self.last_sco: SemanticContextObject | None = None
        self.budget_tokens, self.estimate_tokens = budget_tokens, estimate_tokens
        self.frame, self.dialect = frame, dialect

    def __call__(self, question: str, is_denied: Callable[[str], bool]) -> CoreSContext:
        if self.embedder is not None:
            self.embedder.texts.clear()
        found = self.engine.retrieve(question)
        if self.budget_tokens is None or self.estimate_tokens is None:
            sco = without_denied(prune_to_sco(found), is_denied)
        else:
            budget, estimate = self.budget_tokens, self.estimate_tokens

            def fits(pruned: SemanticContextObject) -> bool:
                # Value lists are fitted before a table is left out: a table outranks values.
                post_deny = without_denied(pruned, is_denied)
                if _overshoot(fit_values(post_deny, 0), question, budget, estimate, self.frame,
                              self.dialect) > 0:
                    return False  # no value budget can fit these tables
                kept = fitted(post_deny, question, budget, estimate, self.frame, self.dialect)
                return _overshoot(kept, question, budget, estimate, self.frame,
                                  self.dialect) <= 0  # fmt: skip

            sco = without_denied(prune_to_sco(found, fits=fits), is_denied)
            sco = fitted(sco, question, budget, estimate, self.frame, self.dialect)
        self.last_sco = sco
        text = "\n".join(render_sections(sco, self.dialect))
        embedded = tuple(self.embedder.texts) if self.embedder is not None else ()
        return CoreSContext(text, hashlib.sha256(text.encode()).hexdigest(), embedded=embedded)


def fitted(sco: SemanticContextObject, question: str, budget_tokens: int,
           estimate_tokens: Callable[[str], int],
           frame: Callable[[str], str] = str,
           dialect: str = DuckDBConnector.sql_dialect or "") -> SemanticContextObject:  # fmt: skip
    """The SCO at the largest value budget whose whole prompt is within core generation's
    bound, which the framed text's own characters per token set."""
    if _overshoot(sco, question, budget_tokens, estimate_tokens, frame, dialect) <= 0:
        return sco
    total = budget_chars(sco)
    first_over = bisect_left(range(total + 1), True, key=lambda chars: _overshoot(
        fit_values(sco, chars), question, budget_tokens, estimate_tokens, frame, dialect) > 0)
    return fit_values(sco, max(first_over - 1, 0))


def _overshoot(sco: SemanticContextObject, question: str, budget_tokens: int,
               estimate_tokens: Callable[[str], int], frame: Callable[[str], str],
               dialect: str) -> int:
    """Above 0 when the uncut prompt is past `budget * len(framed) // tokens`, core
    generation's bound, or the unframed text, which the runner measures for overflow, is
    over its budget."""
    text = "\n".join(render_sections(sco, dialect))
    framed = frame(text)
    bound = budget_tokens * len(framed) // max(estimate_tokens(framed), 1)
    prompt = build_sql_prompt(sco, question, dialect, max_chars=sys.maxsize)
    return max(len(prompt) - bound, estimate_tokens(text) - budget_tokens)


class CountingEmbedder:
    """The embedder as given, recording each text it embeds so the runner can meter it."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.texts = inner, list[str]()

    def embed_documents(self, texts: list[str]) -> Any:
        self.texts.extend(texts)
        if hasattr(self.inner, "embed_documents"):
            return self.inner.embed_documents(texts)
        return self.inner.encode(texts)


def without_denied(sco: SemanticContextObject,
                   is_denied: Callable[[str], bool]) -> SemanticContextObject:  # fmt: skip
    """The SCO with every denied column removed, and every fact and stated text that names
    one."""

    def keep(*columns: str) -> bool:
        return not any(is_denied(c) for c in columns)

    return sco.model_copy(update={
        "metrics": [m.model_copy(update={"description": _text_kept(m.description, keep)})
                    for m in sco.metrics],
        "physical_assets": [_asset_kept(a, keep) for a in sco.physical_assets],
        "entities": [_entity_kept(e, keep) for e in sco.entities],
        "governed_values": [g for g in sco.governed_values if keep(g.column)],
        "join_paths": [j for j in sco.join_paths if all(
            keep(p.left_column, p.right_column) for p in j.join_predicates)],
        "hierarchy_anchors": [h for h in sco.hierarchy_anchors if keep(h.column)],
        "column_matches": [m for m in sco.column_matches
                           if keep(m.column, m.alternative_column)],
        "result_shape": sco.result_shape and sco.result_shape.model_copy(update={
            "columns": [c for c in sco.result_shape.columns if keep(c)]}),
    })  # fmt: skip


Keep = Callable[..., bool]


def _asset_kept(asset: PhysicalAsset, keep: Keep) -> PhysicalAsset:
    """A key or a shared entity that names a denied column is dropped whole."""
    return asset.model_copy(update={
        "columns": [c for c in asset.columns if keep(c)],
        "definition": _text_kept(asset.definition, keep),
        "key_columns": asset.key_columns if keep(*asset.key_columns) else [],
        "shared_entities": [s.model_copy(update={"identity": _rules_kept(s.identity, keep)})
                            for s in asset.shared_entities if keep(*s.key_columns)],
    })


def _entity_kept(entity: ResolvedEntity, keep: Keep) -> ResolvedEntity:
    """The entity's identity goes when a key column is denied, and an ordering rule goes when
    a column it reads is denied."""
    properties = [_property_kept(p, keep) for p in entity.properties if keep(p.physical_column)]
    identity = entity.identity
    entity = entity.model_copy(update={
        "properties": properties, "description": _text_kept(entity.description, keep)})
    if not keep(*entity.key_columns, *(identity.key_columns if identity else ())):
        return entity.model_copy(update={
            "key_columns": [], "identity": None, "null_key_rows": None})
    return entity.model_copy(update={"identity": _rules_kept(identity, keep)})


def _rules_kept(identity: EntityIdentity | None, keep: Keep) -> EntityIdentity | None:
    """An ordering rule goes when a column it reads is denied."""
    if identity is None:
        return None
    return identity.model_copy(update={
        "attributes": tuple(a for a in identity.attributes if keep(*a.columns))})


def _property_kept(prop: ResolvedProperty, keep: Keep) -> ResolvedProperty:
    return prop.model_copy(update={
        "description": _text_kept(prop.description, keep),
        "constant_per": [c for c in prop.constant_per if keep(c)],
        "labels": [label for label in prop.labels
                   if keep(label.column, *_columns(label.via))]})  # fmt: skip


def _text_kept(text: str | None, keep: Keep) -> str | None:
    """A description or a definition goes whole when any word in it is a denied name."""
    return text if text is None or keep(*re.findall(r"\w+", text)) else None


def _columns(predicates: list[JoinPredicate]) -> list[str]:
    return [c for p in predicates for c in (p.left_column, p.right_column)]
