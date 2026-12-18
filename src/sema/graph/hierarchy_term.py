"""A hierarchy node written as a Term only when the graph does not hold it yet.

A Term the graph already holds keeps its label, source and embedding, so writing a
hierarchy changes no existing node. A new node is marked `embeddable = false`: the query
path reaches it through its label (lexical search) and `PARENT_OF`, not by vector.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sema.graph.loader import GraphLoader
from sema.graph.term_identity_utils import term_namespace


def write_hierarchy_term(
    loader: GraphLoader, *, code: str, label: str, vocabulary_name: str, source_schema: str,
) -> None:
    loader._run(
        "MERGE (t:Term {vocabulary_name: $vocabulary_name, code: $code}) "
        "ON CREATE SET t.id = $id, t.label = $label, t.source = 'dictionary_hierarchy', "
        "t.confidence = 1.0, t.resolved_at = $resolved_at, t.model_role = 'SOURCE', "
        "t.source_id = $source_schema, t.embeddable = false",
        vocabulary_name=term_namespace(vocabulary_name), code=code, label=label,
        id=str(uuid.uuid4()), resolved_at=datetime.now(UTC).isoformat(),
        source_schema=source_schema,
    )
