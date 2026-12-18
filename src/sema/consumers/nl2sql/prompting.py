"""SQL prompt construction from an SCO."""

from __future__ import annotations

from typing import Any

from sema.log import logger
from sema.consumers.nl2sql.anchor_member_utils import add_anchor_members_section
from sema.consumers.nl2sql.current_relations import current_relations
from sema.consumers.nl2sql.expansion_relations import add_expansion_section, expansion_chars
from sema.consumers.nl2sql.prompting_utils import (
    _add_ancestry_section,
    _add_dialect_notes,
    _add_entity_context_section,
    _add_governed_values_section,
    _add_join_section,
    _add_keys_and_entities_section,
    _add_metrics_section,
    _add_result_shape,
    _add_rules_and_question,
    _add_table_definitions,
    _add_tables_and_columns,
    _dialect_label,
)
from sema.models.context import SemanticContextObject


def build_sql_prompt(
    sco: SemanticContextObject,
    question: str,
    dialect: str = "databricks",
    max_chars: int = 12000,
) -> str:
    """Build constrained SQL generation prompt from an SCO.

    If the prompt exceeds max_chars, the column types drop first, then sections are
    dropped in a strict deterministic cut order until it fits. The expansion relations'
    lines sit outside `max_chars`, so they never cause a cut.
    """
    max_chars += expansion_chars(sco)
    for types in (True, False):
        prompt = "\n".join(_build_prompt_parts(sco, question, dialect, types))
        if len(prompt) <= max_chars:
            return prompt

    logger.warning(
        "Prompt exceeds budget ({} > {}), truncating",
        len(prompt), max_chars,
    )
    return _truncate_prompt(sco, question, dialect, max_chars)


def _build_prompt_parts(
    sco: SemanticContextObject,
    question: str,
    dialect: str = "databricks",
    types: bool = True,
) -> list[str]:
    """Build all prompt sections without truncation."""
    parts: list[str] = [
        f"You are a SQL expert for {_dialect_label(dialect)}. "
        "Generate a SQL query using ONLY the tables, columns, "
        "and values provided below. "
        "Do not use any table or column not listed.\n",
        *render_sections(sco, dialect, types),
    ]
    _add_rules_and_question(parts, question, _bare_name_exception(sco))
    return parts


def render_sections(
    sco: SemanticContextObject, dialect: str, types: bool = True,
) -> list[str]:
    """The context lines between the prompt's frame and its rules, untruncated."""
    parts: list[str] = []
    _add_entity_context_section(parts, sco)
    _add_tables_and_columns(parts, sco, define=True, facts=True, types=types)
    _add_table_definitions(parts, sco)
    _add_join_section(parts, sco)
    _add_keys_and_entities_section(parts, sco)
    _add_current_relations_section(parts, sco)
    add_expansion_section(parts, sco)
    _add_governed_values_section(parts, sco)
    add_anchor_members_section(parts, sco)
    _add_metrics_section(parts, sco)
    _add_ancestry_section(parts, sco)
    _add_result_shape(parts, sco)
    _add_dialect_notes(parts, dialect, _bare_name_exception(sco))
    return parts


def _add_current_relations_section(parts: list[str], sco: SemanticContextObject) -> None:
    """Each current relation beside its raw table, with a child's join to its root's; no cut
    removes it."""
    relations = current_relations(sco)
    if not relations:
        return
    roots = {r.root: r.name for r in relations if r.is_root}
    parts.append("\nCURRENT RELATIONS (each is defined for you: read it by its name alone):")
    parts.append("  Each has the same columns as its raw table. Unless the question asks for "
                 "history across versions, read the cur_* relation by its bare name instead of "
                 "the raw table.")
    for r in relations:
        key = ", ".join(r.key)
        if r.is_root:
            parts.append(f"  {r.name}: the row of {r.table} with the greatest {r.version} "
                         f"of each {key}")
            continue
        root = roots[r.root]
        pairs = zip(r.match[:-1], r.key, strict=True)
        on = " AND ".join(f"{r.name}.{c} = {root}.{k}" for c, k in pairs)
        parts.append(f"  {r.name}: the rows of {r.table} at the greatest {r.version} of each "
                     f"{key} in {r.root}; join {root} on {on}")


def _bare_name_exception(sco: SemanticContextObject) -> str:
    """The qualified-name rule's exception, stated only when a current relation compiles."""
    if not current_relations(sco):
        return ""
    return ", except for CURRENT RELATIONS, which are read by their bare name"


def _truncate_prompt(
    sco: SemanticContextObject,
    question: str,
    dialect: str,
    max_chars: int,
) -> str:
    """Truncate in strict order until prompt fits budget.

    Cut order: (1) definitions and anchor members, (2) counted column facts,
    (3) governed values, (4) hierarchy, (5) semantic annotations, (6) metrics,
    (7) column lists, (8) dialect notes. Each cut keeps every cut before it.
    """
    cuts: tuple[dict[str, Any], ...] = (
        {},  # `_build_with_cuts` renders no definition and no anchor member at any step
        {"facts": False},
        {"max_values": 5},
        {"max_values": None, "skip_values": True},
        {"skip_ancestry": True},
        {"annotate": False},
        {"skip_metrics": True},
        {"max_cols": 10},
        {"skip_dialect": True},
    )
    applied: dict[str, Any] = {}
    prompt = ""
    for cut in cuts:
        applied.update(cut)
        prompt = _build_with_cuts(sco, question, dialect, **applied)
        if len(prompt) <= max_chars:
            break
    return prompt


def _build_with_cuts(
    sco: SemanticContextObject,
    question: str,
    dialect: str,
    max_values: int | None = None,
    max_cols: int | None = None,
    annotate: bool = True,
    skip_values: bool = False,
    skip_ancestry: bool = False,
    skip_metrics: bool = False,
    skip_dialect: bool = False,
    facts: bool = True,
) -> str:
    """Build prompt with selective section omission; it never renders a definition or an
    anchor member."""
    parts: list[str] = [
        f"You are a SQL expert for {_dialect_label(dialect)}. "
        "Generate a SQL query using ONLY the tables, columns, "
        "and values provided below. "
        "Do not use any table or column not listed.\n",
    ]
    _add_entity_context_section(parts, sco)
    _add_tables_and_columns(
        parts, sco, max_cols=max_cols, annotate=annotate, facts=facts,
    )
    _add_join_section(parts, sco)
    _add_keys_and_entities_section(parts, sco)
    _add_current_relations_section(parts, sco)
    add_expansion_section(parts, sco)
    if not skip_values:
        _add_governed_values_section(
            parts, sco, max_values=max_values,
        )
    if not skip_metrics:
        _add_metrics_section(parts, sco)
    if not skip_ancestry:
        _add_ancestry_section(parts, sco)
    _add_result_shape(parts, sco)
    exception = _bare_name_exception(sco)
    if not skip_dialect:
        _add_dialect_notes(parts, dialect, exception)
    _add_rules_and_question(parts, question, exception)
    return "\n".join(parts)
