"""Done-when 1.2 at the benchmark seam: the core S provider fits its value lists to the
budget, so its text is within the budget at 4 characters per token and core generation's
prompt bound, the provider's own, leaves the prompt uncut. With no budget the provider
prunes nothing.
"""

from __future__ import annotations

import math
import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.connectors.duckdb import DuckDBConnector
from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.models.context import HierarchyAnchor, SemanticContextObject
from sema.pipeline.context import prune_to_sco
from sema.pipeline.context_fit import fitted
from showcase.ontology_query_benchmark.core_s_provider import CoreSContextProvider
from tests.unit.pipeline.test_sco_closure import Graph, Table

pytestmark = pytest.mark.unit

QUESTION = "How many crate rows are there per kind?"


def estimate(text: str) -> int:
    """Tokens at the provider's 4 characters per token."""
    return math.ceil(len(text) / 4)


def crates() -> Graph:
    kinds = tuple(f"K{i:03d}" for i in range(300))
    return Graph(tables=(Table("main", "crate", "Crate", ("crate_id", "kind_code")),),
                 codes={("main", "crate", "kind_code"): kinds})  # fmt: skip


def provider(graph: Graph, **budget: Any) -> CoreSContextProvider:
    made = CoreSContextProvider(MagicMock(), embedder=None, **budget)
    made.engine._run_query = graph.run_query  # type: ignore[method-assign]
    return made


def never(_: str) -> bool:
    return False


def test_with_a_budget_the_text_fits_and_core_generation_builds_the_uncut_prompt() -> None:
    dialect = DuckDBConnector.sql_dialect or ""
    unfitted = provider(crates())(QUESTION, never).text
    budget = estimate(unfitted) // 2
    fitting = provider(crates(), budget_tokens=budget)

    text = fitting(QUESTION, never).text

    sco = fitting.last_sco
    assert sco is not None and text == "\n".join(render_sections(sco, dialect))
    assert estimate(text) <= budget < estimate(unfitted)
    assert any(g.truncated for g in sco.governed_values) and "[truncated]" in text
    assert all(g.values for g in sco.governed_values)  # a cut list keeps what fits
    assert fitting.max_chars == budget * 4
    uncut = build_sql_prompt(sco, QUESTION, dialect, max_chars=len(unfitted) * 10)
    assert build_sql_prompt(sco, QUESTION, dialect, max_chars=fitting.max_chars) == uncut


def test_a_budget_the_context_already_fits_changes_nothing() -> None:
    unfitted = provider(crates())(QUESTION, never).text
    fitting = provider(crates(), budget_tokens=estimate(unfitted) * 4)

    assert fitting(QUESTION, never).text == unfitted
    assert fitting.last_sco is not None
    assert not any(g.truncated for g in fitting.last_sco.governed_values)


def test_a_provider_built_with_no_budget_prunes_nothing() -> None:
    graph = crates()
    made = provider(graph)
    engine = provider(graph).engine

    text = made(QUESTION, never).text

    expected = prune_to_sco(engine.retrieve(QUESTION))
    assert text == "\n".join(render_sections(expected, DuckDBConnector.sql_dialect or ""))
    assert made.last_sco is not None
    assert not any(getattr(g, "truncated", False) for g in made.last_sco.governed_values)


def test_an_anchor_member_list_over_the_budget_is_trimmed_until_the_text_fits() -> None:
    members = [f"M{i:04d}" for i in range(2000)]
    sco = SemanticContextObject(hierarchy_anchors=[HierarchyAnchor(
        code="KX", label="kind group", table="crate", column="kind_code",
        member_count=len(members) + 1, member_codes=members)])  # a capped list: no relation
    dialect = DuckDBConnector.sql_dialect or ""
    max_chars = len(build_sql_prompt(sco, QUESTION, dialect, max_chars=sys.maxsize)) // 2

    (cut,) = fitted(sco, QUESTION, max_chars, dialect).hierarchy_anchors

    kept = sco.model_copy(update={"hierarchy_anchors": [cut]})
    text = "\n".join(render_sections(kept, dialect))
    assert len(build_sql_prompt(kept, QUESTION, dialect, max_chars=sys.maxsize)) <= max_chars
    assert cut.truncated and cut.member_count == len(members) + 1 and cut.member_codes
    assert f"{len(cut.member_codes)} of {len(members) + 1} members" in text


def test_core_generations_bound_never_cuts_a_fitted_prompt() -> None:
    dialect = DuckDBConnector.sql_dialect or ""
    full = estimate(provider(crates())(QUESTION, never).text)

    over = []
    for budget in range(full // 3, full // 3 + 200):
        fitting = provider(crates(), budget_tokens=budget)
        text = fitting(QUESTION, never).text
        assert fitting.last_sco is not None and estimate(text) <= budget
        prompt = build_sql_prompt(fitting.last_sco, QUESTION, dialect, max_chars=sys.maxsize)
        if len(prompt) > budget * 4:
            over.append(budget)

    assert over == []
