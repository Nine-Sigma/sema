"""Done-when 1.2 at the benchmark seam: the core S provider fits its value lists to the
budget, so its text is within the budget by the harness's estimate and core generation's
prompt bound leaves the prompt uncut. With no budget the provider prunes nothing.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.connectors.duckdb import DuckDBConnector
from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from sema.models.context import HierarchyAnchor, SemanticContextObject
from sema.pipeline.context import prune_to_sco
from showcase.ontology_query_benchmark.core_generation import _prompt_budget
from showcase.ontology_query_benchmark.core_s_provider import (
    CoreSContextProvider,
    fitted,
)
from showcase.ontology_query_benchmark.sealed_set_utils import DialectFrame
from tests.unit.pipeline.test_sco_closure import Graph, Table

pytestmark = pytest.mark.unit

QUESTION = "How many crate rows are there per kind?"


def estimate(text: str) -> int:
    return math.ceil(len(text) / 3)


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
    fitting = provider(crates(), budget_tokens=budget, estimate_tokens=estimate)

    text = fitting(QUESTION, never).text

    sco = fitting.last_sco
    assert sco is not None and text == "\n".join(render_sections(sco, dialect))
    assert estimate(text) <= budget < estimate(unfitted)
    assert any(g.truncated for g in sco.governed_values) and "[truncated]" in text
    assert all(g.values for g in sco.governed_values)  # a cut list keeps what fits
    bound = _prompt_budget(SimpleNamespace(budget=budget, text=text, tokens=estimate(text)))
    uncut = build_sql_prompt(sco, QUESTION, dialect, max_chars=len(unfitted) * 10)
    assert build_sql_prompt(sco, QUESTION, dialect, max_chars=bound["max_prompt_chars"]) == uncut


def test_a_budget_the_context_already_fits_changes_nothing() -> None:
    unfitted = provider(crates())(QUESTION, never).text
    fitting = provider(crates(), budget_tokens=estimate(unfitted) * 4, estimate_tokens=estimate)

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
        member_count=len(members), member_codes=members)])  # fmt: skip
    dialect = DuckDBConnector.sql_dialect or ""
    budget = estimate("\n".join(render_sections(sco, dialect))) // 2

    (cut,) = fitted(sco, QUESTION, budget, estimate).hierarchy_anchors

    text = "\n".join(render_sections(sco.model_copy(update={"hierarchy_anchors": [cut]}),
                                     dialect))  # fmt: skip
    assert estimate(text) <= budget
    assert cut.truncated and cut.member_count == len(members) and cut.member_codes
    assert f"{len(cut.member_codes)} of {len(members)} members" in text


@dataclasses.dataclass(frozen=True)
class Built:
    text: str
    tokens: int = 0
    dialect: str = ""


@pytest.mark.parametrize("chars_per_token", [3, 4])
def test_with_a_frame_the_framed_bound_core_generation_computes_never_cuts_the_prompt(
    chars_per_token: int,
) -> None:
    def estimate(text: str) -> int:
        return math.ceil(len(text) / chars_per_token)

    dialect = DuckDBConnector.sql_dialect or ""
    harness = SimpleNamespace(context=SimpleNamespace(estimate_tokens=estimate))
    frame = DialectFrame(harness, lambda _: None, dialect).framed
    full = estimate(provider(crates())(QUESTION, never).text)

    over = []
    for budget in range(full // 3, full // 3 + 200):
        fitting = provider(crates(), budget_tokens=budget, estimate_tokens=estimate, frame=frame)
        text = fitting(QUESTION, never).text
        framed = DialectFrame(harness, lambda _, t=text: Built(t), dialect)(QUESTION)
        bound = _prompt_budget(SimpleNamespace(budget=budget, text=framed.text,
                                               tokens=framed.tokens))["max_prompt_chars"]
        assert fitting.last_sco is not None and estimate(text) <= budget
        prompt = build_sql_prompt(fitting.last_sco, QUESTION, dialect, max_chars=sys.maxsize)
        if len(prompt) > bound:
            over.append(budget)

    assert over == []
