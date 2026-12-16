"""Unit Q1: the core context fit, which arm S and the product query path share.

`fit_context` admits the most candidate tables whose filtered context fits `max_chars`, then
trims value lists; `fitted` trims value lists until the uncut prompt is within `max_chars`.
The caller's filter runs before every fit check, so a removed column never counts.
"""

from __future__ import annotations

import sys

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt
from sema.models.context import SemanticContextObject
from sema.pipeline.context import prune_to_sco
from tests.unit.query_path_env import bays, candidate_set, entity, values

pytestmark = pytest.mark.unit

QUESTION = "How many crates per bay?"
DIALECT = "databricks"
DENIED = f"{'serial_' * 3000}code"


def _without_denied(sco: SemanticContextObject) -> SemanticContextObject:
    return sco.model_copy(update={
        "physical_assets": [a.model_copy(update={"columns": [c for c in a.columns if c != DENIED]})
                            for a in sco.physical_assets],
        "entities": [e.model_copy(update={"properties": [
            p for p in e.properties if p.physical_column != DENIED]}) for e in sco.entities],
    })  # fmt: skip


def _prompt_chars(sco: SemanticContextObject) -> int:
    return len(build_sql_prompt(sco, QUESTION, DIALECT, max_chars=sys.maxsize))


def test_the_filter_runs_before_every_fit_check() -> None:
    from sema.pipeline.context_fit import fit_context

    found = candidate_set(QUESTION, *bays(11), entity("yard", 0.84, DENIED))
    budget = 2 * _prompt_chars(_without_denied(prune_to_sco(found, max_entities=12)))
    assert len(DENIED) > budget  # unfiltered, the twelfth table cannot fit

    unfiltered = fit_context(found, QUESTION, max_chars=budget, dialect=DIALECT)
    sco = fit_context(found, QUESTION, max_chars=budget, dialect=DIALECT,
                      sco_filter=_without_denied)  # fmt: skip

    assert "yard" not in [a.table for a in unfiltered.physical_assets]
    assert [a.table for a in sco.physical_assets][-1] == "yard"
    assert not any(DENIED in a.columns for a in sco.physical_assets)
    assert _prompt_chars(sco) <= budget


def test_fitted_trims_a_value_list_until_the_uncut_prompt_fits() -> None:
    from sema.pipeline.context_fit import fitted

    tables = bays(12, "crate_count")
    tables[0]["columns"].append({"property": "kind", "column": "kind",
                                 "semantic_type": "categorical", "data_type": "VARCHAR"})
    sco = prune_to_sco(candidate_set(QUESTION, *tables, *values("bay00", "kind", 5000)),
                       max_entities=12)  # fmt: skip
    assert _prompt_chars(sco) > 20_000

    cut = fitted(sco, QUESTION, 20_000, DIALECT)

    (kinds,) = cut.governed_values
    assert kinds.truncated and 0 < len(kinds.values) < 5000
    prompt = build_sql_prompt(cut, QUESTION, DIALECT, max_chars=sys.maxsize)
    assert len(prompt) <= 20_000 and prompt.count("type: VARCHAR") == 13
