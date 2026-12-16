"""Unit L2d, 2.3: join completeness. A statement that joins two stored tables, which exactly
one join path of two or more predicates connects, gets one repair hint per left-out
predicate's join, once per question; a resent statement is accepted. `cur_X` counts as X.
"""

from __future__ import annotations

import importlib
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.consumers.base import ConsumerDeps, ConsumerRequest
from sema.consumers.nl2sql.consumer import NL2SQLConsumer, SQLPlan
from sema.models.context import JoinPath, JoinPredicate, SemanticContextObject
from tests.unit.test_nl2sql_current_relations import CHILD, DIALECT, ROOT, grain_sco

pytestmark = pytest.mark.unit

T = "fixident.yard"
MISSING = "sail_rev.rev_no = sail_seam.rev_no"
K_ONLY = f"SELECT COUNT(*) FROM {T}.sail_rev AS r JOIN {T}.sail_seam AS s ON s.sail_no = r.sail_no"


def hints(sql: str, context: SemanticContextObject | None = None) -> list[str]:
    module = importlib.import_module("sema.consumers.nl2sql.join_completeness")
    current = importlib.import_module("sema.consumers.nl2sql.current_relations")
    context = context or grain_sco()
    return list(module.missing_join_predicates(
        sql, context, current.current_relations(context), DIALECT))


@pytest.mark.parametrize("sql", [
    K_ONLY,
    f"SELECT COUNT(*) FROM {ROOT} AS r JOIN {T}.sail_seam AS s ON s.sail_no = r.sail_no",
    f"SELECT COUNT(*) FROM {T}.sail_rev, {T}.sail_seam WHERE sail_seam.sail_no = sail_rev.sail_no",
])
def test_a_join_on_the_key_alone_gets_one_hint_naming_the_version(sql: str) -> None:
    found = hints(sql)

    assert len(found) == 1 and MISSING in found[0]


@pytest.mark.parametrize("sql", [
    f"{K_ONLY} AND s.rev_no = r.rev_no",
    f"SELECT COUNT(*) FROM {T}.sail_rev AS r JOIN {T}.sail_seam AS s ON s.sail_no = r.sail_no "
    "WHERE r.rev_no = s.rev_no",
    f"SELECT COUNT(*) FROM {T}.sail_rev JOIN {T}.sail_seam ON sail_seam.sail_no = "
    "sail_rev.sail_no AND sail_seam.rev_no = sail_rev.rev_no",
    f"SELECT COUNT(*) FROM {ROOT} AS r JOIN {CHILD} AS c ON c.sail_no = r.sail_no",
])
def test_a_join_on_the_key_and_the_version_or_of_two_current_relations_passes(sql: str) -> None:
    assert hints(sql) == []


def _two_paths() -> SemanticContextObject:
    context = grain_sco()
    other = JoinPath(from_table="sail_rev", to_table="sail_seam", confidence=0.9, join_predicates=[
        JoinPredicate(left_table="sail_rev", left_column="sail_no", right_table="sail_seam",
                      right_column="seam_no"),
        JoinPredicate(left_table="sail_rev", left_column="rev_no", right_table="sail_seam",
                      right_column="seam_len")])
    return context.model_copy(update={"join_paths": [*context.join_paths, other]})


@pytest.mark.parametrize("sql", [
    f"SELECT COUNT(*) FROM {T}.sail_rev JOIN {T}.sail_seam USING (sail_no)",
    f"SELECT COUNT(*) FROM {T}.sail_rev AS r WHERE EXISTS "
    f"(SELECT 1 FROM {T}.sail_seam AS s WHERE s.sail_no = r.sail_no)",
    f"SELECT COUNT(*) FROM {T}.sail_rev WHERE sail_no IN (SELECT sail_no FROM {T}.sail_seam)",
    f"SELECT COUNT(*) FROM {T}.sail_rev AS a JOIN {T}.sail_rev AS b ON a.sail_no = b.sail_no",
    f"SELECT COUNT(*) FROM {T}.sail_rev AS r JOIN {T}.bilge_log AS b ON b.log_no = r.sail_no",
    f"SELECT COUNT(*) FROM {T}.sail_rev AS r JOIN {T}.sail_note AS n ON n.sail_no = r.sail_no",
    f"WITH t AS (SELECT sail_no FROM {T}.sail_rev) "
    f"SELECT COUNT(*) FROM t JOIN {T}.sail_seam AS s ON s.sail_no = t.sail_no",
])
def test_the_shapes_the_check_leaves_alone_get_no_hint(sql: str) -> None:
    assert hints(sql) == []


def test_a_pair_with_two_stored_joins_gets_no_hint() -> None:
    assert hints(K_ONLY, _two_paths()) == []


def _plan(*replies: str, **consumer: Any) -> tuple[SQLPlan, MagicMock]:
    llm = MagicMock()
    llm.invoke.side_effect = [MagicMock(content=r) for r in replies]
    plan = NL2SQLConsumer(dialect=DIALECT, **consumer).plan(
        ConsumerRequest(question="How many seams?", operation="plan"), grain_sco(),
        ConsumerDeps(llm=llm))
    return plan, llm


def test_the_hint_is_given_once_and_the_resent_statement_is_accepted() -> None:
    plan, llm = _plan(K_ONLY, K_ONLY)

    assert [a.step for a in plan.history] == ["join", None]
    assert (plan.valid, plan.sql) == (True, K_ONLY)
    assert MISSING in "\n".join(m["content"] for m in llm.invoke.call_args_list[1].args[0])


def test_no_hint_is_given_when_no_repair_remains() -> None:
    plan, _ = _plan(K_ONLY, max_repairs=0)

    assert (plan.valid, [a.step for a in plan.history]) == (True, [None])


@pytest.mark.parametrize("max_repairs", [1, 2])
def test_a_hinted_statement_stands_when_every_later_reply_fails_validation(
    max_repairs: int,
) -> None:
    invalid = f"SELECT nope FROM {T}.sail_rev"

    plan, _ = _plan(K_ONLY, *[invalid] * max_repairs, max_repairs=max_repairs)

    assert [a.step for a in plan.history] == ["join", *["validation"] * max_repairs]
    assert (plan.valid, plan.sql, plan.errors) == (True, K_ONLY, [])


def test_a_hinted_statement_the_runtime_refuses_does_not_stand() -> None:
    llm = MagicMock()
    replies = (K_ONLY, f"SELECT nope FROM {T}.sail_rev")
    llm.invoke.side_effect = [MagicMock(content=r) for r in replies]
    runtime = MagicMock()
    runtime.explain.side_effect = RuntimeError("no such table")

    plan = NL2SQLConsumer(dialect=DIALECT, max_repairs=1).plan(
        ConsumerRequest(question="How many seams?", operation="plan"), grain_sco(),
        ConsumerDeps(llm=llm, sql_runtime=runtime))

    assert plan.valid is False and [a.step for a in plan.history] == ["join", "validation"]
