"""Arm S on main's query path: the core provider in the warehouse's dialect and core
generation's question loop. `--s-core` needs only the graph; without it the runner keeps
the library provider.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from sema.consumers.nl2sql.prompting import build_sql_prompt, render_sections
from showcase.ontology_query_benchmark import (
    core_generation,
    core_s_provider,
    runner,
    runner_live_utils,
    sema_live,
)
from tests.unit.ontology_query_benchmark.conftest import PROFILE_PATH, write_settings
from tests.unit.ontology_query_benchmark.runner_env import s_provider
from tests.unit.ontology_query_benchmark.test_core_s_value_budget import (
    QUESTION,
    crates,
    estimate,
    never,
)

pytestmark = pytest.mark.unit


def _dialects(monkeypatch: pytest.MonkeyPatch, **options: Any) -> tuple[str, set[str]]:
    """The provider's text and every dialect it rendered or measured a prompt in."""
    seen: set[str] = set()
    render, prompt = render_sections, build_sql_prompt

    def render_spy(sco: Any, dialect: str) -> Any:
        seen.add(dialect)
        return render(sco, dialect)

    def prompt_spy(sco: Any, question: str, dialect: str, **kwargs: Any) -> Any:
        seen.add(dialect)
        return prompt(sco, question, dialect, **kwargs)

    monkeypatch.setattr(core_s_provider, "render_sections", render_spy)
    monkeypatch.setattr(core_s_provider, "build_sql_prompt", prompt_spy)
    made = core_s_provider.CoreSContextProvider(MagicMock(), **options)
    made.engine._run_query = crates().run_query  # type: ignore[method-assign]
    return made(QUESTION, never).text, seen


def _cut_budget(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A budget at half the unfitted text, so the fit bisects the value lists."""
    unfitted, _ = _dialects(monkeypatch)
    return {"budget_tokens": estimate(unfitted) // 2, "estimate_tokens": estimate}


def test_the_default_dialect_keeps_the_duckdb_output(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = _cut_budget(monkeypatch)
    text, seen = _dialects(monkeypatch, **budget)
    named, _ = _dialects(monkeypatch, dialect="duckdb", **budget)
    assert seen == {"duckdb"} and text == named


def test_a_named_dialect_reaches_the_render_and_the_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = _cut_budget(monkeypatch)
    _, seen = _dialects(monkeypatch, dialect="databricks", **budget)
    assert seen == {"databricks"}


def _argv(frozen: Path, tmp_path: Path, *extra: str) -> list[str]:
    return ["--profile", str(PROFILE_PATH), "--frozen", str(frozen),
            "--run-dir", str(tmp_path / "run"), "--arms", "S", "--ids", "R01", "--reps", "1",
            "--settings", str(write_settings(tmp_path)), *extra]  # fmt: skip


def _patch_run(monkeypatch: pytest.MonkeyPatch, events: list[Any]) -> list[dict[str, Any]]:
    """Clients and `run` replaced; each call's runtimes and question loops are kept."""
    calls: list[dict[str, Any]] = []

    def run(slots: Any, questions: Any, runtimes: Any, *_: Any, **kwargs: Any) -> Any:
        calls.append({"runtimes": runtimes, "run_question": kwargs.get("run_question")})
        return {"outcomes": {}}

    def live_clients(harness: Any, arms: list[str], *_: Any) -> tuple[Any, Any]:
        events.append("clients")
        return MagicMock(), {arm: MagicMock() for arm in arms}

    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(runner, "live_clients", live_clients)
    monkeypatch.setattr(runner, "require_clean_process", lambda *_: events.append("clean"))
    return calls


class _Provider:
    def __init__(self, driver: Any, **options: Any) -> None:
        self.driver, self.options, self.dialect = driver, options, options.get("dialect")


class _Generation:
    def __init__(self, harness: Any, provider: Any, dialect: str) -> None:
        self.provider, self.dialect = provider, dialect

    def run_question(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {}


def _patch_core(monkeypatch: pytest.MonkeyPatch, events: list[Any]) -> SimpleNamespace:
    live = SimpleNamespace(workspace=object(), embedder=object(), driver=object())

    def load_sidecar(path: Path, root: Path) -> Any:
        events.append(("sidecar", path.name))
        return SimpleNamespace(sql_dialect="databricks")

    def pinned_workspace(routing: Any) -> Any:
        events.append("workspace")
        return live.workspace

    @contextmanager
    def neo4j_driver(uri: str) -> Iterator[Any]:
        events.append(uri)
        yield live.driver
        events.append("closed")

    monkeypatch.setattr(runner_live_utils, "load_sidecar", load_sidecar)
    monkeypatch.setattr(sema_live, "pinned_workspace", pinned_workspace)
    monkeypatch.setattr(sema_live, "embedder", lambda workspace, routing: (
        live.embedder if workspace is live.workspace else None))
    monkeypatch.setattr(sema_live, "neo4j_driver", neo4j_driver)
    monkeypatch.setattr(core_s_provider, "CoreSContextProvider", _Provider)
    monkeypatch.setattr(core_generation, "CoreGeneration", _Generation)
    return live


def test_s_core_runs_the_core_provider_in_the_sidecar_dialect_with_its_question_loop(
    frozen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[Any] = []
    calls, live = _patch_run(monkeypatch, events), _patch_core(monkeypatch, events)
    argv = _argv(frozen, tmp_path, "--s-core", "--neo4j-uri", "bolt://localhost:1",
                 "--budget-tokens", "2500")  # fmt: skip

    assert runner.main(argv) == 0

    assert events == ["clean", ("sidecar", "sidecar.json"), "workspace", "bolt://localhost:1",
                      "clients", "closed"]  # fmt: skip
    [call] = calls
    provider = call["runtimes"]["S"].context.provider
    assert isinstance(provider, _Provider) and provider.driver is live.driver
    options = provider.options
    assert options["embedder"] is live.embedder and options["budget_tokens"] == 2500
    assert options["dialect"] == "databricks"
    assert options["estimate_tokens"].__name__ == "estimate_tokens"
    loop = call["run_question"]["S"].__self__
    assert isinstance(loop, _Generation)
    assert loop.provider is provider and loop.dialect == "databricks"


def test_s_core_without_a_graph_is_refused_before_any_client(
    frozen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[Any] = []
    calls = _patch_run(monkeypatch, events)
    with pytest.raises(ValueError, match="--s-core needs --neo4j-uri"):
        runner.main(_argv(frozen, tmp_path, "--s-core"))
    assert events == [] and calls == []


def test_without_the_flag_arm_s_keeps_the_library_provider(
    frozen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[Any] = []
    calls = _patch_run(monkeypatch, events)
    legacy = s_provider()

    @contextmanager
    def open_live_provider(*_: Any, **__: Any) -> Iterator[Any]:
        yield legacy

    monkeypatch.setattr(runner_live_utils, "open_live_provider", open_live_provider)
    argv = _argv(frozen, tmp_path, "--neo4j-uri", "bolt://localhost:1", "--s-manifest", "m.json",
                 "--s-projection", "p.json", "--s-projection-receipt", "r.json")  # fmt: skip
    assert runner.main(argv) == 0
    [call] = calls
    assert call["runtimes"]["S"].context.provider is legacy and call["run_question"] is None
