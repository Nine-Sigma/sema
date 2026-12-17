"""No Databricks profile name or host reaches a log or an error SEMA prints (S1).

The Databricks SDK logs ``loading <profile> profile from <file>`` at INFO and appends its
``Config: host=..., profile=...`` debug string to an auth error. The CLI forwards stdlib
INFO to its log, so the SDK's INFO is held back there, and the auth error SEMA raises names
the settings to check but carries neither the SDK's text nor its chained cause.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from unittest.mock import patch

import pytest

from sema.cli import cli
from sema.cli_factories import DatabricksProviderAuthError, _force_databricks_auth
from sema.log import logger

pytestmark = pytest.mark.unit

PROFILE = "synthetic-profile"
HOST = "synthetic-workspace.example.test"
SDK_TEXT = f"default auth: cannot configure. Config: host=https://{HOST}, profile={PROFILE}"


@pytest.fixture
def logged() -> Iterator[list[str]]:
    root, sdk = logging.getLogger(), logging.getLogger("databricks.sdk")
    saved = (root.handlers[:], root.level, sdk.level)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        yield lines
    finally:
        logger.remove(sink)
        root.handlers[:], _, _ = saved
        root.setLevel(saved[1])
        sdk.setLevel(saved[2])


def test_the_cli_holds_back_the_sdk_profile_line(logged: list[str]) -> None:
    assert cli.callback is not None
    cli.callback()

    logging.getLogger("databricks.sdk.config").info(f"loading {PROFILE} profile from cfg")
    logging.getLogger("databricks.sdk.config").warning("a synthetic sdk warning")

    text = "".join(logged)
    assert PROFILE not in text
    assert "a synthetic sdk warning" in text


def test_an_auth_failure_names_no_profile_or_host() -> None:
    with patch("databricks.sdk.WorkspaceClient", side_effect=ValueError(SDK_TEXT)):
        with pytest.raises(DatabricksProviderAuthError) as raised:
            _force_databricks_auth()

    message = str(raised.value)
    assert PROFILE not in message and HOST not in message, message
    assert "DATABRICKS_CONFIG_PROFILE" in message and "ValueError" in message
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
