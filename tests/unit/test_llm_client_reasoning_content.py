import json
from unittest.mock import MagicMock

import pytest

from sema.consumers.nl2sql.consumer import _extract_sql
from sema.consumers.nl2sql.synthesize import synthesize_results
from sema.llm_client import LLMClient, LLMStageError, TableSummary
from sema.llm_client_utils import content_text
from sema.log import logger

pytestmark = pytest.mark.unit


def _client(content: object) -> LLMClient:
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = Exception("structured output failed")
    llm.with_structured_output.return_value = structured
    llm.invoke.return_value = MagicMock(content=content)
    return LLMClient(llm, retry_max_attempts=1, use_structured_output="true")


def test_a_reasoning_reply_parses_from_its_text_blocks_only() -> None:
    client = _client([
        {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": 'maybe {"entity_name": "Wrong"}'},
        ]},
        {"type": "text", "text": '{"entity_name": "Patient"}'},
    ])
    assert client.invoke("prompt", TableSummary).entity_name == "Patient"
    assert client.last_path == "plain_invoke"


def test_a_block_list_serialized_to_json_text_parses_from_its_text_blocks() -> None:
    blocks = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "{}"}]},
        {"type": "text", "text": '{"entity_name": "Patient"}'},
    ]
    client = _client(json.dumps(blocks))
    assert client.invoke("prompt", TableSummary).entity_name == "Patient"


def test_a_json_array_reply_that_is_not_a_block_list_stays_as_it_is() -> None:
    reply = '[{"type": "Patient", "name": "a"}]'
    assert content_text(reply) == reply


def test_a_text_block_with_no_text_adds_nothing() -> None:
    client = _client([{"type": "text", "text": None}, '{"entity_name": "Patient"}'])
    assert client.invoke("prompt", TableSummary).entity_name == "Patient"


def test_string_blocks_join_in_order() -> None:
    client = _client(['{"entity_name": ', '"Patient"}'])
    assert client.invoke("prompt", TableSummary).entity_name == "Patient"


def test_an_exhausted_chain_logs_every_step_at_warning() -> None:
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        with pytest.raises(LLMStageError):
            _client("no json here").invoke(
                "prompt", TableSummary, table_ref="t", stage_name="L2 stage_b",
            )
    finally:
        logger.remove(sink)
    assert any("structured_output" in m and "plain_invoke" in m for m in messages)


def _reasoning_reply(text: str) -> MagicMock:
    blocks = [{"type": "reasoning", "summary": []}, {"type": "text", "text": text}]
    return MagicMock(content=json.dumps(blocks))


def test_generated_sql_comes_from_the_text_block_of_a_reasoning_reply() -> None:
    assert _extract_sql(_reasoning_reply("```sql\nSELECT 1\n```")) == "SELECT 1"


def test_a_synthesized_answer_is_the_text_block_of_a_reasoning_reply() -> None:
    llm = MagicMock()
    llm.invoke.return_value = _reasoning_reply("Two rows.")
    assert synthesize_results("q", "SELECT 1", {"row_count": 2}, llm) == "Two rows."
