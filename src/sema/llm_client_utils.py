"""Helpers for LLMClient: token accounting, key normalization, structured-output support detection."""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from sema.models.protocols import JsonValue, LLMProtocol


def approx_tokens(char_count: int) -> int:
    """Rough English token estimate at ~4 chars per token."""
    return max(0, char_count // 4)


def try_usage_tokens(response: Any) -> tuple[int, int] | None:
    """Extract (prompt, completion) tokens from a langchain response."""
    usage = getattr(response, "usage_metadata", None) or getattr(
        response, "response_metadata", None,
    )
    if isinstance(usage, dict):
        prompt = (
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or usage.get("token_usage", {}).get("prompt_tokens")
        )
        completion = (
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("token_usage", {}).get("completion_tokens")
        )
        if prompt is not None and completion is not None:
            return int(prompt), int(completion)
    return None


def normalize_keys(obj: JsonValue) -> JsonValue:
    if isinstance(obj, dict):
        return {k.lower(): normalize_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_keys(item) for item in obj]
    return obj


class _StructuredProbe(BaseModel):
    ok: bool = True


def probe_structured_output(llm: LLMProtocol) -> bool:
    try:
        llm.with_structured_output(_StructuredProbe).invoke("Respond with ok=true")
        return True
    except Exception:
        return False


def resolve_structured_support(
    llm: LLMProtocol,
    use_structured_output: str,
) -> bool:
    has_method = hasattr(llm, "with_structured_output")
    mode = use_structured_output.lower().strip()
    if mode == "true":
        return has_method
    if mode == "false":
        return False
    if not has_method:
        return False
    return probe_structured_output(llm)


def content_text(content: Any) -> str:
    """A reply's text. A block list keeps only its text blocks, so a reasoning model's
    reasoning never reaches the JSON parser."""
    if isinstance(content, str):
        blocks = _serialized_blocks(content)
        return content if blocks is None else content_text(blocks)
    if not isinstance(content, list):
        return str(content)
    return "".join(
        item if isinstance(item, str) else str(item.get("text") or "")
        for item in content
        if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
    )


def _serialized_blocks(text: str) -> list[Any] | None:
    """The block list a client serialized to JSON text (databricks_langchain does), or None
    for any other text, a JSON array of other objects included."""
    if not text.lstrip().startswith("["):
        return None
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        return None
    kinds = {"text", "reasoning", "thinking", "redacted_thinking"}
    if not isinstance(items, list) or not items:
        return None
    if all(isinstance(i, dict) and i.get("type") in kinds for i in items):
        return items
    return None


def reply_text(response: Any) -> str:
    """A chat model reply's text, with any reasoning blocks dropped."""
    if not hasattr(response, "content"):
        return str(response)
    return content_text(response.content)
