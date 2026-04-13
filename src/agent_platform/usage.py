"""Token, cost, and stream chunk helpers."""

from __future__ import annotations

import json
import re
from typing import Any

from agent_platform.models import ChatCompletionRequest, ProviderConfig


_TOKEN_PATTERN = re.compile(r"\S+")


def estimate_text_tokens(text: str) -> int:
    """Use a deterministic whitespace-based approximation when usage is absent."""
    if not text.strip():
        return 0
    return len(_TOKEN_PATTERN.findall(text))


def estimate_prompt_tokens(request: ChatCompletionRequest) -> int:
    parts: list[str] = [request.model]
    for message in request.messages:
        parts.append(message.role)
        parts.append(_stringify_content(message.content))
    return estimate_text_tokens(" ".join(parts))


def extract_usage(payload: dict[str, Any], request: ChatCompletionRequest) -> tuple[int, int]:
    usage = payload.get("usage") or {}
    prompt_tokens = int(
        usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
    )
    completion_tokens = int(
        usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    )
    if prompt_tokens == 0:
        prompt_tokens = estimate_prompt_tokens(request)
    if completion_tokens == 0:
        completion_tokens = estimate_text_tokens(extract_message_text(payload))
    return prompt_tokens, completion_tokens


def extract_message_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    contents: list[str] = []
    for choice in choices:
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            contents.append(content)
    return "".join(contents)


def extract_stream_text(chunk: bytes) -> str:
    text_parts: list[str] = []
    decoded = chunk.decode("utf-8", errors="ignore")
    for line in decoded.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                text_parts.append(content)
    return "".join(text_parts)


def calculate_request_cost(
    provider: ProviderConfig,
    input_tokens: int,
    output_tokens: int,
) -> float:
    return (
        (input_tokens / 1000.0) * provider.input_cost_per_1k_tokens
        + (output_tokens / 1000.0) * provider.output_cost_per_1k_tokens
    )


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(_stringify_content(item) for item in content)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    return str(content)
