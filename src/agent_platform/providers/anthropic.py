"""Anthropic adapter that normalizes responses into OpenAI-compatible shapes."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from agent_platform.errors import UpstreamRequestError, UpstreamStreamError
from agent_platform.models import ChatCompletionRequest, ProviderConfig
from agent_platform.providers.base import ProviderClient, UpstreamStream


class AnthropicProviderClient(ProviderClient):
    """Adapt Anthropic's messages API to the gateway contract."""

    async def complete(self, request: ChatCompletionRequest) -> dict:
        try:
            response = await self.client.post(
                "/messages",
                json=self._anthropic_payload(request, stream=False),
                headers=self._headers(),
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise UpstreamRequestError(self._format_http_error(exc)) from exc
        return self._normalize_message_response(response.json(), request.model)

    async def open_stream(self, request: ChatCompletionRequest) -> UpstreamStream:
        prepared = self.client.build_request(
            "POST",
            "/messages",
            json=self._anthropic_payload(request, stream=True),
            headers=self._headers(),
        )
        try:
            response = await self.client.send(prepared, stream=True)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            raise UpstreamRequestError(self._format_http_error(exc)) from exc
        except httpx.HTTPError as exc:
            raise UpstreamRequestError(self._format_http_error(exc)) from exc
        return UpstreamStream(
            response=response,
            iterator=self._iter_stream(response, request.model),
        )

    def _anthropic_payload(self, request: ChatCompletionRequest, stream: bool) -> dict[str, Any]:
        source = request.openai_payload()
        messages = [
            message
            for message in source["messages"]
            if message["role"] in {"user", "assistant"}
        ]
        system_prompts = [
            message["content"]
            for message in source["messages"]
            if message["role"] == "system"
        ]
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": source.get("max_tokens", 256),
            "stream": stream,
        }
        if system_prompts:
            payload["system"] = "\n".join(str(item) for item in system_prompts)
        if "temperature" in source:
            payload["temperature"] = source["temperature"]
        if "metadata" in source:
            payload["metadata"] = source["metadata"]
        return payload

    def _normalize_message_response(self, payload: dict[str, Any], model: str) -> dict[str, Any]:
        content = "".join(
            block.get("text", "")
            for block in payload.get("content", [])
            if block.get("type") == "text"
        )
        usage = payload.get("usage", {})
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        return {
            "id": payload.get("id", "anthropic-response"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": self._map_finish_reason(payload.get("stop_reason")),
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def _headers(self) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            **self.config.headers,
        }
        if self.config.api_key_env:
            api_key = os.getenv(self.config.api_key_env)
            if api_key:
                headers["x-api-key"] = api_key
        return headers

    async def _iter_stream(self, response: httpx.Response, model: str) -> AsyncIterator[bytes]:
        current_event = ""
        message_id = "anthropic-stream"
        try:
            async for line in response.aiter_lines():
                if not line:
                    continue
                if line.startswith("event: "):
                    current_event = line[7:]
                    continue
                if not line.startswith("data: "):
                    continue

                payload = json.loads(line[6:])
                if current_event == "message_start":
                    message_id = payload.get("message", {}).get("id", message_id)
                elif current_event == "content_block_delta":
                    delta = payload.get("delta", {})
                    text = delta.get("text", "")
                    if text:
                        chunk = {
                            "id": message_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                elif current_event == "message_stop":
                    chunk = {
                        "id": message_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
        except Exception as exc:
            raise UpstreamStreamError(self._format_http_error(exc)) from exc

    def _map_finish_reason(self, stop_reason: str | None) -> str | None:
        if stop_reason in {None, "end_turn"}:
            return "stop"
        if stop_reason == "max_tokens":
            return "length"
        return stop_reason

    def _format_http_error(self, exc: Exception) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                payload = exc.response.json()
                return json.dumps(payload)
            except json.JSONDecodeError:
                return exc.response.text
        return str(exc)


def build_anthropic_client(
    config: ProviderConfig,
    client: httpx.AsyncClient,
) -> AnthropicProviderClient:
    """Factory used by the provider registry."""
    return AnthropicProviderClient(config, client)
