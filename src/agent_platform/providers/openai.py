"""OpenAI-compatible upstream adapter."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator

import httpx

from agent_platform.errors import UpstreamRequestError, UpstreamStreamError
from agent_platform.models import ChatCompletionRequest, ProviderConfig
from agent_platform.providers.base import ProviderClient, UpstreamStream


class OpenAIProviderClient(ProviderClient):
    """Proxy requests to an OpenAI-compatible upstream."""

    async def complete(self, request: ChatCompletionRequest) -> dict:
        try:
            response = await self.client.post(
                "/chat/completions",
                json=request.openai_payload(),
                headers=self._headers(),
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise UpstreamRequestError(self._format_http_error(exc)) from exc
        return response.json()

    async def open_stream(self, request: ChatCompletionRequest) -> UpstreamStream:
        payload = request.openai_payload()
        payload["stream"] = True
        prepared = self.client.build_request(
            "POST",
            "/chat/completions",
            json=payload,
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
        return UpstreamStream(response=response, iterator=self._iter_stream(response))

    def _headers(self) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            **self.config.headers,
        }
        if self.config.api_key_env:
            api_key = os.getenv(self.config.api_key_env)
            if api_key:
                headers["authorization"] = f"Bearer {api_key}"
        return headers

    async def _iter_stream(self, response: httpx.Response) -> AsyncIterator[bytes]:
        try:
            async for chunk in response.aiter_raw():
                yield chunk
        except Exception as exc:
            raise UpstreamStreamError(self._format_http_error(exc)) from exc

    def _format_http_error(self, exc: httpx.HTTPError) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                payload = exc.response.json()
                return json.dumps(payload)
            except json.JSONDecodeError:
                return exc.response.text
        return str(exc)


def build_openai_client(config: ProviderConfig, client: httpx.AsyncClient) -> OpenAIProviderClient:
    """Factory used by the provider registry."""
    return OpenAIProviderClient(config, client)
