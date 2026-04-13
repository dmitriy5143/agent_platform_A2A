"""Shared provider adapter primitives."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from agent_platform.models import ChatCompletionRequest, ProviderConfig


@dataclass
class UpstreamStream:
    """Live upstream response plus an async byte iterator."""

    response: httpx.Response
    iterator: AsyncIterator[bytes]

    async def close(self) -> None:
        await self.response.aclose()


class ProviderClient:
    """Interface implemented by concrete provider adapters."""

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    async def complete(self, request: ChatCompletionRequest) -> dict:
        raise NotImplementedError

    async def open_stream(self, request: ChatCompletionRequest) -> UpstreamStream:
        raise NotImplementedError

