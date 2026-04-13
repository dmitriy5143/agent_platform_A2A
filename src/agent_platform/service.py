"""Gateway orchestration logic."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable

import httpx
from fastapi.responses import JSONResponse, StreamingResponse

from agent_platform.errors import RoutingError, UpstreamRequestError, UpstreamStreamError
from agent_platform.logging_utils import bind_request_context, clear_request_context, get_request_context
from agent_platform.models import ChatCompletionRequest, GatewayConfig, ProviderConfig, ProviderSelection
from agent_platform.observability import record_current_span_exception, set_current_span_attributes
from agent_platform.providers import ProviderClient, UpstreamStream, create_provider_client
from agent_platform.routing import Router
from agent_platform.telemetry import TelemetryPublisher

logger = logging.getLogger(__name__)

ClientFactory = Callable[[ProviderConfig], httpx.AsyncClient]


class GatewayService:
    """Orchestrate routing, failover, upstream calls, and telemetry."""

    def __init__(
        self,
        config: GatewayConfig,
        telemetry: TelemetryPublisher,
        client_factory: ClientFactory | None = None,
    ) -> None:
        self.config = config
        self.telemetry = telemetry
        self.router = Router(config)
        self._client_factory = client_factory or self._default_client_factory
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._provider_clients: dict[str, ProviderClient] = {}
        for provider in config.providers:
            client = self._client_factory(provider)
            self._clients[provider.name] = client
            self._provider_clients[provider.name] = create_provider_client(provider, client)

    async def close(self) -> None:
        for client in self._clients.values():
            await client.aclose()

    async def handle_non_stream(self, request: ChatCompletionRequest) -> JSONResponse:
        with self.telemetry.track_in_flight():
            selection, payload = await self._execute_non_stream(request)
            return JSONResponse(
                payload,
                headers=self._selection_headers(selection),
            )

    async def handle_stream(self, request: ChatCompletionRequest) -> StreamingResponse:
        self.telemetry.in_flight.inc()
        try:
            selection, first_chunk, stream, request_started = await self._prepare_stream(request)
        except Exception:
            self.telemetry.in_flight.dec()
            raise
        request_context_snapshot = get_request_context()
        return StreamingResponse(
            self._relay_stream(
                request,
                selection,
                stream,
                first_chunk,
                request_started,
                request_context_snapshot,
            ),
            media_type="text/event-stream",
            headers=self._selection_headers(selection),
        )

    async def _execute_non_stream(
        self,
        request: ChatCompletionRequest,
    ) -> tuple[ProviderSelection, dict]:
        excluded: set[str] = set()
        last_error: Exception | None = None

        for attempt in range(2):
            try:
                selection = await self.router.choose_provider(
                    request.model,
                    exclude_provider_names=excluded,
                )
            except RoutingError:
                if last_error is not None:
                    raise last_error
                raise
            self.telemetry.mark_provider_selected(
                model=request.model,
                provider=selection.provider.name,
                replica_group=selection.replica_group,
                strategy=selection.strategy,
            )
            set_current_span_attributes(
                llm_model=request.model,
                llm_provider=selection.provider.name,
                llm_replica_group=selection.replica_group,
                llm_balancing_strategy=selection.strategy,
            )
            bind_request_context(
                model=request.model,
                provider=selection.provider.name,
                replica_group=selection.replica_group,
                strategy=selection.strategy,
            )
            started = time.perf_counter()
            try:
                payload = await self._provider_clients[selection.provider.name].complete(request)
                logger.info(
                    "Non-stream request completed",
                    extra={"extra_fields": {"duration_ms": round((time.perf_counter() - started) * 1000, 3)}},
                )
                return selection, payload
            except UpstreamRequestError as exc:
                logger.warning(
                    "Non-stream upstream failure",
                    extra={
                        "extra_fields": {
                            "attempt": attempt + 1,
                            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                            "error": str(exc),
                        }
                    },
                )
                record_current_span_exception(exc)
                self.telemetry.mark_upstream_error(
                    request.model,
                    selection.provider.name,
                    selection.replica_group,
                    phase="before_first_byte",
                )
                last_error = exc
                excluded.add(selection.provider.name)

        raise last_error or UpstreamRequestError("No provider could satisfy the request.")

    async def _prepare_stream(
        self,
        request: ChatCompletionRequest,
    ) -> tuple[ProviderSelection, bytes, UpstreamStream, float]:
        excluded: set[str] = set()
        last_error: Exception | None = None

        for attempt in range(2):
            try:
                selection = await self.router.choose_provider(
                    request.model,
                    exclude_provider_names=excluded,
                )
            except RoutingError:
                if last_error is not None:
                    raise last_error
                raise
            self.telemetry.mark_provider_selected(
                model=request.model,
                provider=selection.provider.name,
                replica_group=selection.replica_group,
                strategy=selection.strategy,
            )
            set_current_span_attributes(
                llm_model=request.model,
                llm_provider=selection.provider.name,
                llm_replica_group=selection.replica_group,
                llm_balancing_strategy=selection.strategy,
            )
            bind_request_context(
                model=request.model,
                provider=selection.provider.name,
                replica_group=selection.replica_group,
                strategy=selection.strategy,
            )
            request_started = time.perf_counter()
            stream: UpstreamStream | None = None
            try:
                stream = await self._provider_clients[selection.provider.name].open_stream(request)
                iterator = stream.iterator.__aiter__()
                first_chunk = await iterator.__anext__()
                stream.iterator = iterator
                self.telemetry.mark_first_byte(
                    request.model,
                    selection.provider.name,
                    selection.replica_group,
                    time.perf_counter() - request_started,
                )
                logger.info("Streaming request connected")
                return selection, first_chunk, stream, request_started
            except StopAsyncIteration:
                if stream is not None:
                    await stream.close()
                self.telemetry.mark_upstream_error(
                    request.model,
                    selection.provider.name,
                    selection.replica_group,
                    phase="before_first_byte",
                )
                logger.warning(
                    "Streaming upstream closed before first byte",
                    extra={"extra_fields": {"attempt": attempt + 1}},
                )
                last_error = UpstreamRequestError(
                    "Upstream stream closed before any content was produced."
                )
                record_current_span_exception(last_error)
                excluded.add(selection.provider.name)
            except (UpstreamRequestError, UpstreamStreamError) as exc:
                if stream is not None:
                    await stream.close()
                self.telemetry.mark_upstream_error(
                    request.model,
                    selection.provider.name,
                    selection.replica_group,
                    phase="before_first_byte",
                )
                logger.warning(
                    "Streaming upstream failed before first byte",
                    extra={"extra_fields": {"attempt": attempt + 1, "error": str(exc)}},
                )
                record_current_span_exception(exc)
                last_error = exc
                excluded.add(selection.provider.name)

        raise last_error or UpstreamRequestError("No provider could satisfy the streaming request.")

    async def _relay_stream(
        self,
        request: ChatCompletionRequest,
        selection: ProviderSelection,
        stream: UpstreamStream,
        first_chunk: bytes,
        request_started: float,
        request_context_snapshot: dict[str, object],
    ) -> AsyncIterator[bytes]:
        first_byte_sent = False
        outcome = "completed"
        done_seen = False
        error_emitted = False
        bind_request_context(**request_context_snapshot)
        try:
            first_byte_sent = True
            done_seen = self._chunk_signals_done(first_chunk)
            yield first_chunk
            async for chunk in stream.iterator:
                done_seen = done_seen or self._chunk_signals_done(chunk)
                yield chunk
        except UpstreamStreamError as exc:
            outcome = "stream_error"
            self.telemetry.mark_upstream_error(
                request.model,
                selection.provider.name,
                selection.replica_group,
                phase="after_first_byte",
            )
            record_current_span_exception(exc)
            logger.error(
                "Streaming upstream failed after first byte",
                extra={"extra_fields": {"error": str(exc)}},
            )
            error_emitted = True
            yield self._stream_error_event(str(exc))
        else:
            if first_byte_sent and not done_seen and not error_emitted:
                outcome = "stream_error"
                self.telemetry.mark_upstream_error(
                    request.model,
                    selection.provider.name,
                    selection.replica_group,
                    phase="after_first_byte",
                )
                logger.error(
                    "Streaming upstream ended without completion sentinel",
                    extra={"extra_fields": {"error": "missing_done_sentinel"}},
                )
                yield self._stream_error_event("Upstream stream ended before completion sentinel.")
        finally:
            await stream.close()
            elapsed = time.perf_counter() - request_started
            if first_byte_sent:
                self.telemetry.mark_stream_duration(
                    model=request.model,
                    provider=selection.provider.name,
                    replica_group=selection.replica_group,
                    seconds=elapsed,
                    outcome=outcome,
                )
            logger.info(
                "Streaming request finished",
                extra={
                    "extra_fields": {
                        "duration_ms": round(elapsed * 1000, 3),
                        "outcome": outcome,
                    }
                },
            )
            self.telemetry.in_flight.dec()
            clear_request_context()

    def _selection_headers(self, selection: ProviderSelection) -> dict[str, str]:
        return {
            "x-provider-name": selection.provider.name,
            "x-replica-group": selection.replica_group,
            "x-balancing-strategy": selection.strategy,
        }

    def _stream_error_event(self, message: str) -> bytes:
        payload = {
            "error": {
                "message": message,
                "type": "upstream_stream_error",
            }
        }
        return f"data: {json.dumps(payload)}\n\n".encode("utf-8")

    def _chunk_signals_done(self, chunk: bytes) -> bool:
        return b"data: [DONE]" in chunk

    def _default_client_factory(self, provider: ProviderConfig) -> httpx.AsyncClient:
        connect_timeout = min(provider.timeout, float(os.getenv("UPSTREAM_CONNECT_TIMEOUT_SECONDS", "10")))
        pool_timeout = min(provider.timeout, float(os.getenv("UPSTREAM_POOL_TIMEOUT_SECONDS", "5")))
        limits = httpx.Limits(
            max_connections=int(os.getenv("UPSTREAM_MAX_CONNECTIONS", "100")),
            max_keepalive_connections=int(os.getenv("UPSTREAM_MAX_KEEPALIVE_CONNECTIONS", "20")),
            keepalive_expiry=float(os.getenv("UPSTREAM_KEEPALIVE_EXPIRY_SECONDS", "30")),
        )
        return httpx.AsyncClient(
            base_url=provider.base_url.rstrip("/"),
            timeout=httpx.Timeout(
                connect=connect_timeout,
                read=provider.timeout,
                write=provider.timeout,
                pool=pool_timeout,
            ),
            limits=limits,
        )


def error_response(status_code: int, message: str, error_type: str) -> JSONResponse:
    """Create an OpenAI-like error payload."""
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": error_type,
            }
        },
        status_code=status_code,
    )


def serialize_exception(exc: Exception) -> str:
    """Flatten nested upstream errors for API responses."""
    if isinstance(exc, (UpstreamRequestError, UpstreamStreamError, RoutingError)):
        return str(exc)
    return json.dumps({"message": str(exc)})
