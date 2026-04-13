"""Gateway orchestration logic."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from fastapi.responses import JSONResponse, StreamingResponse

from agent_platform.errors import (
    AuthorizationError,
    GuardrailViolationError,
    RoutingError,
    UpstreamRequestError,
    UpstreamStreamError,
)
from agent_platform.guardrails import GuardrailEngine
from agent_platform.logging_utils import bind_request_context, clear_request_context, get_request_context
from agent_platform.mlflow_tracing import MLflowTracer
from agent_platform.models import (
    ChatCompletionRequest,
    GuardrailVerdict,
    GatewayConfig,
    ProviderConfig,
    ProviderRegistrationRequest,
    ProviderSelection,
    RegisteredProviderView,
)
from agent_platform.observability import record_current_span_exception, set_current_span_attributes
from agent_platform.providers import ProviderClient, UpstreamStream, create_provider_client
from agent_platform.registry import ProviderRegistry
from agent_platform.routing import Router
from agent_platform.telemetry import TelemetryPublisher
from agent_platform.usage import (
    calculate_request_cost,
    estimate_prompt_tokens,
    estimate_text_tokens,
    extract_stream_text,
    extract_usage,
)

logger = logging.getLogger(__name__)

ClientFactory = Callable[[ProviderConfig], httpx.AsyncClient]


class GatewayService:
    """Orchestrate routing, failover, upstream calls, and telemetry."""

    def __init__(
        self,
        config: GatewayConfig,
        telemetry: TelemetryPublisher,
        client_factory: ClientFactory | None = None,
        tracer: MLflowTracer | None = None,
    ) -> None:
        self.config = config
        self.telemetry = telemetry
        self.provider_registry = ProviderRegistry(config)
        self.router = Router(self.provider_registry)
        self.tracer = tracer or MLflowTracer()
        self.guardrails = GuardrailEngine(config.security.guardrails)
        self._client_factory = client_factory or self._default_client_factory
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._provider_clients: dict[str, ProviderClient] = {}
        for provider_view in self.provider_registry.list():
            self._attach_provider(provider_view.provider)

    async def close(self) -> None:
        for client in self._clients.values():
            await client.aclose()

    async def register_provider(
        self,
        request: ProviderRegistrationRequest,
    ) -> RegisteredProviderView:
        view = self.provider_registry.register(request.provider, strategy=request.strategy)
        existing_client = self._clients.pop(request.provider.name, None)
        if existing_client is not None:
            await existing_client.aclose()
        self._provider_clients.pop(request.provider.name, None)
        self._attach_provider(request.provider)
        return view

    def enforce_guardrails(self, request: ChatCompletionRequest) -> GuardrailVerdict:
        try:
            verdict = self.guardrails.assert_safe(request)
            bind_request_context(guardrail_status="passed")
            return verdict
        except GuardrailViolationError as exc:
            bind_request_context(guardrail_status="blocked")
            for category in exc.categories:
                self.telemetry.mark_guardrail_violation(category)
            logger.warning(
                "Guardrails blocked request",
                extra={"extra_fields": {"guardrail_categories": exc.categories}},
            )
            raise

    async def handle_non_stream(self, request: ChatCompletionRequest) -> JSONResponse:
        trace = self._start_llm_trace(request, stream=False)
        with self.telemetry.track_in_flight():
            try:
                selection, payload = await self._execute_non_stream(request, trace)
                trace.finish("FINISHED")
                return JSONResponse(
                    payload,
                    headers=self._selection_headers(selection),
                )
            except Exception:
                trace.finish("FAILED")
                raise

    async def handle_stream(self, request: ChatCompletionRequest) -> StreamingResponse:
        trace = self._start_llm_trace(request, stream=True)
        self.telemetry.in_flight.inc()
        try:
            selection, first_chunk, stream, request_started, ttft_seconds = await self._prepare_stream(
                request,
                trace,
            )
        except Exception:
            trace.finish("FAILED")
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
                ttft_seconds,
                trace,
                request_context_snapshot,
            ),
            media_type="text/event-stream",
            headers=self._selection_headers(selection),
        )

    async def _execute_non_stream(
        self,
        request: ChatCompletionRequest,
        trace: Any,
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
            trace.set_tags(
                {
                    "llm.model": request.model,
                    "llm.provider": selection.provider.name,
                    "llm.replica_group": selection.replica_group,
                    "llm.strategy": selection.strategy,
                }
            )
            started = time.perf_counter()
            try:
                payload = await self._provider_clients[selection.provider.name].complete(request)
                elapsed = time.perf_counter() - started
                self.provider_registry.mark_success(selection.provider.name, elapsed)
                input_tokens, output_tokens = extract_usage(payload, request)
                request_cost = calculate_request_cost(
                    selection.provider,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
                self.telemetry.mark_token_usage(
                    model=request.model,
                    provider=selection.provider.name,
                    replica_group=selection.replica_group,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
                self.telemetry.mark_request_cost(
                    model=request.model,
                    provider=selection.provider.name,
                    replica_group=selection.replica_group,
                    usd_cost=request_cost,
                )
                set_current_span_attributes(
                    llm_input_tokens=input_tokens,
                    llm_output_tokens=output_tokens,
                    llm_request_cost_usd=request_cost,
                )
                trace.log_metrics(
                    {
                        "latency_seconds": elapsed,
                        "input_tokens": float(input_tokens),
                        "output_tokens": float(output_tokens),
                        "request_cost_usd": request_cost,
                    }
                )
                logger.info(
                    "Non-stream request completed",
                    extra={
                        "extra_fields": {
                            "duration_ms": round(elapsed * 1000, 3),
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                            "request_cost_usd": round(request_cost, 8),
                        }
                    },
                )
                return selection, payload
            except UpstreamRequestError as exc:
                elapsed = time.perf_counter() - started
                self.provider_registry.mark_failure(selection.provider.name, str(exc))
                trace.set_tag("llm.last_error", str(exc))
                trace.log_metric("failed_attempt_latency_seconds", elapsed)
                logger.warning(
                    "Non-stream upstream failure",
                    extra={
                        "extra_fields": {
                            "attempt": attempt + 1,
                            "duration_ms": round(elapsed * 1000, 3),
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
        trace: Any,
    ) -> tuple[ProviderSelection, bytes, UpstreamStream, float, float]:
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
            trace.set_tags(
                {
                    "llm.model": request.model,
                    "llm.provider": selection.provider.name,
                    "llm.replica_group": selection.replica_group,
                    "llm.strategy": selection.strategy,
                }
            )
            request_started = time.perf_counter()
            stream: UpstreamStream | None = None
            try:
                stream = await self._provider_clients[selection.provider.name].open_stream(request)
                iterator = stream.iterator.__aiter__()
                first_chunk = await iterator.__anext__()
                stream.iterator = iterator
                ttft_seconds = time.perf_counter() - request_started
                self.telemetry.mark_first_byte(
                    request.model,
                    selection.provider.name,
                    selection.replica_group,
                    ttft_seconds,
                )
                trace.log_metric("ttft_seconds", ttft_seconds)
                logger.info(
                    "Streaming request connected",
                    extra={"extra_fields": {"ttft_ms": round(ttft_seconds * 1000, 3)}},
                )
                return selection, first_chunk, stream, request_started, ttft_seconds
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
                self.provider_registry.mark_failure(selection.provider.name, str(last_error))
                trace.set_tag("llm.last_error", str(last_error))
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
                self.provider_registry.mark_failure(selection.provider.name, str(exc))
                trace.set_tag("llm.last_error", str(exc))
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
        ttft_seconds: float,
        trace: Any,
        request_context_snapshot: dict[str, object],
    ) -> AsyncIterator[bytes]:
        first_byte_sent = False
        outcome = "completed"
        done_seen = False
        error_emitted = False
        first_chunk_text = extract_stream_text(first_chunk)
        output_text_parts = [first_chunk_text]
        estimated_output_tokens = estimate_text_tokens(first_chunk_text)
        stream_error_message: str | None = None
        bind_request_context(**request_context_snapshot)
        try:
            first_byte_sent = True
            done_seen = self._chunk_signals_done(first_chunk)
            yield first_chunk
            async for chunk in stream.iterator:
                done_seen = done_seen or self._chunk_signals_done(chunk)
                chunk_text = extract_stream_text(chunk)
                output_text_parts.append(chunk_text)
                estimated_output_tokens += estimate_text_tokens(chunk_text)
                yield chunk
        except UpstreamStreamError as exc:
            outcome = "stream_error"
            stream_error_message = str(exc)
            self.telemetry.mark_upstream_error(
                request.model,
                selection.provider.name,
                selection.replica_group,
                phase="after_first_byte",
            )
            record_current_span_exception(exc)
            trace.set_tag("llm.last_error", str(exc))
            logger.error(
                "Streaming upstream failed after first byte",
                extra={"extra_fields": {"error": str(exc)}},
            )
            error_emitted = True
            yield self._stream_error_event(str(exc))
        else:
            if first_byte_sent and not done_seen and not error_emitted:
                outcome = "stream_error"
                stream_error_message = "Upstream stream ended before completion sentinel."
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
                trace.set_tag("llm.last_error", stream_error_message)
                yield self._stream_error_event(stream_error_message)
        finally:
            await stream.close()
            elapsed = time.perf_counter() - request_started
            input_tokens = estimate_prompt_tokens(request)
            output_tokens = estimated_output_tokens
            request_cost = calculate_request_cost(
                selection.provider,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            self.telemetry.mark_token_usage(
                model=request.model,
                provider=selection.provider.name,
                replica_group=selection.replica_group,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            self.telemetry.mark_request_cost(
                model=request.model,
                provider=selection.provider.name,
                replica_group=selection.replica_group,
                usd_cost=request_cost,
            )
            if output_tokens > 0:
                tpot_seconds = max(elapsed - ttft_seconds, 0.0) / output_tokens
                self.telemetry.mark_tpot(
                    model=request.model,
                    provider=selection.provider.name,
                    replica_group=selection.replica_group,
                    seconds=tpot_seconds,
                )
                trace.log_metric("tpot_seconds", tpot_seconds)
            if outcome == "completed":
                self.provider_registry.mark_success(selection.provider.name, elapsed)
            else:
                self.provider_registry.mark_failure(
                    selection.provider.name,
                    stream_error_message or outcome,
                )
            if first_byte_sent:
                self.telemetry.mark_stream_duration(
                    model=request.model,
                    provider=selection.provider.name,
                    replica_group=selection.replica_group,
                    seconds=elapsed,
                    outcome=outcome,
                )
            set_current_span_attributes(
                llm_input_tokens=input_tokens,
                llm_output_tokens=output_tokens,
                llm_request_cost_usd=request_cost,
            )
            trace.log_metrics(
                {
                    "stream_duration_seconds": elapsed,
                    "input_tokens": float(input_tokens),
                    "output_tokens": float(output_tokens),
                    "request_cost_usd": request_cost,
                }
            )
            trace.set_tag("llm.outcome", outcome)
            logger.info(
                "Streaming request finished",
                extra={
                    "extra_fields": {
                        "duration_ms": round(elapsed * 1000, 3),
                        "outcome": outcome,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "request_cost_usd": round(request_cost, 8),
                    }
                },
            )
            self.telemetry.in_flight.dec()
            trace.finish("FINISHED" if outcome == "completed" else "FAILED")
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

    def _start_llm_trace(self, request: ChatCompletionRequest, stream: bool) -> Any:
        trace = self.tracer.start_run(
            run_name=f"llm-{request.model}",
            tags={
                "component": "gateway",
                "operation": "chat_completions",
                "stream": str(stream).lower(),
            },
            params={
                "model": request.model,
                "stream": stream,
                "message_count": len(request.messages),
            },
        )
        trace.log_metric("estimated_input_tokens", float(estimate_prompt_tokens(request)))
        return trace

    def _attach_provider(self, provider: ProviderConfig) -> None:
        client = self._client_factory(provider)
        self._clients[provider.name] = client
        self._provider_clients[provider.name] = create_provider_client(provider, client)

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
    if isinstance(
        exc,
        (
            AuthorizationError,
            GuardrailViolationError,
            UpstreamRequestError,
            UpstreamStreamError,
            RoutingError,
        ),
    ):
        return str(exc)
    return json.dumps({"message": str(exc)})
