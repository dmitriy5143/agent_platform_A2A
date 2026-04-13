"""FastAPI application for the gateway service."""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from opentelemetry.trace import Status, StatusCode

from agent_platform.auth import TokenAuthorizer
from agent_platform.config import load_gateway_config
from agent_platform.errors import (
    AuthorizationError,
    ConfigurationError,
    GuardrailViolationError,
    RoutingError,
    UpstreamRequestError,
)
from agent_platform.logging_utils import bind_request_context, clear_request_context, configure_logging
from agent_platform.mlflow_tracing import MLflowTracer
from agent_platform.models import AgentCard, ChatCompletionRequest, ProviderConfig, ProviderRegistrationRequest
from agent_platform.observability import (
    configure_open_telemetry,
    current_span_fields,
    record_current_span_exception,
    set_current_span_attributes,
)
from agent_platform.registry import AgentRegistry
from agent_platform.service import GatewayService, error_response, serialize_exception
from agent_platform.telemetry import TelemetryPublisher

logger = logging.getLogger(__name__)

ClientFactory = Callable[[ProviderConfig], httpx.AsyncClient]


def create_app(client_factory: ClientFactory | None = None) -> FastAPI:
    """Factory used by Uvicorn and tests."""
    configure_logging()
    tracer = configure_open_telemetry("agent-platform-gateway")
    config_path = os.getenv("APP_CONFIG_PATH", "config/providers.yaml")
    config = load_gateway_config(config_path)
    telemetry = TelemetryPublisher()
    mlflow_tracer = MLflowTracer()
    agent_registry = AgentRegistry()
    authorizer = TokenAuthorizer(config.security.auth)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service = GatewayService(
            config,
            telemetry,
            client_factory=client_factory,
            tracer=mlflow_tracer,
        )
        app.state.service = service
        app.state.telemetry = telemetry
        app.state.agent_registry = agent_registry
        yield
        await service.close()

    app = FastAPI(title="Agent Platform Gateway", lifespan=lifespan)

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        bind_request_context(request_id=request_id, path=request.url.path, method=request.method)
        started = time.perf_counter()

        with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
            bind_request_context(**current_span_fields())
            set_current_span_attributes(
                http_method=request.method,
                http_route=request.url.path,
                request_id=request_id,
            )
            response = None
            try:
                auth_context = authorizer.authorize(
                    request.url.path,
                    request.method,
                    request.headers.get("authorization"),
                )
                bind_request_context(
                    auth_scope=auth_context.scope,
                    auth_credential_id=auth_context.credential_id,
                )
                set_current_span_attributes(
                    auth_scope=auth_context.scope,
                    auth_credential_id=auth_context.credential_id,
                )
                request.state.auth_context = auth_context
                logger.info("Incoming request")
                response = await call_next(request)
                duration_seconds = time.perf_counter() - started
                duration_ms = round(duration_seconds * 1000, 3)
                outcome = "completed" if response.status_code < 400 else "handled_error"
                telemetry.record_http_request(
                    path=request.url.path,
                    method=request.method,
                    http_status_code=response.status_code,
                    duration_seconds=duration_seconds,
                    outcome=outcome,
                )
                set_current_span_attributes(
                    http_status_code=response.status_code,
                    http_response_duration_ms=duration_ms,
                )
                span.set_status(
                    Status(StatusCode.ERROR if response.status_code >= 500 else StatusCode.OK)
                )
                bind_request_context(http_status_code=response.status_code)
                logger.info(
                    "Request completed",
                    extra={
                        "extra_fields": {
                            "duration_ms": duration_ms,
                            "http_status_code": response.status_code,
                            "outcome": outcome,
                        }
                    },
                )
                response.headers["x-request-id"] = request_id
                return response
            except AuthorizationError as exc:
                duration_seconds = time.perf_counter() - started
                duration_ms = round(duration_seconds * 1000, 3)
                telemetry.record_http_request(
                    path=request.url.path,
                    method=request.method,
                    http_status_code=exc.status_code,
                    duration_seconds=duration_seconds,
                    outcome="handled_error",
                )
                telemetry.mark_auth_failure(request.url.path, request.method, exc.reason)
                set_current_span_attributes(
                    http_status_code=exc.status_code,
                    auth_failure_reason=exc.reason,
                    http_response_duration_ms=duration_ms,
                )
                span.set_status(Status(StatusCode.ERROR))
                bind_request_context(http_status_code=exc.status_code)
                logger.warning(
                    "Authorization failed",
                    extra={
                        "extra_fields": {
                            "duration_ms": duration_ms,
                            "http_status_code": exc.status_code,
                            "reason": exc.reason,
                        }
                    },
                )
                response = error_response(exc.status_code, str(exc), "authorization_error")
                response.headers["x-request-id"] = request_id
                return response
            except Exception as exc:
                duration_seconds = time.perf_counter() - started
                duration_ms = round(duration_seconds * 1000, 3)
                telemetry.record_http_request(
                    path=request.url.path,
                    method=request.method,
                    http_status_code=500,
                    duration_seconds=duration_seconds,
                    outcome="unhandled_error",
                )
                record_current_span_exception(exc)
                logger.exception(
                    "Unhandled request failure",
                    extra={"extra_fields": {"duration_ms": duration_ms, "http_status_code": 500}},
                )
                raise
            finally:
                clear_request_context()

    @app.exception_handler(ConfigurationError)
    async def configuration_error_handler(_: Request, exc: ConfigurationError) -> JSONResponse:
        return error_response(500, serialize_exception(exc), "configuration_error")

    @app.exception_handler(RoutingError)
    async def routing_error_handler(_: Request, exc: RoutingError) -> JSONResponse:
        return error_response(404, serialize_exception(exc), "routing_error")

    @app.exception_handler(UpstreamRequestError)
    async def upstream_request_error_handler(_: Request, exc: UpstreamRequestError) -> JSONResponse:
        return error_response(502, serialize_exception(exc), "upstream_request_error")

    @app.exception_handler(GuardrailViolationError)
    async def guardrail_violation_handler(_: Request, exc: GuardrailViolationError) -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "message": serialize_exception(exc),
                    "type": "guardrail_violation",
                    "categories": exc.categories,
                }
            },
            status_code=400,
        )

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready() -> Response:
        service = getattr(app.state, "service", None)
        if service is None:
            return JSONResponse({"status": "not_ready", "reason": "service_not_initialized"}, status_code=503)
        return JSONResponse(
            {
                "status": "ready",
                "providers": service.provider_registry.count(),
                "routes": service.provider_registry.routes_count(),
            }
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        payload, content_type = telemetry.render_latest()
        return Response(content=payload, media_type=content_type)

    @app.post("/v1/agents")
    async def register_agent(card: AgentCard):
        registry: AgentRegistry = app.state.agent_registry
        return registry.register(card)

    @app.get("/v1/agents")
    async def list_agents():
        registry: AgentRegistry = app.state.agent_registry
        return registry.list()

    @app.get("/v1/agents/{name}")
    async def get_agent(name: str):
        registry: AgentRegistry = app.state.agent_registry
        record = registry.get(name)
        if record is None:
            return error_response(404, f"Agent '{name}' is not registered.", "agent_not_found")
        return record

    @app.post("/v1/providers")
    async def register_provider(request: ProviderRegistrationRequest):
        service: GatewayService = app.state.service
        return await service.register_provider(request)

    @app.get("/v1/providers")
    async def list_providers():
        service: GatewayService = app.state.service
        return service.provider_registry.list()

    @app.get("/v1/providers/{name}")
    async def get_provider(name: str):
        service: GatewayService = app.state.service
        record = service.provider_registry.get(name)
        if record is None:
            return error_response(404, f"Provider '{name}' is not registered.", "provider_not_found")
        return record

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        logger.info("Received chat completion request", extra={"extra_fields": {"model": request.model}})
        service: GatewayService = app.state.service
        service.enforce_guardrails(request)
        if request.stream:
            return await service.handle_stream(request)
        return await service.handle_non_stream(request)

    return app


def main() -> None:
    """Run the gateway using environment configuration."""
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("agent_platform.main:create_app", host="0.0.0.0", port=port, factory=True)
