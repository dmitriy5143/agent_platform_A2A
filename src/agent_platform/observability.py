"""OpenTelemetry helpers for request logging and span correlation."""

from __future__ import annotations

import os
from threading import Lock
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Status, StatusCode

_OTEL_LOCK = Lock()
_OTEL_CONFIGURED = False


def configure_open_telemetry(service_name: str) -> trace.Tracer:
    """Initialize a tracer provider once per process."""
    global _OTEL_CONFIGURED

    with _OTEL_LOCK:
        if not _OTEL_CONFIGURED:
            provider = TracerProvider(
                resource=Resource.create(
                    {
                        "service.name": service_name,
                    }
                )
            )
            if os.getenv("OTEL_CONSOLE_EXPORTER_ENABLED", "false").lower() == "true":
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
            trace.set_tracer_provider(provider)
            _OTEL_CONFIGURED = True

    return trace.get_tracer(service_name)


def current_span_fields() -> dict[str, str]:
    """Return trace/span identifiers for the active span, if any."""
    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return {}
    return {
        "trace_id": format(span_context.trace_id, "032x"),
        "span_id": format(span_context.span_id, "016x"),
    }


def set_current_span_attributes(**attributes: Any) -> None:
    """Attach attributes to the active span."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)


def record_current_span_exception(exc: Exception) -> None:
    """Record an exception on the active span."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)))
