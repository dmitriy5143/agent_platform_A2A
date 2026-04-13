"""Structured JSON logging helpers."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from agent_platform.observability import current_span_fields


request_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "request_context",
    default={},
)


class JsonFormatter(logging.Formatter):
    """Serialize log records as JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(request_context.get())
        payload.update(current_span_fields())
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(level: int = logging.INFO) -> None:
    """Install a JSON formatter for the root logger."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def bind_request_context(**fields: Any) -> None:
    """Attach fields to the per-request logging context."""
    current = dict(request_context.get())
    current.update(fields)
    request_context.set(current)


def get_request_context() -> dict[str, Any]:
    """Return a shallow copy of the active request context."""
    return dict(request_context.get())


def clear_request_context() -> None:
    """Clear per-request logging context."""
    request_context.set({})
