"""Shared request behavior helpers for mock providers."""

from __future__ import annotations

import os
from typing import Any


def extract_behavior(
    payload: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = payload.get("metadata") or {}
    mock_behavior = metadata.get("mock_behavior") or {}
    combined = dict(defaults or {})
    combined.update(mock_behavior)
    fail_after_chunks = combined.get("fail_after_chunks")
    return {
        "delay_ms": int(combined.get("delay_ms", 0)),
        "fail_before_first_byte": bool(combined.get("fail_before_first_byte", False)),
        "fail_after_chunks": int(fail_after_chunks) if fail_after_chunks not in (None, "") else None,
        "chunks": combined.get("chunks") or ["mock", " provider", " response"],
        "status_code": int(combined.get("status_code", 200)),
    }


def env_behavior_defaults() -> dict[str, Any]:
    chunks = os.getenv("MOCK_CHUNKS")
    return {
        "delay_ms": int(os.getenv("MOCK_DELAY_MS", "0")),
        "fail_before_first_byte": os.getenv("MOCK_FAIL_BEFORE_FIRST_BYTE", "false").lower()
        == "true",
        "fail_after_chunks": (
            int(os.getenv("MOCK_FAIL_AFTER_CHUNKS"))
            if os.getenv("MOCK_FAIL_AFTER_CHUNKS")
            else None
        ),
        "chunks": chunks.split("|") if chunks else None,
        "status_code": int(os.getenv("MOCK_STATUS_CODE", "200")),
    }
