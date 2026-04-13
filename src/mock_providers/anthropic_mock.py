"""Anthropic-like mock provider."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from mock_providers.common import env_behavior_defaults, extract_behavior


def create_app(
    provider_name: str | None = None,
    default_behavior: dict[str, Any] | None = None,
) -> FastAPI:
    provider_name = provider_name or os.getenv("PROVIDER_NAME", "mock-anthropic")
    default_behavior = default_behavior or env_behavior_defaults()

    app = FastAPI(title=f"{provider_name} Mock Anthropic Provider")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": provider_name}

    @app.post("/v1/messages")
    async def messages(payload: dict[str, Any]):
        behavior = extract_behavior(payload, defaults=default_behavior)
        model = payload.get("model", "mock-model")

        if behavior["status_code"] >= 400:
            raise HTTPException(status_code=behavior["status_code"], detail="mock configured failure")
        if behavior["delay_ms"]:
            await asyncio.sleep(behavior["delay_ms"] / 1000)

        if payload.get("stream"):
            async def event_stream():
                if behavior["fail_before_first_byte"]:
                    raise RuntimeError("mock failure before first byte")

                yield b'event: message_start\ndata: {"message":{"id":"anthropic-msg"}}\n\n'
                for index, chunk_text in enumerate(behavior["chunks"]):
                    event = {
                        "index": 0,
                        "delta": {"type": "text_delta", "text": chunk_text},
                    }
                    yield f"event: content_block_delta\ndata: {json.dumps(event)}\n\n".encode("utf-8")
                    if behavior["fail_after_chunks"] is not None and index + 1 >= behavior["fail_after_chunks"]:
                        raise RuntimeError("mock failure after first byte")
                    if behavior["delay_ms"]:
                        await asyncio.sleep(behavior["delay_ms"] / 1000)
                yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        if behavior["fail_before_first_byte"]:
            raise HTTPException(status_code=502, detail="mock failure before first byte")
        content = [{"type": "text", "text": "".join(behavior["chunks"])}]
        return JSONResponse(
            {
                "id": f"{provider_name}-response",
                "type": "message",
                "model": model,
                "role": "assistant",
                "content": content,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        )

    return app


def main() -> None:
    port = int(os.getenv("PORT", "8002"))
    uvicorn.run("mock_providers.anthropic_mock:create_app", host="0.0.0.0", port=port, factory=True)
