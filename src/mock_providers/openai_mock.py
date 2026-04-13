"""OpenAI-compatible mock provider."""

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
    provider_name = provider_name or os.getenv("PROVIDER_NAME", "mock-openai")
    default_behavior = default_behavior or env_behavior_defaults()

    app = FastAPI(title=f"{provider_name} Mock OpenAI Provider")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": provider_name}

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: dict[str, Any]):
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

                for index, chunk_text in enumerate(behavior["chunks"]):
                    chunk = {
                        "id": f"{provider_name}-chunk",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk_text},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                    if behavior["fail_after_chunks"] is not None and index + 1 >= behavior["fail_after_chunks"]:
                        raise RuntimeError("mock failure after first byte")
                    if behavior["delay_ms"]:
                        await asyncio.sleep(behavior["delay_ms"] / 1000)

                done_chunk = {
                    "id": f"{provider_name}-chunk",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        if behavior["fail_before_first_byte"]:
            raise HTTPException(status_code=502, detail="mock failure before first byte")
        content = "".join(behavior["chunks"])
        return JSONResponse(
            {
                "id": f"{provider_name}-response",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )

    return app


def main() -> None:
    port = int(os.getenv("PORT", "8001"))
    uvicorn.run("mock_providers.openai_mock:create_app", host="0.0.0.0", port=port, factory=True)
