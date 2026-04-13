"""Reusable load-testing helpers for gateway benchmarks."""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import httpx


@dataclass(slots=True)
class LoadScenario:
    """Configuration for a single load-test scenario."""

    name: str
    model: str
    concurrency: int
    total_requests: int
    stream: bool = False
    message: str = "hello"
    mock_behavior: dict[str, Any] = field(default_factory=dict)
    auth_scope: Literal["agent", "llm", "admin"] = "agent"


def default_load_scenarios() -> list[LoadScenario]:
    """Return the default Level 3 benchmark suite."""
    return [
        LoadScenario(
            name="baseline_round_robin",
            model="gpt-4o-mini",
            concurrency=20,
            total_requests=80,
            message="steady baseline",
        ),
        LoadScenario(
            name="latency_burst",
            model="gpt-4o-mini-latency",
            concurrency=24,
            total_requests=96,
            message="latency burst",
        ),
        LoadScenario(
            name="provider_failure_pressure",
            model="gpt-4o-mini-health-aware",
            concurrency=24,
            total_requests=96,
            message="failure pressure",
        ),
        LoadScenario(
            name="streaming_spike",
            model="gpt-4o-mini",
            concurrency=10,
            total_requests=30,
            stream=True,
            message="streaming spike",
            mock_behavior={"chunks": ["alpha", "beta", "gamma", "delta"]},
        ),
    ]


async def run_load_suite(
    *,
    base_url: str,
    scenarios: list[LoadScenario],
    headers_by_scope: dict[str, dict[str, str]],
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Execute multiple scenarios and summarize latency/throughput/resilience."""

    async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as client:
        results = []
        for scenario in scenarios:
            results.append(
                await _run_scenario(
                    client=client,
                    scenario=scenario,
                    headers=headers_by_scope.get(scenario.auth_scope, {}),
                )
            )
    return {"base_url": base_url, "scenarios": results}


async def _run_scenario(
    *,
    client: httpx.AsyncClient,
    scenario: LoadScenario,
    headers: dict[str, str],
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(scenario.concurrency)
    durations_ms: list[float] = []
    status_counts: Counter[str] = Counter()
    provider_counts: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []

    async def make_request(index: int) -> None:
        async with semaphore:
            payload = {
                "model": scenario.model,
                "stream": scenario.stream,
                "messages": [{"role": "user", "content": f"{scenario.message} #{index}"}],
            }
            if scenario.mock_behavior:
                payload["metadata"] = {"mock_behavior": scenario.mock_behavior}

            started = time.perf_counter()
            response: httpx.Response | None = None
            try:
                if scenario.stream:
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    ) as stream_response:
                        response = stream_response
                        async for _ in stream_response.aiter_bytes():
                            pass
                else:
                    response = await client.post(
                        "/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
            except Exception as exc:  # pragma: no cover - surfaced in summary
                durations_ms.append((time.perf_counter() - started) * 1000)
                status_counts["transport_error"] += 1
                failures.append({"index": index, "error": str(exc)})
                return

            duration_ms = (time.perf_counter() - started) * 1000
            durations_ms.append(duration_ms)
            status_counts[str(response.status_code)] += 1
            provider = response.headers.get("x-provider-name", "unknown")
            provider_counts[provider] += 1
            if response.status_code >= 400:
                failures.append(
                    {
                        "index": index,
                        "status_code": response.status_code,
                        "body_preview": response.text[:240],
                    }
                )

    wall_started = time.perf_counter()
    await asyncio.gather(*(make_request(index) for index in range(scenario.total_requests)))
    wall_seconds = max(time.perf_counter() - wall_started, 1e-9)
    success_count = sum(
        count for code, count in status_counts.items() if code.isdigit() and int(code) < 400
    )
    throughput_rps = success_count / wall_seconds

    return {
        "scenario": asdict(scenario),
        "wall_seconds": round(wall_seconds, 4),
        "throughput_rps": round(throughput_rps, 3),
        "success_rate": round(success_count / max(scenario.total_requests, 1), 4),
        "p50_ms": round(_percentile(durations_ms, 50), 3),
        "p95_ms": round(_percentile(durations_ms, 95), 3),
        "max_ms": round(max(durations_ms) if durations_ms else 0.0, 3),
        "status_counts": dict(status_counts),
        "provider_counts": dict(provider_counts),
        "failure_samples": failures[:5],
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((percentile / 100) * len(ordered)) - 1))
    return ordered[rank]
