from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_platform.main import create_app
from mock_providers.openai_mock import create_app as create_openai_mock_app


def benchmark_config() -> dict:
    return {
        "routes": {
            "bench-round-robin": "rr-group",
            "bench-weighted": "weighted-group",
        },
        "replica_groups": {
            "rr-group": {"strategy": "round_robin"},
            "weighted-group": {"strategy": "smooth_weighted_round_robin"},
        },
        "providers": [
            {
                "name": "rr-fast",
                "type": "openai",
                "base_url": "http://rr-fast.test/v1",
                "models": ["bench-round-robin"],
                "replica_group": "rr-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "rr-slow",
                "type": "openai",
                "base_url": "http://rr-slow.test/v1",
                "models": ["bench-round-robin"],
                "replica_group": "rr-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "weighted-fast",
                "type": "openai",
                "base_url": "http://weighted-fast.test/v1",
                "models": ["bench-weighted"],
                "replica_group": "weighted-group",
                "weight": 3,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "weighted-slow",
                "type": "openai",
                "base_url": "http://weighted-slow.test/v1",
                "models": ["bench-weighted"],
                "replica_group": "weighted-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
        ],
    }


@asynccontextmanager
async def benchmark_client(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "benchmark-providers.yaml"
    config_path.write_text(yaml.safe_dump(benchmark_config(), sort_keys=False), encoding="utf-8")

    app_map = {
        "rr-fast": create_openai_mock_app(
            provider_name="rr-fast",
            default_behavior={"delay_ms": 15, "chunks": ["fast"]},
        ),
        "rr-slow": create_openai_mock_app(
            provider_name="rr-slow",
            default_behavior={"delay_ms": 60, "chunks": ["slow"]},
        ),
        "weighted-fast": create_openai_mock_app(
            provider_name="weighted-fast",
            default_behavior={"delay_ms": 15, "chunks": ["fast"]},
        ),
        "weighted-slow": create_openai_mock_app(
            provider_name="weighted-slow",
            default_behavior={"delay_ms": 60, "chunks": ["slow"]},
        ),
    }

    def provider_client_factory(provider):
        return httpx.AsyncClient(
            base_url=provider.base_url,
            timeout=provider.timeout,
            transport=httpx.ASGITransport(app=app_map[provider.name], raise_app_exceptions=False),
        )

    import os

    previous = os.environ.get("APP_CONFIG_PATH")
    os.environ["APP_CONFIG_PATH"] = str(config_path)
    app = create_app(client_factory=provider_client_factory)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                base_url="http://gateway.test",
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            ) as client:
                yield client
    finally:
        if previous is None:
            os.environ.pop("APP_CONFIG_PATH", None)
        else:
            os.environ["APP_CONFIG_PATH"] = previous


async def run_strategy(client: httpx.AsyncClient, model: str, requests: int, concurrency: int) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    latencies = []
    providers = Counter()

    async def one_call() -> None:
        async with semaphore:
            started = perf_counter()
            response = await client.post(
                "/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": "benchmark"}]},
            )
            response.raise_for_status()
            latencies.append((perf_counter() - started) * 1000)
            providers[response.headers["x-provider-name"]] += 1

    await asyncio.gather(*(one_call() for _ in range(requests)))

    return {
        "requests": requests,
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "p95_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 2),
        "provider_selection": dict(providers),
    }


def render_markdown(results: dict[str, dict]) -> str:
    rr = results["round_robin"]
    weighted = results["smooth_weighted_round_robin"]
    return "\n".join(
        [
            "# Load Balancing Comparison",
            "",
            "| Strategy | Requests | Avg latency (ms) | p95 latency (ms) | Provider utilization |",
            "| --- | ---: | ---: | ---: | --- |",
            f"| round_robin | {rr['requests']} | {rr['avg_latency_ms']} | {rr['p95_latency_ms']} | `{json.dumps(rr['provider_selection'], sort_keys=True)}` |",
            f"| smooth_weighted_round_robin | {weighted['requests']} | {weighted['avg_latency_ms']} | {weighted['p95_latency_ms']} | `{json.dumps(weighted['provider_selection'], sort_keys=True)}` |",
            "",
            "Weighted routing sends more traffic to the faster replica, which lowers both average and p95 latency in this synthetic benchmark.",
        ]
    )


async def async_main(requests: int, concurrency: int, output: Path | None) -> None:
    async with benchmark_client(ROOT / ".pytest_cache") as client:
        results = {
            "round_robin": await run_strategy(client, "bench-round-robin", requests, concurrency),
            "smooth_weighted_round_robin": await run_strategy(
                client,
                "bench-weighted",
                requests,
                concurrency,
            ),
        }
    markdown = render_markdown(results)
    if output:
        output.write_text(markdown, encoding="utf-8")
    print(markdown)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    asyncio.run(async_main(args.requests, args.concurrency, args.output))


if __name__ == "__main__":
    main()
