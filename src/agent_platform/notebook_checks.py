"""Utilities for reproducible manual diagnostics from tests.ipynb."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from textwrap import dedent
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from agent_platform.logging_utils import JsonFormatter
from agent_platform.main import create_app
from mock_providers.anthropic_mock import create_app as create_anthropic_mock_app
from mock_providers.openai_mock import create_app as create_openai_mock_app


def _default_notebook_config() -> dict[str, Any]:
    return {
        "routes": {
            "gpt-4o-mini": "openai-group",
            "claude-3-haiku-20240307": "anthropic-group",
            "gpt-4o-mini-failover": "failover-group",
            "gpt-4o-mini-stream-fail": "stream-fail-group",
        },
        "replica_groups": {
            "openai-group": {"strategy": "round_robin"},
            "anthropic-group": {"strategy": "round_robin"},
            "failover-group": {"strategy": "round_robin"},
            "stream-fail-group": {"strategy": "round_robin"},
        },
        "providers": [
            {
                "name": "openai-a",
                "type": "openai",
                "base_url": "http://openai-a.test/v1",
                "models": ["gpt-4o-mini"],
                "replica_group": "openai-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "openai-b",
                "type": "openai",
                "base_url": "http://openai-b.test/v1",
                "models": ["gpt-4o-mini"],
                "replica_group": "openai-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "anthropic-a",
                "type": "anthropic",
                "base_url": "http://anthropic-a.test/v1",
                "models": ["claude-3-haiku-20240307"],
                "replica_group": "anthropic-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "fail-before-first-byte",
                "type": "openai",
                "base_url": "http://fail-before-first-byte.test/v1",
                "models": ["gpt-4o-mini-failover"],
                "replica_group": "failover-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "healthy-fallback",
                "type": "openai",
                "base_url": "http://healthy-fallback.test/v1",
                "models": ["gpt-4o-mini-failover"],
                "replica_group": "failover-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "fail-after-first-byte",
                "type": "openai",
                "base_url": "http://fail-after-first-byte.test/v1",
                "models": ["gpt-4o-mini-stream-fail"],
                "replica_group": "stream-fail-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
            {
                "name": "unused-fallback",
                "type": "openai",
                "base_url": "http://unused-fallback.test/v1",
                "models": ["gpt-4o-mini-stream-fail"],
                "replica_group": "stream-fail-group",
                "weight": 1,
                "timeout": 5,
                "enabled": True,
            },
        ],
    }


def _create_http_503_app() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def failing(_: dict[str, Any]):
        raise HTTPException(status_code=503, detail="forced upstream outage")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": "fail-before-first-byte"}

    return app


def _create_partial_stream_failure_app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": "fail-after-first-byte"}

    @app.post("/v1/chat/completions")
    async def stream_failure(payload: dict[str, Any]):
        model = payload["model"]

        async def event_stream() -> AsyncIterator[bytes]:
            first = {
                "id": "partial-failure",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first)}\n\n".encode("utf-8")
            raise RuntimeError("stream exploded")

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def _provider_apps() -> dict[str, FastAPI]:
    return {
        "openai-a": create_openai_mock_app(provider_name="openai-a"),
        "openai-b": create_openai_mock_app(provider_name="openai-b"),
        "anthropic-a": create_anthropic_mock_app(provider_name="anthropic-a"),
        "fail-before-first-byte": _create_http_503_app(),
        "healthy-fallback": create_openai_mock_app(provider_name="healthy-fallback"),
        "fail-after-first-byte": _create_partial_stream_failure_app(),
        "unused-fallback": create_openai_mock_app(provider_name="unused-fallback"),
    }


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def _install_log_capture() -> tuple[io.StringIO, list[logging.Handler], int]:
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level

    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(JsonFormatter())
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    return buffer, original_handlers, original_level


def _restore_log_capture(original_handlers: list[logging.Handler], original_level: int) -> None:
    root = logging.getLogger()
    root.handlers = original_handlers
    root.setLevel(original_level)


def _parse_json_logs(buffer: io.StringIO) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line in buffer.getvalue().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            entries.append({"message": line, "raw": True})
    return entries


def _metrics_excerpt(metrics_text: str) -> list[str]:
    interesting = (
        "gateway_requests_total",
        "gateway_request_latency_seconds_bucket",
        "gateway_time_to_first_byte_seconds_bucket",
        "gateway_stream_duration_seconds_bucket",
        "gateway_provider_selected_total",
        "gateway_upstream_errors_total",
        "gateway_cpu_usage_percent",
    )
    lines: list[str] = []
    for line in metrics_text.splitlines():
        if line.startswith(interesting):
            lines.append(line)
        if len(lines) >= 14:
            break
    return lines


def _request_log_sample(logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    interesting_messages = {
        "Incoming request",
        "Request completed",
        "Streaming request connected",
        "Streaming request finished",
        "Streaming upstream failed after first byte",
        "Non-stream upstream failure",
    }
    sample = [entry for entry in logs if entry.get("message") in interesting_messages]
    return sample[-10:]


@asynccontextmanager
async def _gateway_client_for_config(
    config_data: dict[str, Any],
    provider_apps: dict[str, FastAPI] | None = None,
):
    apps = provider_apps or _provider_apps()
    previous_app_config = os.environ.get("APP_CONFIG_PATH")

    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "providers.yaml"
        config_path.write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")
        os.environ["APP_CONFIG_PATH"] = str(config_path)

        def client_factory(provider):
            return httpx.AsyncClient(
                base_url=provider.base_url,
                timeout=provider.timeout,
                transport=httpx.ASGITransport(
                    app=apps[provider.name],
                    raise_app_exceptions=False,
                ),
            )

        app = create_app(client_factory=client_factory)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                base_url="http://gateway.test",
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                timeout=30.0,
            ) as client:
                yield client, app

    if previous_app_config is None:
        os.environ.pop("APP_CONFIG_PATH", None)
    else:
        os.environ["APP_CONFIG_PATH"] = previous_app_config


async def run_local_gateway_diagnostics() -> dict[str, Any]:
    """Run deterministic gateway diagnostics against in-process mock providers."""
    async with _gateway_client_for_config(_default_notebook_config()) as (client, _app):
        log_buffer, original_handlers, original_level = _install_log_capture()
        try:
            live = await client.get("/health/live")
            ready = await client.get("/health/ready")

            non_stream = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]},
            )
            anthropic = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "claude-3-haiku-20240307",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            failover = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini-failover",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                    "metadata": {"mock_behavior": {"chunks": ["alpha", "beta", "gamma"]}},
                },
            ) as stream_response:
                stream_body = b""
                async for chunk in stream_response.aiter_bytes():
                    stream_body += chunk

            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini-stream-fail",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            ) as failing_stream_response:
                failing_stream_body = b""
                async for chunk in failing_stream_response.aiter_bytes():
                    failing_stream_body += chunk

            metrics = await client.get("/metrics")
        finally:
            _restore_log_capture(original_handlers, original_level)

    logs = _parse_json_logs(log_buffer)
    request_logs = [entry for entry in logs if entry.get("message") in {"Incoming request", "Request completed"}]
    trace_ready_logs = [
        entry
        for entry in logs
        if entry.get("message") in {"Incoming request", "Request completed", "Streaming request finished"}
    ]

    checks = {
        "health_live_ok": live.status_code == 200 and live.json()["status"] == "ok",
        "health_ready_ok": ready.status_code == 200 and ready.json()["status"] == "ready",
        "non_stream_ok": non_stream.status_code == 200,
        "anthropic_normalized": anthropic.json()["choices"][0]["message"]["content"] == "mock provider response",
        "failover_ok": failover.status_code == 200 and failover.headers["x-provider-name"] == "healthy-fallback",
        "stream_done_seen": "data: [DONE]" in stream_body.decode("utf-8"),
        "stream_failure_not_rerouted": failing_stream_response.headers["x-provider-name"] == "fail-after-first-byte",
        "stream_failure_emits_error_event": '"type": "upstream_stream_error"' in failing_stream_body.decode("utf-8"),
        "trace_context_in_request_logs": all(
            entry.get("trace_id") and entry.get("span_id") for entry in request_logs
        ),
        "trace_context_kept_for_stream_finish": any(
            entry.get("message") == "Streaming request finished"
            and entry.get("trace_id")
            and entry.get("span_id")
            for entry in trace_ready_logs
        ),
        "metrics_include_cpu": "gateway_cpu_usage_percent" in metrics.text,
        "metrics_include_latency": "gateway_request_latency_seconds" in metrics.text,
        "metrics_include_provider_selection": "gateway_provider_selected_total" in metrics.text,
    }

    return {
        "checks": checks,
        "http": {
            "live": live.json(),
            "ready": ready.json(),
            "non_stream": {
                "status_code": non_stream.status_code,
                "provider": non_stream.headers.get("x-provider-name"),
                "body": non_stream.json(),
            },
            "anthropic": {
                "status_code": anthropic.status_code,
                "provider": anthropic.headers.get("x-provider-name"),
                "body": anthropic.json(),
            },
            "failover": {
                "status_code": failover.status_code,
                "provider": failover.headers.get("x-provider-name"),
                "body": failover.json(),
            },
            "stream_preview": stream_body.decode("utf-8"),
            "failing_stream_preview": failing_stream_body.decode("utf-8"),
        },
        "metrics_excerpt": _metrics_excerpt(metrics.text),
        "log_sample": _request_log_sample(logs),
    }


async def run_openrouter_smoke(env_path: str | os.PathLike[str] = ".env.openrouter") -> dict[str, Any]:
    """Run an optional smoke test against OpenRouter through the gateway."""
    env_file = Path(env_path)
    loaded_env = _load_env_file(env_file)
    previous_env = {key: os.environ.get(key) for key in loaded_env}
    for key, value in loaded_env.items():
        if value:
            os.environ[key] = value

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    if not api_key:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return {
            "skipped": True,
            "reason": f"OPENROUTER_API_KEY is empty in {env_file.resolve()}",
        }

    previous_app_config = os.environ.get("APP_CONFIG_PATH")
    os.environ["APP_CONFIG_PATH"] = str((Path.cwd() / "config" / "providers.openrouter.yaml").resolve())

    app = create_app()
    log_buffer, original_handlers, original_level = _install_log_capture()
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                base_url="http://gateway.test",
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                timeout=120.0,
            ) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "Reply with a short greeting"}],
                    },
                )
                metrics = await client.get("/metrics")
    finally:
        _restore_log_capture(original_handlers, original_level)
        if previous_app_config is None:
            os.environ.pop("APP_CONFIG_PATH", None)
        else:
            os.environ["APP_CONFIG_PATH"] = previous_app_config
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    response_payload: dict[str, Any]
    try:
        response_payload = response.json()
    except ValueError:
        response_payload = {"raw": response.text}

    return {
        "skipped": False,
        "status_code": response.status_code,
        "provider": response.headers.get("x-provider-name"),
        "model": model,
        "reply_preview": json.dumps(response_payload, ensure_ascii=False)[:600],
        "metrics_include_provider_selection": "gateway_provider_selected_total" in metrics.text,
        "log_sample": _request_log_sample(_parse_json_logs(log_buffer)),
    }


def run_live_stack_observability_checks(
    gateway_base_url: str = "http://127.0.0.1:8000",
    prometheus_base_url: str = "http://127.0.0.1:9090",
    grafana_base_url: str = "http://127.0.0.1:3000",
    grafana_username: str | None = None,
    grafana_password: str | None = None,
) -> dict[str, Any]:
    """Check that the Compose observability stack is reachable and provisioned."""
    grafana_username = grafana_username or os.getenv("GRAFANA_ADMIN_USER", "admin")
    grafana_password = grafana_password or os.getenv("GRAFANA_ADMIN_PASSWORD", "admin")
    report: dict[str, Any] = {
        "checks": {},
        "grafana_login": {
            "url": grafana_base_url,
            "username": grafana_username,
            "password": grafana_password,
        },
        "dashboard_urls": [
            f"{grafana_base_url}/d/agent-platform-overview/agent-platform-overview",
            f"{grafana_base_url}/d/agent-platform-capacity/agent-platform-capacity",
        ],
    }

    try:
        gateway_health = httpx.get(f"{gateway_base_url}/health/live", timeout=5.0)
        report["gateway_health"] = gateway_health.json()
        report["checks"]["gateway_healthy"] = gateway_health.status_code == 200
    except Exception as exc:
        report["gateway_health_error"] = str(exc)
        report["checks"]["gateway_healthy"] = False
        return report

    try:
        sample_chat = httpx.post(
            f"{gateway_base_url}/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]},
            timeout=10.0,
        )
        report["gateway_sample_response"] = {
            "status_code": sample_chat.status_code,
            "provider": sample_chat.headers.get("x-provider-name"),
            "body_preview": sample_chat.text[:300],
        }
        report["checks"]["gateway_sample_request_ok"] = sample_chat.status_code == 200
    except Exception as exc:
        report["gateway_sample_error"] = str(exc)
        report["checks"]["gateway_sample_request_ok"] = False

    try:
        prometheus_health = httpx.get(f"{prometheus_base_url}/-/healthy", timeout=5.0)
        report["prometheus_health"] = prometheus_health.text.strip()
        report["checks"]["prometheus_healthy"] = prometheus_health.status_code == 200
    except Exception as exc:
        report["prometheus_health_error"] = str(exc)
        report["checks"]["prometheus_healthy"] = False

    try:
        grafana_health = httpx.get(f"{grafana_base_url}/api/health", timeout=5.0)
        report["grafana_health"] = grafana_health.json()
        report["checks"]["grafana_healthy"] = grafana_health.status_code == 200
    except Exception as exc:
        report["grafana_health_error"] = str(exc)
        report["checks"]["grafana_healthy"] = False

    try:
        datasources = httpx.get(
            f"{grafana_base_url}/api/datasources",
            auth=(grafana_username, grafana_password),
            timeout=10.0,
        )
        datasources_payload = datasources.json() if datasources.status_code == 200 else {"raw": datasources.text}
        report["grafana_datasources"] = datasources_payload
        report["checks"]["grafana_has_prometheus_datasource"] = any(
            item.get("name") == "Prometheus"
            for item in datasources_payload
        ) if isinstance(datasources_payload, list) else False
        if datasources.status_code == 401:
            report["grafana_auth_hint"] = (
                "Grafana API auth failed. If you changed the admin password, "
                "set GRAFANA_ADMIN_USER and GRAFANA_ADMIN_PASSWORD in the notebook environment."
            )
    except Exception as exc:
        report["grafana_datasources_error"] = str(exc)
        report["checks"]["grafana_has_prometheus_datasource"] = False

    try:
        dashboards = httpx.get(
            f"{grafana_base_url}/api/search",
            params={"query": "Agent Platform"},
            auth=(grafana_username, grafana_password),
            timeout=10.0,
        )
        dashboards_payload = dashboards.json() if dashboards.status_code == 200 else {"raw": dashboards.text}
        report["grafana_dashboards"] = dashboards_payload
        titles = {
            item.get("title")
            for item in dashboards_payload
        } if isinstance(dashboards_payload, list) else set()
        report["checks"]["grafana_has_overview_dashboard"] = "Agent Platform Overview" in titles
        report["checks"]["grafana_has_capacity_dashboard"] = "Agent Platform Capacity" in titles
    except Exception as exc:
        report["grafana_dashboards_error"] = str(exc)
        report["checks"]["grafana_has_overview_dashboard"] = False
        report["checks"]["grafana_has_capacity_dashboard"] = False

    try:
        metric_queries = {
            "gateway_requests_total": "gateway_requests_total",
            "gateway_provider_selected_total": "gateway_provider_selected_total",
            "gateway_cpu_usage_percent": "gateway_cpu_usage_percent",
        }
        prometheus_results: dict[str, Any] = {}
        for label, query in metric_queries.items():
            payload: dict[str, Any] = {"data": {"result": []}}
            for _ in range(5):
                response = httpx.get(
                    f"{prometheus_base_url}/api/v1/query",
                    params={"query": query},
                    timeout=10.0,
                )
                payload = response.json()
                if payload.get("data", {}).get("result"):
                    break
                time.sleep(2)
            prometheus_results[label] = payload
            report["checks"][f"prometheus_has_{label}"] = bool(payload.get("data", {}).get("result"))
        report["prometheus_query_results"] = prometheus_results
    except Exception as exc:
        report["prometheus_query_error"] = str(exc)
        report["checks"]["prometheus_has_gateway_requests_total"] = False
        report["checks"]["prometheus_has_gateway_provider_selected_total"] = False
        report["checks"]["prometheus_has_gateway_cpu_usage_percent"] = False

    return report


def run_console_otel_exporter_check() -> dict[str, Any]:
    """Verify that OpenTelemetry spans are emitted through the console exporter."""
    marker_start = "OTEL_NOTEBOOK_REPORT_START"
    marker_end = "OTEL_NOTEBOOK_REPORT_END"
    script = dedent(
        f"""
        import asyncio
        import json
        import os
        import sys
        from pathlib import Path

        os.environ["OTEL_CONSOLE_EXPORTER_ENABLED"] = "true"
        sys.path.insert(0, str((Path.cwd() / "src").resolve()))

        from agent_platform.notebook_checks import run_local_gateway_diagnostics

        report = asyncio.run(run_local_gateway_diagnostics())
        print("{marker_start}")
        print(json.dumps(report))
        print("{marker_end}")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        check=False,
    )

    stdout = result.stdout
    stderr = result.stderr
    start_index = stdout.find(marker_start)
    end_index = stdout.find(marker_end)
    embedded_report: dict[str, Any] | None = None
    if start_index != -1 and end_index != -1:
        report_payload = stdout[start_index + len(marker_start):end_index].strip()
        if report_payload:
            embedded_report = json.loads(report_payload)

    span_markers = (
        '"service.name": "agent-platform-gateway"' in stdout
        or '"service.name": "agent-platform-gateway"' in stderr
    ) and (
        '"name": "POST /v1/chat/completions"' in stdout
        or '"name": "GET /health/live"' in stdout
        or '"name": "POST /v1/chat/completions"' in stderr
        or '"name": "GET /health/live"' in stderr
    )

    return {
        "checks": {
            "subprocess_ok": result.returncode == 0,
            "spans_emitted_to_console": span_markers,
            "trace_context_in_logs": bool(
                embedded_report and embedded_report.get("checks", {}).get("trace_context_in_request_logs")
            ),
        },
        "stdout_preview": stdout[:4000],
        "stderr_preview": stderr[:2000],
        "embedded_local_report": embedded_report,
    }
