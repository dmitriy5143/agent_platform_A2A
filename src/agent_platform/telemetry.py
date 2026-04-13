"""Prometheus telemetry helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import psutil
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client import generate_latest as prometheus_generate_latest


class TelemetryPublisher:
    """Expose metrics and helper methods for request instrumentation."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)

        self.requests_total = Counter(
            "gateway_requests_total",
            "Total HTTP requests handled by the gateway.",
            ["path", "method", "http_status_code", "outcome"],
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "gateway_in_flight_requests",
            "Requests currently being served.",
            registry=self.registry,
        )
        self.request_latency = Histogram(
            "gateway_request_latency_seconds",
            "Time to response completion or first streamed byte.",
            ["path", "method", "http_status_code", "outcome"],
            registry=self.registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
        )
        self.time_to_first_byte = Histogram(
            "gateway_time_to_first_byte_seconds",
            "Time until the first streamed byte is emitted.",
            ["model", "provider", "replica_group"],
            registry=self.registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
        )
        self.ttft = Histogram(
            "gateway_ttft_seconds",
            "Time to first token.",
            ["model", "provider", "replica_group"],
            registry=self.registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
        )
        self.tpot = Histogram(
            "gateway_tpot_seconds",
            "Time per output token.",
            ["model", "provider", "replica_group"],
            registry=self.registry,
            buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
        )
        self.stream_duration = Histogram(
            "gateway_stream_duration_seconds",
            "Duration of stream relay from first byte to completion.",
            ["model", "provider", "replica_group", "outcome"],
            registry=self.registry,
            buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
        )
        self.upstream_errors_total = Counter(
            "gateway_upstream_errors_total",
            "Upstream request errors.",
            ["model", "provider", "replica_group", "phase"],
            registry=self.registry,
        )
        self.provider_selected_total = Counter(
            "gateway_provider_selected_total",
            "Provider selections by balancing strategy.",
            ["model", "provider", "replica_group", "strategy"],
            registry=self.registry,
        )
        self.input_tokens_total = Counter(
            "gateway_input_tokens_total",
            "Total estimated or reported input tokens.",
            ["model", "provider", "replica_group"],
            registry=self.registry,
        )
        self.output_tokens_total = Counter(
            "gateway_output_tokens_total",
            "Total estimated or reported output tokens.",
            ["model", "provider", "replica_group"],
            registry=self.registry,
        )
        self.request_cost_total = Counter(
            "gateway_request_cost_usd_total",
            "Total estimated request cost in USD.",
            ["model", "provider", "replica_group"],
            registry=self.registry,
        )
        self.auth_failures_total = Counter(
            "gateway_auth_failures_total",
            "Authorization failures rejected by the gateway.",
            ["path", "method", "reason"],
            registry=self.registry,
        )
        self.guardrail_violations_total = Counter(
            "gateway_guardrail_violations_total",
            "Guardrail violations rejected by the gateway.",
            ["category", "action"],
            registry=self.registry,
        )
        self.cpu_usage = Gauge(
            "gateway_cpu_usage_percent",
            "Gateway CPU usage percent.",
            ["scope"],
            registry=self.registry,
        )
        self.cpu_usage.labels(scope="system").set_function(self._system_cpu_percent)
        self.cpu_usage.labels(scope="process").set_function(self._process_cpu_percent)

    @contextmanager
    def track_in_flight(self) -> Iterator[None]:
        self.in_flight.inc()
        try:
            yield
        finally:
            self.in_flight.dec()

    def record_http_request(
        self,
        path: str,
        method: str,
        http_status_code: int,
        duration_seconds: float,
        outcome: str = "completed",
    ) -> None:
        code = str(http_status_code)
        self.requests_total.labels(
            path=path,
            method=method,
            http_status_code=code,
            outcome=outcome,
        ).inc()
        self.request_latency.labels(
            path=path,
            method=method,
            http_status_code=code,
            outcome=outcome,
        ).observe(duration_seconds)

    def mark_provider_selected(
        self,
        model: str,
        provider: str,
        replica_group: str,
        strategy: str,
    ) -> None:
        self.provider_selected_total.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
            strategy=strategy,
        ).inc()

    def mark_first_byte(self, model: str, provider: str, replica_group: str, seconds: float) -> None:
        self.time_to_first_byte.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
        ).observe(seconds)
        self.ttft.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
        ).observe(seconds)

    def mark_tpot(self, model: str, provider: str, replica_group: str, seconds: float) -> None:
        self.tpot.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
        ).observe(seconds)

    def mark_stream_duration(
        self,
        model: str,
        provider: str,
        replica_group: str,
        seconds: float,
        outcome: str,
    ) -> None:
        self.stream_duration.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
            outcome=outcome,
        ).observe(seconds)

    def mark_upstream_error(
        self,
        model: str,
        provider: str,
        replica_group: str,
        phase: str,
    ) -> None:
        self.upstream_errors_total.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
            phase=phase,
        ).inc()

    def mark_token_usage(
        self,
        model: str,
        provider: str,
        replica_group: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        self.input_tokens_total.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
        ).inc(max(input_tokens, 0))
        self.output_tokens_total.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
        ).inc(max(output_tokens, 0))

    def mark_request_cost(
        self,
        model: str,
        provider: str,
        replica_group: str,
        usd_cost: float,
    ) -> None:
        self.request_cost_total.labels(
            model=model,
            provider=provider,
            replica_group=replica_group,
        ).inc(max(usd_cost, 0.0))

    def mark_auth_failure(self, path: str, method: str, reason: str) -> None:
        self.auth_failures_total.labels(
            path=path,
            method=method,
            reason=reason,
        ).inc()

    def mark_guardrail_violation(self, category: str, action: str = "block") -> None:
        self.guardrail_violations_total.labels(
            category=category,
            action=action,
        ).inc()

    def render_latest(self) -> tuple[bytes, str]:
        return prometheus_generate_latest(self.registry), CONTENT_TYPE_LATEST

    def _system_cpu_percent(self) -> float:
        return float(psutil.cpu_percent(interval=None))

    def _process_cpu_percent(self) -> float:
        cpu_count = psutil.cpu_count() or 1
        return float(self._process.cpu_percent(interval=None) / cpu_count)
