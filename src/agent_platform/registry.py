"""In-memory registries for A2A agents and LLM providers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import RLock

from agent_platform.errors import ConfigurationError, RoutingError
from agent_platform.models import (
    AgentCard,
    AgentRecord,
    GatewayConfig,
    ProviderConfig,
    ProviderRuntimeView,
    RegisteredProviderView,
    RoutingStrategyName,
)


@dataclass
class ProviderRuntimeState:
    """Mutable provider health and latency state."""

    avg_latency_seconds: float | None = None
    unhealthy_until: float | None = None
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    last_error: str | None = None
    last_used_at: float | None = None
    last_success_at: float | None = None

    def healthy(self, now: float | None = None) -> bool:
        current = now if now is not None else time.time()
        return self.unhealthy_until is None or self.unhealthy_until <= current

    def to_view(self) -> ProviderRuntimeView:
        return ProviderRuntimeView(
            healthy=self.healthy(),
            avg_latency_seconds=self.avg_latency_seconds,
            unhealthy_until=self.unhealthy_until,
            consecutive_failures=self.consecutive_failures,
            total_requests=self.total_requests,
            total_failures=self.total_failures,
            last_error=self.last_error,
            last_used_at=self.last_used_at,
            last_success_at=self.last_success_at,
        )


@dataclass
class ProviderRecord:
    """Internal provider record used by the router."""

    provider: ProviderConfig
    runtime: ProviderRuntimeState = field(default_factory=ProviderRuntimeState)

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def weight(self) -> int:
        return self.provider.weight

    @property
    def priority(self) -> int:
        return self.provider.priority

    @property
    def avg_latency_seconds(self) -> float | None:
        return self.runtime.avg_latency_seconds

    def healthy(self, now: float | None = None) -> bool:
        return self.provider.enabled and self.runtime.healthy(now)


class AgentRegistry:
    """In-memory registry for A2A agent cards."""

    def __init__(self) -> None:
        self._records: dict[str, AgentRecord] = {}
        self._lock = RLock()

    def register(self, card: AgentCard) -> AgentRecord:
        with self._lock:
            record = AgentRecord(card=card, registered_at=time.time())
            self._records[card.name] = record
            return record

    def list(self) -> list[AgentRecord]:
        with self._lock:
            return list(self._records.values())

    def get(self, name: str) -> AgentRecord | None:
        with self._lock:
            return self._records.get(name)


class ProviderRegistry:
    """Runtime provider registry with health and latency state."""

    def __init__(self, config: GatewayConfig) -> None:
        self._lock = RLock()
        self._routes = dict(config.routes)
        self._group_strategies: dict[str, RoutingStrategyName] = {
            group: details.strategy for group, details in config.replica_groups.items()
        }
        self._records: dict[str, ProviderRecord] = {}

        for provider in config.providers:
            self.register(provider, strategy=self._group_strategies.get(provider.replica_group))

    def register(
        self,
        provider: ProviderConfig,
        strategy: RoutingStrategyName | None = None,
    ) -> RegisteredProviderView:
        with self._lock:
            if provider.weight < 1:
                raise ConfigurationError(f"Provider '{provider.name}' weight must be >= 1.")
            if provider.timeout <= 0:
                raise ConfigurationError(f"Provider '{provider.name}' timeout must be > 0.")
            if provider.cooldown_seconds <= 0:
                raise ConfigurationError(f"Provider '{provider.name}' cooldown_seconds must be > 0.")

            if strategy is not None:
                self._group_strategies[provider.replica_group] = strategy
            else:
                self._group_strategies.setdefault(provider.replica_group, "round_robin")

            existing = self._records.get(provider.name)
            runtime = existing.runtime if existing is not None else ProviderRuntimeState()
            self._records[provider.name] = ProviderRecord(provider=provider, runtime=runtime)
            return self._to_view(self._records[provider.name])

    def list(self) -> list[RegisteredProviderView]:
        with self._lock:
            return [self._to_view(record) for record in self._records.values()]

    def get(self, name: str) -> RegisteredProviderView | None:
        with self._lock:
            record = self._records.get(name)
            return self._to_view(record) if record is not None else None

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def routes_count(self) -> int:
        with self._lock:
            return len(self._routes)

    def get_provider_config(self, name: str) -> ProviderConfig | None:
        with self._lock:
            record = self._records.get(name)
            return record.provider if record is not None else None

    def resolve_replica_group(self, model: str) -> str:
        with self._lock:
            replica_group = self._routes.get(model)
            if replica_group:
                return replica_group

            matching_groups = {
                record.provider.replica_group
                for record in self._records.values()
                if record.provider.enabled and model in record.provider.models
            }
            if len(matching_groups) == 1:
                return next(iter(matching_groups))
            raise RoutingError(f"No route configured for model '{model}'.")

    def get_strategy(self, replica_group: str) -> RoutingStrategyName:
        with self._lock:
            try:
                return self._group_strategies[replica_group]
            except KeyError as exc:
                raise RoutingError(
                    f"No balancing strategy configured for replica group '{replica_group}'."
                ) from exc

    def list_candidates(
        self,
        replica_group: str,
        exclude_provider_names: set[str] | None = None,
        healthy_only: bool = True,
    ) -> list[ProviderRecord]:
        exclude = exclude_provider_names or set()
        now = time.time()
        with self._lock:
            records = [
                record
                for record in self._records.values()
                if record.provider.replica_group == replica_group
                and record.provider.name not in exclude
                and record.provider.enabled
            ]
            if healthy_only:
                records = [record for record in records if record.healthy(now)]
            return list(records)

    def mark_success(self, provider_name: str, latency_seconds: float) -> None:
        with self._lock:
            record = self._records.get(provider_name)
            if record is None:
                return
            runtime = record.runtime
            now = time.time()
            runtime.total_requests += 1
            runtime.last_used_at = now
            runtime.last_success_at = now
            runtime.consecutive_failures = 0
            runtime.unhealthy_until = None
            runtime.last_error = None
            if runtime.avg_latency_seconds is None:
                runtime.avg_latency_seconds = latency_seconds
            else:
                runtime.avg_latency_seconds = 0.3 * latency_seconds + 0.7 * runtime.avg_latency_seconds

    def mark_failure(self, provider_name: str, error: str) -> None:
        with self._lock:
            record = self._records.get(provider_name)
            if record is None:
                return
            runtime = record.runtime
            now = time.time()
            runtime.total_requests += 1
            runtime.total_failures += 1
            runtime.last_used_at = now
            runtime.last_error = error
            runtime.consecutive_failures += 1
            cooldown_multiplier = min(runtime.consecutive_failures, 4)
            runtime.unhealthy_until = now + (record.provider.cooldown_seconds * cooldown_multiplier)

    def _to_view(self, record: ProviderRecord) -> RegisteredProviderView:
        return RegisteredProviderView(
            provider=record.provider,
            strategy=self._group_strategies[record.provider.replica_group],
            runtime=record.runtime.to_view(),
        )
