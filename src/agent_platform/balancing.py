"""Load balancing strategies for provider replica groups."""

from __future__ import annotations

import asyncio
from collections import defaultdict

from agent_platform.errors import RoutingError
from agent_platform.registry import ProviderRecord


class LoadBalancingStrategy:
    """Common interface for balancing strategies."""

    async def choose(self, group: str, providers: list[ProviderRecord]) -> ProviderRecord:
        raise NotImplementedError


class RoundRobinStrategy(LoadBalancingStrategy):
    """Cycle through replicas in order."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._indices: dict[str, int] = defaultdict(int)

    async def choose(self, group: str, providers: list[ProviderRecord]) -> ProviderRecord:
        if not providers:
            raise RoutingError(f"No providers available for replica group '{group}'.")

        ordered = sorted(providers, key=lambda provider: provider.name)
        async with self._locks[group]:
            index = self._indices[group] % len(ordered)
            self._indices[group] = (index + 1) % len(ordered)
            return ordered[index]


class SmoothWeightedRoundRobinStrategy(LoadBalancingStrategy):
    """Implement smooth weighted round robin for static provider weights."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._current_weights: dict[str, dict[str, int]] = defaultdict(dict)

    async def choose(self, group: str, providers: list[ProviderRecord]) -> ProviderRecord:
        if not providers:
            raise RoutingError(f"No providers available for replica group '{group}'.")

        ordered = sorted(providers, key=lambda provider: provider.name)
        async with self._locks[group]:
            weights = self._current_weights[group]
            total_weight = sum(provider.weight for provider in ordered)
            chosen: ProviderRecord | None = None

            for provider in ordered:
                weights.setdefault(provider.name, 0)
                weights[provider.name] += provider.weight
                if chosen is None or weights[provider.name] > weights[chosen.name]:
                    chosen = provider

            assert chosen is not None
            weights[chosen.name] -= total_weight

            active_names = {provider.name for provider in ordered}
            for name in list(weights):
                if name not in active_names:
                    weights.pop(name, None)

            return chosen


class LatencyBasedStrategy(LoadBalancingStrategy):
    """Prefer the fastest healthy provider, exploring unmeasured replicas first."""

    def __init__(self) -> None:
        self._exploration = RoundRobinStrategy()

    async def choose(self, group: str, providers: list[ProviderRecord]) -> ProviderRecord:
        if not providers:
            raise RoutingError(f"No providers available for replica group '{group}'.")

        unseen = [provider for provider in providers if provider.avg_latency_seconds is None]
        if unseen:
            return await self._exploration.choose(group, unseen)

        ordered = sorted(
            providers,
            key=lambda provider: (
                provider.avg_latency_seconds if provider.avg_latency_seconds is not None else float("inf"),
                -provider.priority,
                provider.name,
            ),
        )
        return ordered[0]


class HealthAwareStrategy(LoadBalancingStrategy):
    """Prefer healthy providers with fewer failures, then priority and latency."""

    def __init__(self) -> None:
        self._tie_breaker = RoundRobinStrategy()

    async def choose(self, group: str, providers: list[ProviderRecord]) -> ProviderRecord:
        if not providers:
            raise RoutingError(f"No providers available for replica group '{group}'.")

        best_score = min(
            (
                provider.runtime.consecutive_failures,
                -(provider.priority),
                provider.avg_latency_seconds if provider.avg_latency_seconds is not None else float("inf"),
            )
            for provider in providers
        )
        tied = [
            provider
            for provider in providers
            if (
                provider.runtime.consecutive_failures,
                -(provider.priority),
                provider.avg_latency_seconds if provider.avg_latency_seconds is not None else float("inf"),
            )
            == best_score
        ]
        return await self._tie_breaker.choose(group, tied)
