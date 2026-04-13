"""Load balancing strategies for provider replica groups."""

from __future__ import annotations

import asyncio
from collections import defaultdict

from agent_platform.errors import RoutingError
from agent_platform.models import ProviderConfig


class LoadBalancingStrategy:
    """Common interface for balancing strategies."""

    async def choose(self, group: str, providers: list[ProviderConfig]) -> ProviderConfig:
        raise NotImplementedError


class RoundRobinStrategy(LoadBalancingStrategy):
    """Cycle through replicas in order."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._indices: dict[str, int] = defaultdict(int)

    async def choose(self, group: str, providers: list[ProviderConfig]) -> ProviderConfig:
        if not providers:
            raise RoutingError(f"No providers available for replica group '{group}'.")

        async with self._locks[group]:
            index = self._indices[group] % len(providers)
            self._indices[group] = (index + 1) % len(providers)
            return providers[index]


class SmoothWeightedRoundRobinStrategy(LoadBalancingStrategy):
    """Implement smooth weighted round robin for static provider weights."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._current_weights: dict[str, dict[str, int]] = defaultdict(dict)

    async def choose(self, group: str, providers: list[ProviderConfig]) -> ProviderConfig:
        if not providers:
            raise RoutingError(f"No providers available for replica group '{group}'.")

        async with self._locks[group]:
            weights = self._current_weights[group]
            total_weight = sum(provider.weight for provider in providers)
            chosen: ProviderConfig | None = None

            for provider in providers:
                weights.setdefault(provider.name, 0)
                weights[provider.name] += provider.weight
                if chosen is None or weights[provider.name] > weights[chosen.name]:
                    chosen = provider

            assert chosen is not None
            weights[chosen.name] -= total_weight

            active_names = {provider.name for provider in providers}
            for name in list(weights):
                if name not in active_names:
                    weights.pop(name, None)

            return chosen
