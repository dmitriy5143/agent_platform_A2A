"""Model routing and provider selection."""

from __future__ import annotations

from collections import defaultdict

from agent_platform.balancing import (
    LoadBalancingStrategy,
    RoundRobinStrategy,
    SmoothWeightedRoundRobinStrategy,
)
from agent_platform.errors import RoutingError
from agent_platform.models import GatewayConfig, ProviderConfig, ProviderSelection


class Router:
    """Resolve a request model to a provider replica."""

    def __init__(self, config: GatewayConfig) -> None:
        self._config = config
        self._providers_by_group: dict[str, list[ProviderConfig]] = defaultdict(list)
        for provider in config.providers:
            if provider.enabled:
                self._providers_by_group[provider.replica_group].append(provider)

        self._strategies: dict[str, LoadBalancingStrategy] = {
            "round_robin": RoundRobinStrategy(),
            "smooth_weighted_round_robin": SmoothWeightedRoundRobinStrategy(),
        }

    def resolve_replica_group(self, model: str) -> str:
        replica_group = self._config.routes.get(model)
        if replica_group:
            return replica_group

        matching_groups = {
            provider.replica_group
            for provider in self._config.providers
            if provider.enabled and model in provider.models
        }
        if len(matching_groups) == 1:
            return next(iter(matching_groups))
        raise RoutingError(f"No route configured for model '{model}'.")

    async def choose_provider(
        self,
        model: str,
        exclude_provider_names: set[str] | None = None,
    ) -> ProviderSelection:
        replica_group = self.resolve_replica_group(model)
        exclude = exclude_provider_names or set()
        providers = [
            provider
            for provider in self._providers_by_group.get(replica_group, [])
            if provider.name not in exclude
        ]
        if not providers:
            raise RoutingError(f"No enabled providers available for replica group '{replica_group}'.")

        strategy_name = self._config.replica_groups[replica_group].strategy
        strategy = self._strategies[strategy_name]
        provider = await strategy.choose(replica_group, providers)
        return ProviderSelection(provider=provider, replica_group=replica_group, strategy=strategy_name)

