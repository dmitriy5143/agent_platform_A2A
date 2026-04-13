"""Model routing and provider selection."""

from __future__ import annotations

from agent_platform.balancing import (
    HealthAwareStrategy,
    LatencyBasedStrategy,
    LoadBalancingStrategy,
    RoundRobinStrategy,
    SmoothWeightedRoundRobinStrategy,
)
from agent_platform.errors import RoutingError
from agent_platform.models import GatewayConfig, ProviderSelection
from agent_platform.registry import ProviderRecord, ProviderRegistry


class Router:
    """Resolve a request model to a provider replica."""

    def __init__(self, config_or_registry: GatewayConfig | ProviderRegistry) -> None:
        if isinstance(config_or_registry, ProviderRegistry):
            self._registry = config_or_registry
        else:
            self._registry = ProviderRegistry(config_or_registry)

        self._strategies: dict[str, LoadBalancingStrategy] = {
            "round_robin": RoundRobinStrategy(),
            "smooth_weighted_round_robin": SmoothWeightedRoundRobinStrategy(),
            "latency_based": LatencyBasedStrategy(),
            "health_aware": HealthAwareStrategy(),
        }

    def resolve_replica_group(self, model: str) -> str:
        return self._registry.resolve_replica_group(model)

    async def choose_provider(
        self,
        model: str,
        exclude_provider_names: set[str] | None = None,
    ) -> ProviderSelection:
        replica_group = self.resolve_replica_group(model)
        providers = self._registry.list_candidates(
            replica_group,
            exclude_provider_names=exclude_provider_names,
            healthy_only=True,
        )
        if not providers:
            raise RoutingError(f"No enabled providers available for replica group '{replica_group}'.")

        strategy_name = self._registry.get_strategy(replica_group)
        strategy = self._strategies[strategy_name]
        provider = await strategy.choose(replica_group, providers)
        return self._selection(provider, replica_group, strategy_name)

    def _selection(
        self,
        provider: ProviderRecord,
        replica_group: str,
        strategy_name: str,
    ) -> ProviderSelection:
        return ProviderSelection(
            provider=provider.provider,
            replica_group=replica_group,
            strategy=strategy_name,
        )
