"""Provider adapter factory."""

from __future__ import annotations

import httpx

from agent_platform.errors import ConfigurationError
from agent_platform.models import ProviderConfig
from agent_platform.providers.anthropic import build_anthropic_client
from agent_platform.providers.base import ProviderClient
from agent_platform.providers.openai import build_openai_client


def create_provider_client(config: ProviderConfig, client: httpx.AsyncClient) -> ProviderClient:
    """Create a concrete adapter for the configured provider type."""
    if config.type == "openai":
        return build_openai_client(config, client)
    if config.type == "anthropic":
        return build_anthropic_client(config, client)
    raise ConfigurationError(f"Unsupported provider type: {config.type}")

