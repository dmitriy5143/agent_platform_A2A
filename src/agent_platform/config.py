"""Configuration loading helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from agent_platform.errors import ConfigurationError
from agent_platform.models import GatewayConfig, ProviderConfig


_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def load_gateway_config(path: str | os.PathLike[str]) -> GatewayConfig:
    """Load and validate YAML configuration."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    raw = _expand_env_placeholders(raw)
    config = GatewayConfig.model_validate(raw)
    _validate_config(config)
    return config


def _expand_env_placeholders(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            _expand_env_placeholders(key): _expand_env_placeholders(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_expand_env_placeholders(item) for item in value]
    if isinstance(value, str):
        return _ENV_PATTERN.sub(_replace_env_match, value)
    return value


def _replace_env_match(match: re.Match[str]) -> str:
    name = match.group(1)
    default = match.group(2)
    return os.getenv(name, default or "")


def _validate_config(config: GatewayConfig) -> None:
    if not config.providers:
        raise ConfigurationError("At least one provider must be configured.")

    enabled_providers_by_group: dict[str, int] = {}
    provider_names = set()
    for provider in config.providers:
        if provider.name in provider_names:
            raise ConfigurationError(f"Duplicate provider name: {provider.name}")
        provider_names.add(provider.name)
        _validate_provider(provider, config)
        if provider.enabled:
            enabled_providers_by_group[provider.replica_group] = (
                enabled_providers_by_group.get(provider.replica_group, 0) + 1
            )

    if not config.routes:
        raise ConfigurationError("At least one model route must be configured.")

    for model_name, replica_group in config.routes.items():
        if replica_group not in config.replica_groups:
            raise ConfigurationError(
                f"Route '{model_name}' points to unknown replica group '{replica_group}'."
            )
        if enabled_providers_by_group.get(replica_group, 0) == 0:
            raise ConfigurationError(
                f"Route '{model_name}' points to replica group '{replica_group}' without enabled providers."
            )

    _validate_security(config)


def _validate_provider(provider: ProviderConfig, config: GatewayConfig) -> None:
    if provider.replica_group not in config.replica_groups:
        raise ConfigurationError(
            f"Provider '{provider.name}' references unknown replica group '{provider.replica_group}'."
        )
    if provider.weight < 1:
        raise ConfigurationError(f"Provider '{provider.name}' weight must be >= 1.")
    if provider.priority < 0:
        raise ConfigurationError(f"Provider '{provider.name}' priority must be >= 0.")
    if provider.timeout <= 0:
        raise ConfigurationError(f"Provider '{provider.name}' timeout must be > 0.")
    if provider.cooldown_seconds <= 0:
        raise ConfigurationError(f"Provider '{provider.name}' cooldown_seconds must be > 0.")
    if provider.input_cost_per_1k_tokens < 0:
        raise ConfigurationError(
            f"Provider '{provider.name}' input_cost_per_1k_tokens must be >= 0."
        )
    if provider.output_cost_per_1k_tokens < 0:
        raise ConfigurationError(
            f"Provider '{provider.name}' output_cost_per_1k_tokens must be >= 0."
        )


def _validate_security(config: GatewayConfig) -> None:
    auth = config.security.auth
    if auth.enabled:
        if not auth.agent_tokens and not auth.admin_tokens:
            raise ConfigurationError(
                "Security auth is enabled but no agent_tokens or admin_tokens are configured."
            )
        if not auth.llm_tokens and not auth.admin_tokens:
            raise ConfigurationError(
                "Security auth is enabled but no llm_tokens or admin_tokens are configured."
            )
    if config.security.guardrails.max_scan_chars <= 0:
        raise ConfigurationError("Guardrails max_scan_chars must be > 0.")
