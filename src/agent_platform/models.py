"""Pydantic models shared across the gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"] | str
    content: Any
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible request model with permissive extra fields."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None

    def openai_payload(self) -> dict[str, Any]:
        """Return an OpenAI-compatible JSON payload."""
        return self.model_dump(exclude_none=True)


class ProviderConfig(BaseModel):
    """Configuration for a single provider replica."""

    name: str
    type: Literal["openai", "anthropic"]
    base_url: str
    api_key_env: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)
    replica_group: str
    weight: int = 1
    timeout: float = 60.0
    enabled: bool = True


class ReplicaGroupConfig(BaseModel):
    """Balancing behavior for a named replica group."""

    strategy: Literal["round_robin", "smooth_weighted_round_robin"] = "round_robin"


class GatewayConfig(BaseModel):
    """Top-level configuration loaded from YAML."""

    providers: list[ProviderConfig]
    routes: dict[str, str]
    replica_groups: dict[str, ReplicaGroupConfig]


class ProviderSelection(BaseModel):
    """Resolved provider replica for a request."""

    provider: ProviderConfig
    replica_group: str
    strategy: str


class ErrorResponse(BaseModel):
    """OpenAI-like error payload."""

    error: dict[str, Any]


class AgentRecord(BaseModel):
    """Reserved type for future A2A agent registrations."""

    name: str
    metadata: dict[str, Any] = Field(default_factory=dict)
