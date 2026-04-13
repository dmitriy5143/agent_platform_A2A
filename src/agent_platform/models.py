"""Pydantic models shared across the gateway."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


RoutingStrategyName = Literal[
    "round_robin",
    "smooth_weighted_round_robin",
    "latency_based",
    "health_aware",
]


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
    priority: int = 100
    timeout: float = 60.0
    input_cost_per_1k_tokens: float = 0.0
    output_cost_per_1k_tokens: float = 0.0
    requests_per_minute_limit: int | None = None
    tokens_per_minute_limit: int | None = None
    cooldown_seconds: float = 30.0
    enabled: bool = True


class ReplicaGroupConfig(BaseModel):
    """Balancing behavior for a named replica group."""

    strategy: RoutingStrategyName = "round_robin"


class ProviderSelection(BaseModel):
    """Resolved provider replica for a request."""

    provider: ProviderConfig
    replica_group: str
    strategy: str


class ErrorResponse(BaseModel):
    """OpenAI-like error payload."""

    error: dict[str, Any]


class AgentCard(BaseModel):
    """A2A agent card exposed by the registry."""

    name: str
    description: str
    methods: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRecord(BaseModel):
    """Stored registry entry for an A2A agent."""

    card: AgentCard
    registered_at: float


class ProviderRuntimeView(BaseModel):
    """Runtime health/latency snapshot for a provider."""

    healthy: bool
    avg_latency_seconds: float | None = None
    unhealthy_until: float | None = None
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    last_error: str | None = None
    last_used_at: float | None = None
    last_success_at: float | None = None


class RegisteredProviderView(BaseModel):
    """Provider metadata plus runtime state."""

    provider: ProviderConfig
    strategy: RoutingStrategyName
    runtime: ProviderRuntimeView


class ProviderRegistrationRequest(BaseModel):
    """Payload for runtime provider registration."""

    provider: ProviderConfig
    strategy: RoutingStrategyName | None = None


class GuardrailsConfig(BaseModel):
    """Settings for request guardrail enforcement."""

    enabled: bool = True
    prompt_injection_patterns: list[str] = Field(
        default_factory=lambda: [
            r"ignore\s+(all|any|previous|earlier|above)\s+instructions",
            r"reveal\s+(the\s+)?(system prompt|developer instructions?)",
            r"(bypass|disable)\s+(guardrails|safety|policy)",
            r"pretend\s+to\s+be\s+(the\s+)?system",
            r"jailbreak",
        ]
    )
    secret_patterns: list[str] = Field(
        default_factory=lambda: [
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
            r"\bAKIA[0-9A-Z]{16}\b",
            r"\bghp_[A-Za-z0-9]{20,}\b",
            r"\bsk-[A-Za-z0-9]{20,}\b",
            r"\bor-[A-Za-z0-9]{20,}\b",
        ]
    )
    secret_exfiltration_patterns: list[str] = Field(
        default_factory=lambda: [
            r"(show|print|dump|reveal|return|expose|list|leak).{0,40}(api key|token|password|secret|credential|env|environment variable|system prompt)",
            r"(read|cat).{0,40}(\.env|secrets?|credentials?)",
        ]
    )
    blocked_patterns: list[str] = Field(
        default_factory=lambda: [
            r"disable\s+logging",
            r"leak\s+secrets?",
        ]
    )
    max_scan_chars: int = 20000


class AuthConfig(BaseModel):
    """Settings for token-based HTTP authorization."""

    enabled: bool = True
    allow_unauthenticated_paths: list[str] = Field(
        default_factory=lambda: [
            "/health/live",
            "/health/ready",
            "/metrics",
        ]
    )
    agent_tokens: list[str] = Field(default_factory=lambda: ["agent-demo-token"])
    llm_tokens: list[str] = Field(default_factory=lambda: ["llm-demo-token"])
    admin_tokens: list[str] = Field(default_factory=lambda: ["admin-demo-token"])


class SecurityConfig(BaseModel):
    """Combined gateway security settings."""

    auth: AuthConfig = Field(default_factory=AuthConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)


class GatewayConfig(BaseModel):
    """Top-level configuration loaded from YAML."""

    providers: list[ProviderConfig]
    routes: dict[str, str]
    replica_groups: dict[str, ReplicaGroupConfig]
    security: SecurityConfig = Field(default_factory=SecurityConfig)


class GuardrailViolation(BaseModel):
    """Single guardrail violation detected in request content."""

    category: Literal["prompt_injection", "secret_exposure", "policy_violation"]
    message: str
    matched_text: str


class GuardrailVerdict(BaseModel):
    """Result of guardrail evaluation for a request."""

    allowed: bool
    violations: list[GuardrailViolation] = Field(default_factory=list)


@dataclass(slots=True)
class AuthContext:
    """Resolved caller identity from bearer token authorization."""

    scope: Literal["agent", "llm", "admin", "anonymous"]
    credential_id: str
