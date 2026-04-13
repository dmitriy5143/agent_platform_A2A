"""Custom exceptions used across the gateway."""


class AgentPlatformError(Exception):
    """Base class for platform-specific failures."""


class ConfigurationError(AgentPlatformError):
    """Raised when application configuration is invalid."""


class RoutingError(AgentPlatformError):
    """Raised when a request cannot be routed to a provider group."""


class UpstreamRequestError(AgentPlatformError):
    """Raised when an upstream provider request fails before streaming begins."""


class UpstreamStreamError(AgentPlatformError):
    """Raised when an upstream provider fails during streaming."""


class AuthorizationError(AgentPlatformError):
    """Raised when a caller is not authorized to access an endpoint."""

    def __init__(self, message: str, *, reason: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


class GuardrailViolationError(AgentPlatformError):
    """Raised when request guardrails reject an unsafe prompt."""

    def __init__(self, message: str, *, categories: list[str]) -> None:
        super().__init__(message)
        self.categories = categories
