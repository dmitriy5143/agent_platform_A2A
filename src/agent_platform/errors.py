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

