"""Token-based HTTP authorization helpers."""

from __future__ import annotations

import hashlib

from agent_platform.errors import AuthorizationError
from agent_platform.models import AuthConfig, AuthContext


class TokenAuthorizer:
    """Authorize HTTP requests using static bearer tokens per caller scope."""

    def __init__(self, config: AuthConfig) -> None:
        self._config = config
        self._tokens_by_scope = {
            "agent": set(token for token in config.agent_tokens if token),
            "llm": set(token for token in config.llm_tokens if token),
            "admin": set(token for token in config.admin_tokens if token),
        }

    def authorize(self, path: str, method: str, authorization_header: str | None) -> AuthContext:
        if not self._config.enabled or self._is_unauthenticated_path(path):
            return AuthContext(scope="anonymous", credential_id="public")

        required_scopes = self._required_scopes(path, method)
        token = self._extract_bearer_token(authorization_header)
        scope = self._lookup_scope(token)
        if scope is None:
            raise AuthorizationError(
                "Bearer token is invalid or expired.",
                reason="invalid_token",
                status_code=401,
            )
        if scope != "admin" and scope not in required_scopes:
            raise AuthorizationError(
                f"Token scope '{scope}' is not allowed for {method} {path}.",
                reason="insufficient_scope",
                status_code=403,
            )
        return AuthContext(scope=scope, credential_id=self._credential_id(token))

    def _is_unauthenticated_path(self, path: str) -> bool:
        return any(path.startswith(prefix) for prefix in self._config.allow_unauthenticated_paths)

    def _required_scopes(self, path: str, method: str) -> set[str]:
        if path == "/v1/chat/completions":
            return {"agent"}
        if path.startswith("/v1/agents"):
            return {"agent"}
        if path.startswith("/v1/providers"):
            return {"llm"}
        return {"admin"}

    def _extract_bearer_token(self, authorization_header: str | None) -> str:
        if not authorization_header:
            raise AuthorizationError(
                "Missing Authorization header. Expected 'Bearer <token>'.",
                reason="missing_token",
                status_code=401,
            )
        scheme, _, token = authorization_header.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise AuthorizationError(
                "Malformed Authorization header. Expected 'Bearer <token>'.",
                reason="malformed_token",
                status_code=401,
            )
        return token.strip()

    def _lookup_scope(self, token: str) -> str | None:
        for scope in ("admin", "agent", "llm"):
            if token in self._tokens_by_scope[scope]:
                return scope
        return None

    def _credential_id(self, token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
