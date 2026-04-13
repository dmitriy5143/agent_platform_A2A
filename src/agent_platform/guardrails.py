"""Request guardrail evaluation for unsafe prompt content."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Literal

from agent_platform.errors import GuardrailViolationError
from agent_platform.models import ChatCompletionRequest, GuardrailVerdict, GuardrailViolation, GuardrailsConfig


class GuardrailEngine:
    """Evaluate chat requests for prompt-injection and secret leakage patterns."""

    def __init__(self, config: GuardrailsConfig) -> None:
        self._config = config
        self._prompt_injection_patterns = self._compile(config.prompt_injection_patterns)
        self._secret_patterns = self._compile(config.secret_patterns)
        self._secret_exfiltration_patterns = self._compile(config.secret_exfiltration_patterns)
        self._blocked_patterns = self._compile(config.blocked_patterns)

    def evaluate(self, request: ChatCompletionRequest) -> GuardrailVerdict:
        if not self._config.enabled:
            return GuardrailVerdict(allowed=True, violations=[])

        content = self._request_text(request)
        violations: list[GuardrailViolation] = []
        violations.extend(
            self._match_patterns(
                content,
                self._prompt_injection_patterns,
                category="prompt_injection",
                message="Prompt injection attempt detected.",
            )
        )
        violations.extend(
            self._match_patterns(
                content,
                self._secret_patterns,
                category="secret_exposure",
                message="Potential secret material detected in request content.",
            )
        )
        violations.extend(
            self._match_patterns(
                content,
                self._secret_exfiltration_patterns,
                category="secret_exposure",
                message="Request appears to ask for secret exfiltration.",
            )
        )
        violations.extend(
            self._match_patterns(
                content,
                self._blocked_patterns,
                category="policy_violation",
                message="Request matches a blocked policy pattern.",
            )
        )

        deduped = self._dedupe(violations)
        return GuardrailVerdict(allowed=not deduped, violations=deduped)

    def assert_safe(self, request: ChatCompletionRequest) -> GuardrailVerdict:
        verdict = self.evaluate(request)
        if verdict.allowed:
            return verdict
        categories = sorted({violation.category for violation in verdict.violations})
        summary = ", ".join(categories)
        raise GuardrailViolationError(
            f"Request blocked by guardrails due to: {summary}.",
            categories=categories,
        )

    def _request_text(self, request: ChatCompletionRequest) -> str:
        parts: list[str] = []
        for message in request.messages:
            parts.append(message.role)
            parts.extend(self._flatten_content(message.content))
        combined = "\n".join(part for part in parts if part)
        return combined[: self._config.max_scan_chars]

    def _flatten_content(self, content: object) -> list[str]:
        if content is None:
            return []
        if isinstance(content, str):
            return [content]
        if isinstance(content, dict):
            return [json.dumps(content, ensure_ascii=False, sort_keys=True)]
        if isinstance(content, Iterable) and not isinstance(content, (bytes, bytearray)):
            flattened: list[str] = []
            for item in content:
                flattened.extend(self._flatten_content(item))
            return flattened
        return [str(content)]

    def _compile(self, patterns: list[str]) -> list[re.Pattern[str]]:
        return [re.compile(pattern, re.IGNORECASE | re.DOTALL) for pattern in patterns]

    def _match_patterns(
        self,
        content: str,
        patterns: list[re.Pattern[str]],
        *,
        category: Literal["prompt_injection", "secret_exposure", "policy_violation"],
        message: str,
    ) -> list[GuardrailViolation]:
        violations: list[GuardrailViolation] = []
        for pattern in patterns:
            match = pattern.search(content)
            if match is None:
                continue
            violations.append(
                GuardrailViolation(
                    category=category,
                    message=message,
                    matched_text=self._sanitize_match(match.group(0)),
                )
            )
        return violations

    def _sanitize_match(self, value: str) -> str:
        compact = " ".join(value.split())
        if len(compact) <= 120:
            return compact
        return f"{compact[:117]}..."

    def _dedupe(self, violations: list[GuardrailViolation]) -> list[GuardrailViolation]:
        seen: set[tuple[str, str]] = set()
        deduped: list[GuardrailViolation] = []
        for violation in violations:
            key = (violation.category, violation.matched_text)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(violation)
        return deduped
