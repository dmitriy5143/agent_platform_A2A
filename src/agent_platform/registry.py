"""Placeholder registry seam for future A2A agents."""

from __future__ import annotations

from agent_platform.models import AgentRecord


class AgentRegistry:
    """In-memory registry reserved for future platform levels."""

    def __init__(self) -> None:
        self._records: dict[str, AgentRecord] = {}

    def register(self, record: AgentRecord) -> None:
        self._records[record.name] = record

    def list(self) -> list[AgentRecord]:
        return list(self._records.values())

