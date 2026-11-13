"""Agent registry."""

from __future__ import annotations

from .base import AgentTurn, AgentUnderTest, AgentUnavailable
from .oracle import OracleAgent
from .sloppy import SloppyAgent

__all__ = [
    "AgentTurn",
    "AgentUnderTest",
    "AgentUnavailable",
    "OracleAgent",
    "SloppyAgent",
    "build_agent",
]


def build_agent(name: str) -> AgentUnderTest:
    key = name.strip().lower()
    if key == "oracle":
        return OracleAgent()
    if key == "sloppy":
        return SloppyAgent()
    if key == "gemini":
        from .gemini import GeminiAgent

        return GeminiAgent()
    raise ValueError(f"unknown agent {name!r}; choose oracle, sloppy or gemini")
