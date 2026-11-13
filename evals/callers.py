"""Callers feed utterances to the agent under test.

A scripted caller is a transcript, not a person: deterministic, reproducible,
and boring on purpose. The point of the first harness is regression detection,
not realism. An LLM-driven caller lands in phase two and plugs into the same
interface.
"""

from __future__ import annotations

from typing import Protocol


class Caller(Protocol):
    name: str

    def next_utterance(self) -> str | None:
        """Return the next thing the human says, or None when they hang up."""


class ScriptedCaller:
    """Plays back a fixed list of utterances."""

    name = "scripted"

    def __init__(self, turns: list[str]) -> None:
        self._turns = list(turns)
        self._index = 0

    def next_utterance(self) -> str | None:
        if self._index >= len(self._turns):
            return None
        text = self._turns[self._index]
        self._index += 1
        return text

    @property
    def exhausted(self) -> bool:
        return self._index >= len(self._turns)
