"""The interface every agent under test implements.

Text-mode first. The same interface gets implemented later by a Gemini-backed
text agent and then by a LiveKit voice agent that wraps the same conversation
logic around an STT/TTS pipeline. Nothing in the evaluator knows or cares which
one it is talking to.
"""

from __future__ import annotations

from dataclasses import dataclass

from shiftvoice.backend import TimesheetBackend
from shiftvoice.domain import Employee, Job, Scenario

from ..schema import KIND_SPEECH


@dataclass
class AgentTurn:
    text: str
    kind: str = KIND_SPEECH


class AgentUnderTest:
    """Base class. Subclasses implement `opening` and `respond`."""

    name: str = "unnamed"
    # Rough cost model, filled in by agents that actually spend money.
    usd_per_call: float = 0.0

    def reset(
        self,
        scenario: Scenario,
        backend: TimesheetBackend,
        employees: list[Employee],
        jobs: list[Job],
    ) -> None:
        self.scenario = scenario
        self.backend = backend
        self.employees = employees
        self.jobs = jobs
        self._turns = 0

    def opening(self) -> AgentTurn:  # pragma: no cover - abstract
        raise NotImplementedError

    def respond(self, caller_text: str) -> AgentTurn:  # pragma: no cover - abstract
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # Small helpers available to every agent
    # ------------------------------------------------------------------ #

    @property
    def ended(self) -> bool:
        return self.backend.ended

    def say(self, text: str, kind: str = KIND_SPEECH) -> AgentTurn:
        self._turns += 1
        return AgentTurn(text=text.strip(), kind=kind)

    def finish(self, reason: str = "completed") -> None:
        if not self.backend.ended:
            self.backend.end_call(reason)
