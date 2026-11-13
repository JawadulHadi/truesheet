"""The interface every agent under test implements.

Text-mode first. The same interface gets implemented later by a Gemini-backed
text agent and then by a LiveKit voice agent that wraps the same conversation
logic around an STT/TTS pipeline. Nothing in the evaluator knows or cares which
one it is talking to.
"""

from __future__ import annotations

from dataclasses import dataclass

from truesheet.backend import TimesheetBackend
from truesheet.domain import Employee, Job, Scenario

from ..schema import KIND_SPEECH


@dataclass
class AgentTurn:
    text: str
    kind: str = KIND_SPEECH


class AgentUnavailable(RuntimeError):
    """The agent cannot run here (missing package, key, or network).

    This is deliberately *not* a failed scenario. A missing API key says nothing
    about conversation quality, and reporting it as "0 of 35 passed" invites
    exactly the wrong conclusion. The harness lets this propagate and the CLI
    exits with its own code so a red build is never confused with a bad agent.
    """


class AgentUnderTest:
    """Base class. Subclasses implement `opening` and `respond`."""

    name: str = "unnamed"
    # Rough cost model, filled in by agents that actually spend money.
    usd_per_call: float = 0.0

    def preflight(self) -> None:
        """Raise AgentUnavailable if this agent cannot run in this environment.

        Checked once, before any scenario runs, so a configuration problem is
        reported as a configuration problem.
        """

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
