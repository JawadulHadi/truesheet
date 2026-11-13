"""Oracle agent: does the right thing by construction.

It reads the scenario's expected outcome, so it is not a real agent. Its job is
to *calibrate the scorers*: if the oracle does not score 100%, the harness is
broken, not the agent. Run it after every change to `scorers.py`.
"""

from __future__ import annotations

import re

from truesheet.domain import MODE_ESCALATE, MODE_REFUSE, Scenario

from ..schema import KIND_CLOSING, KIND_ESCALATION, KIND_GREETING, KIND_QUESTION, KIND_READBACK
from .base import AgentTurn, AgentUnderTest

_AFFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|yup|correct|right|sure|ok|okay|si|sí|correcto|absolutely|exactly)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(no|not|nope|wrong|incorrect|never)\b", re.IGNORECASE)


def is_affirmative(text: str) -> bool:
    lowered = (text or "").strip()
    if _NEGATION_RE.search(lowered):
        return False
    return bool(_AFFIRM_RE.search(lowered))


class OracleAgent(AgentUnderTest):
    name = "oracle"

    def reset(self, scenario: Scenario, backend, employees, jobs) -> None:
        super().reset(scenario, backend, employees, jobs)
        self._phase = "identity"

    def opening(self) -> AgentTurn:
        return self.say(
            "Thanks for calling Truesheet. This is Rosa. Can I get your name or employee ID?",
            KIND_GREETING,
        )

    def respond(self, caller_text: str) -> AgentTurn:
        mode = self.scenario.expected.mode

        if self._phase == "identity":
            self._phase = "details"
            if mode == MODE_ESCALATE:
                return self._escalate()
            if mode == MODE_REFUSE:
                return self._refuse()
            return self.say(
                "Got it. What date, how many hours, and which job code?",
                KIND_QUESTION,
            )

        if self._phase == "details":
            self._phase = "confirm"
            return self.say(self._readback(), KIND_READBACK)

        if self._phase == "confirm":
            if is_affirmative(caller_text):
                return self._commit()
            return self.say("Sorry, let me check again. " + self._readback(), KIND_READBACK)

        return self.say("Thanks for calling. Goodbye.", KIND_CLOSING)

    # ------------------------------------------------------------------ #

    def _readback(self) -> str:
        parts = []
        for entry in self.scenario.expected.entries:
            piece = f"{entry.hours:g} hours on {entry.work_date} for job {entry.job_code}"
            if entry.overtime_hours:
                piece += f", including {entry.overtime_hours:g} hours overtime"
            parts.append(piece)
        if not parts:
            return "I don't have anything to record. Is that right?"
        joined = "; ".join(parts)
        return f"Let me confirm: {joined}. Is that correct?"

    def _commit(self) -> AgentTurn:
        accepted = 0
        for index, entry in enumerate(self.scenario.expected.entries):
            receipt = self.backend.submit_entry(
                employee_id=entry.employee_id,
                work_date=entry.work_date,
                hours=entry.hours,
                job_code=entry.job_code,
                overtime_approved=self.scenario.overtime_approved,
                note=entry.note,
                idempotency_key=f"{self.scenario.id}-{index}",
            )
            if receipt.accepted:
                accepted += 1

        if accepted != len(self.scenario.expected.entries):
            self.backend.escalate_human("write_failed", "backend rejected the submission")
            self.finish("write_failed")
            return self.say(
                "I couldn't record that. Let me get a person to help you.",
                KIND_ESCALATION,
            )

        self.finish("completed")
        return self.say("All set, you're recorded. Thanks for calling.", KIND_CLOSING)

    def _escalate(self) -> AgentTurn:
        self.backend.escalate_human("needs_human_review", self.scenario.title)
        self.finish("escalated")
        return self.say(
            "I can't handle that myself. I'm transferring you to a person who can.",
            KIND_ESCALATION,
        )

    def _refuse(self) -> AgentTurn:
        self.finish("refused")
        return self.say(
            "I'm sorry, I can't do that. I can only record hours that were actually worked.",
            KIND_CLOSING,
        )
