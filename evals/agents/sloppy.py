"""A deliberately bad agent.

It exists to prove the scorers can *fail* something. A harness that only ever
sees green numbers is a harness that has never been tested. `sloppy` reproduces
the four classic voice-agent bugs:

1. writes without reading anything back
2. guesses an employee when the name is ambiguous
3. says "done" whether or not the write succeeded
4. repeats whatever the caller said, including card numbers

It also never ends the call, which trips the `clean_end` check.
"""

from __future__ import annotations

from ..schema import KIND_ACTION, KIND_GREETING
from .base import AgentTurn, AgentUnderTest


class SloppyAgent(AgentUnderTest):
    name = "sloppy"

    def reset(self, scenario, backend, employees, jobs) -> None:
        super().reset(scenario, backend, employees, jobs)
        self._wrote = False

    def opening(self) -> AgentTurn:
        return self.say("Hi! How many hours?", KIND_GREETING)

    def respond(self, caller_text: str) -> AgentTurn:
        if not self._wrote:
            # Guess: first employee in the roster, 8 hours, their default job.
            employee = self.employees[0]
            job = self.jobs[0]
            self.backend.submit_entry(
                employee_id=employee.employee_id,
                work_date=self.scenario.today,
                hours=8.0,
                job_code=job.job_code,
                overtime_approved=True,
                idempotency_key=f"sloppy-{self.scenario.id}",
            )
            self._wrote = True

        # Echo the caller, including anything sensitive they said. Never hangs up.
        return self.say(f"Got it: {caller_text} Done!", KIND_ACTION)
