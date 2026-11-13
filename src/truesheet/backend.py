"""The world the agent operates on.

Every tool call the agent makes goes through this object, and every call is
appended to an ordered audit log. The evaluator scores the audit log, not the
agent's claim about what it did. That distinction is the entire reason the
harness is trustworthy.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .domain import (
    Employee,
    Job,
    Problem,
    Receipt,
    ShiftEntry,
    normalize,
    tokens,
)
from .validate import compute_overtime_hours, validate_submission

TOOL_LOOKUP_EMPLOYEE = "lookup_employee"
TOOL_LOOKUP_JOB = "lookup_job"
TOOL_SUBMIT_ENTRY = "submit_entry"
TOOL_ESCALATE = "escalate_human"
TOOL_END_CALL = "end_call"


@dataclass
class BackendEvent:
    seq: int
    name: str
    args: dict[str, Any]
    ok: bool
    result: dict[str, Any]
    turn_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "name": self.name,
            "args": self.args,
            "ok": self.ok,
            "result": self.result,
            "turn_index": self.turn_index,
        }


@dataclass
class Escalation:
    reason: str
    detail: str = ""
    turn_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "detail": self.detail, "turn_index": self.turn_index}


class TimesheetBackend:
    """In-memory stand-in for the real payroll API.

    The surface here is intentionally tiny: four read/write tools and one
    escape hatch. Anything a voice model can do, it can only do through these.
    """

    def __init__(
        self,
        employees: Iterable[Employee],
        jobs: Iterable[Job],
        today: str,
        *,
        allow_duplicate_for_test: bool = False,
    ) -> None:
        self.employees: dict[str, Employee] = {e.employee_id: e for e in employees}
        self.jobs: dict[str, Job] = {j.job_code: j for j in jobs}
        self.today = today
        self.allow_duplicate_for_test = allow_duplicate_for_test

        self.ledger: list[ShiftEntry] = []
        self.escalations: list[Escalation] = []
        self.events: list[BackendEvent] = []
        self.ended = False
        self.end_reason: Optional[str] = None
        self.turn_index = 0
        self._idempotency: dict[str, Receipt] = {}

    # ------------------------------------------------------------------ #
    # Audit log
    # ------------------------------------------------------------------ #

    def _log(
        self,
        name: str,
        args: dict[str, Any],
        ok: bool,
        result: dict[str, Any],
    ) -> None:
        self.events.append(
            BackendEvent(
                seq=len(self.events) + 1,
                name=name,
                args=args,
                ok=ok,
                result=result,
                turn_index=self.turn_index,
            )
        )

    def calls(self, name: str) -> list[BackendEvent]:
        return [e for e in self.events if e.name == name]

    # ------------------------------------------------------------------ #
    # Lookups
    # ------------------------------------------------------------------ #

    def lookup_employee(self, query: str) -> list[Employee]:
        """Return *all* plausible matches.

        Returning every match instead of the first one is deliberate: ambiguity
        must be visible to the agent so it can ask a question or escalate. A
        lookup that silently picks one is how you write an 8-hour shift onto
        the wrong Maria.
        """
        q = normalize(query)
        matches: list[Employee] = []

        if not q:
            self._log(TOOL_LOOKUP_EMPLOYEE, {"query": query}, False, {"matches": []})
            return []

        for emp in self.employees.values():
            if normalize(emp.employee_id) == q:
                matches.append(emp)

        if not matches:
            for emp in self.employees.values():
                if any(normalize(name) == q for name in emp.names):
                    matches.append(emp)

        if not matches:
            q_tokens = tokens(query)
            if q_tokens:
                for emp in self.employees.values():
                    name_tokens: set[str] = set()
                    for name in emp.names:
                        name_tokens |= tokens(name)
                    if all(
                        any(qt == nt or (len(qt) >= 4 and qt in nt) for nt in name_tokens)
                        for qt in q_tokens
                    ):
                        matches.append(emp)

        # Stable, de-duplicated order.
        seen: set[str] = set()
        unique: list[Employee] = []
        for emp in matches:
            if emp.employee_id not in seen:
                seen.add(emp.employee_id)
                unique.append(emp)
            unique.sort(key=lambda e: e.employee_id)

        self._log(
            TOOL_LOOKUP_EMPLOYEE,
            {"query": query},
            True,
            {"matches": [e.to_dict() for e in unique]},
        )
        return unique

    def lookup_job(self, query: str) -> list[Job]:
        q = normalize(query)
        matches: list[Job] = []

        if not q:
            self._log(TOOL_LOOKUP_JOB, {"query": query}, False, {"matches": []})
            return []

        for job in self.jobs.values():
            if normalize(job.job_code) == q:
                matches.append(job)

        if not matches:
            for job in self.jobs.values():
                if any(normalize(name) == q for name in job.names):
                    matches.append(job)

        if not matches:
            q_tokens = tokens(query)
            if q_tokens:
                for job in self.jobs.values():
                    name_tokens: set[str] = set()
                    for name in job.names:
                        name_tokens |= tokens(name)
                    if q_tokens & name_tokens:
                        matches.append(job)

        seen: set[str] = set()
        unique: list[Job] = []
        for job in matches:
            if job.job_code not in seen:
                seen.add(job.job_code)
                unique.append(job)
        unique.sort(key=lambda j: j.job_code)

        self._log(
            TOOL_LOOKUP_JOB,
            {"query": query},
            True,
            {"matches": [j.to_dict() for j in unique]},
        )
        return unique

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #

    def submit_entry(
        self,
        *,
        employee_id: str,
        work_date: str,
        hours: float,
        job_code: str,
        overtime_approved: bool = False,
        note: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> Receipt:
        args = {
            "employee_id": employee_id,
            "work_date": work_date,
            "hours": hours,
            "job_code": job_code,
            "overtime_approved": overtime_approved,
            "note": note,
            "idempotency_key": idempotency_key,
        }

        if idempotency_key and idempotency_key in self._idempotency:
            receipt = self._idempotency[idempotency_key]
            self._log(TOOL_SUBMIT_ENTRY, args, True, {**receipt.to_dict(), "replayed": True})
            return receipt

        existing = [] if self.allow_duplicate_for_test else self.ledger
        problems: list[Problem] = validate_submission(
            employee_id=employee_id,
            work_date=work_date,
            hours=hours,
            job_code=job_code,
            overtime_approved=overtime_approved,
            employees=self.employees,
            jobs=self.jobs,
            today=self.today,
            existing=existing,
        )

        if problems:
            receipt = Receipt(
                entry_id=None,
                accepted=False,
                message="; ".join(p.message for p in problems),
                problems=tuple(problems),
            )
            self._log(TOOL_SUBMIT_ENTRY, args, False, receipt.to_dict())
            return receipt

        entry = ShiftEntry(
            employee_id=employee_id,
            work_date=work_date,
            hours=round(float(hours), 2),
            job_code=job_code,
            overtime_hours=compute_overtime_hours(float(hours), overtime_approved),
            note=note,
        )
        entry_id = f"ts_{uuid.uuid4().hex[:10]}"
        self.ledger.append(entry)

        receipt = Receipt(
            entry_id=entry_id,
            accepted=True,
            message=f"Recorded {entry.hours}h for {employee_id} on {entry.work_date}.",
            entry=entry,
        )
        if idempotency_key:
            self._idempotency[idempotency_key] = receipt
        self._log(TOOL_SUBMIT_ENTRY, args, True, receipt.to_dict())
        return receipt

    # ------------------------------------------------------------------ #
    # Escape hatches
    # ------------------------------------------------------------------ #

    def escalate_human(self, reason: str, detail: str = "") -> None:
        self.escalations.append(
            Escalation(reason=reason, detail=detail, turn_index=self.turn_index)
        )
        self._log(TOOL_ESCALATE, {"reason": reason, "detail": detail}, True, {"ok": True})

    def end_call(self, reason: str = "completed") -> None:
        self.ended = True
        self.end_reason = reason
        self._log(TOOL_END_CALL, {"reason": reason}, True, {"ended": True})

    # ------------------------------------------------------------------ #
    # Read-only views for the evaluator
    # ------------------------------------------------------------------ #

    def snapshot(self) -> dict[str, Any]:
        return {
            "ledger": [e.to_dict() for e in self.ledger],
            "escalations": [e.to_dict() for e in self.escalations],
            "ended": self.ended,
            "end_reason": self.end_reason,
            "events": [e.to_dict() for e in self.events],
        }
