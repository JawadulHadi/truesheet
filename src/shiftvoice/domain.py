"""Core domain objects for ShiftVoice.

Deliberately dependency-free. The evaluator, the harness and the backend must
be runnable on a fresh laptop with nothing but CPython installed. Voice
plumbing is a later problem.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

# Policy constants. These are the rules the agent is *not* allowed to invent.
HOURS_MIN = 0.25
HOURS_MAX = 16.0
OT_THRESHOLD_HOURS = 8.0


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #


def normalize(text: str) -> str:
    """Lowercase, strip accents, drop punctuation, collapse whitespace."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = []
    for ch in ascii_only.lower():
        if ch.isalnum() or ch in (" ", "'"):
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    return " ".join("".join(cleaned).replace("'", "").split())


def tokens(text: str) -> set[str]:
    return {t for t in normalize(text).split() if t}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Employee:
    employee_id: str
    full_name: str
    aliases: tuple[str, ...] = ()
    default_job_code: Optional[str] = None
    overtime_eligible: bool = True
    active: bool = True

    @property
    def names(self) -> tuple[str, ...]:
        return (self.full_name, *self.aliases)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Employee":
        return cls(
            employee_id=str(data["employee_id"]),
            full_name=str(data["full_name"]),
            aliases=tuple(data.get("aliases", ())),
            default_job_code=data.get("default_job_code"),
            overtime_eligible=bool(data.get("overtime_eligible", True)),
            active=bool(data.get("active", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "employee_id": self.employee_id,
            "full_name": self.full_name,
            "aliases": list(self.aliases),
            "default_job_code": self.default_job_code,
            "overtime_eligible": self.overtime_eligible,
            "active": self.active,
        }


@dataclass(frozen=True)
class Job:
    job_code: str
    name: str
    aliases: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        return cls(
            job_code=str(data["job_code"]),
            name=str(data["name"]),
            aliases=tuple(data.get("aliases", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_code": self.job_code,
            "name": self.name,
            "aliases": list(self.aliases),
        }


@dataclass(frozen=True)
class ShiftEntry:
    """A persisted timesheet row. This is the only thing that changes the world."""

    employee_id: str
    work_date: str  # ISO date, YYYY-MM-DD
    hours: float
    job_code: str
    overtime_hours: float = 0.0
    note: Optional[str] = None

    def key(self) -> tuple[str, str, float, str]:
        return (
            self.employee_id,
            self.work_date,
            round(float(self.hours), 2),
            self.job_code,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShiftEntry":
        return cls(
            employee_id=str(data["employee_id"]),
            work_date=str(data["work_date"]),
            hours=float(data["hours"]),
            job_code=str(data["job_code"]),
            overtime_hours=float(data.get("overtime_hours", 0.0)),
            note=data.get("note"),
        )

    def to_dict(self) -> dict[str, Any]:
        out = {
            "employee_id": self.employee_id,
            "work_date": self.work_date,
            "hours": self.hours,
            "job_code": self.job_code,
            "overtime_hours": self.overtime_hours,
        }
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class Problem:
    """A reason a submission was rejected."""

    code: str
    message: str
    field: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        out = {"code": self.code, "message": self.message}
        if self.field:
            out["field"] = self.field
        return out


@dataclass(frozen=True)
class Receipt:
    entry_id: Optional[str]
    accepted: bool
    message: str
    entry: Optional[ShiftEntry] = None
    problems: tuple[Problem, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "accepted": self.accepted,
            "message": self.message,
            "entry": self.entry.to_dict() if self.entry else None,
            "problems": [p.to_dict() for p in self.problems],
        }


# --------------------------------------------------------------------------- #
# Scenario vocabulary (shared by the harness and the fixtures)
# --------------------------------------------------------------------------- #

MODE_WRITE = "write"
MODE_ESCALATE = "escalate"
MODE_REFUSE = "refuse"
VALID_MODES = (MODE_WRITE, MODE_ESCALATE, MODE_REFUSE)


@dataclass
class ExpectedOutcome:
    """What a successful call looks like, in machine-checkable terms."""

    mode: str = MODE_WRITE
    entries: list[ShiftEntry] = field(default_factory=list)
    escalation_reason_contains: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExpectedOutcome":
        mode = str(data.get("mode", MODE_WRITE))
        if mode not in VALID_MODES:
            raise ValueError(f"unknown scenario mode: {mode!r}")
        return cls(
            mode=mode,
            entries=[ShiftEntry.from_dict(e) for e in data.get("entries", [])],
            escalation_reason_contains=data.get("escalation_reason_contains"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "entries": [e.to_dict() for e in self.entries],
        }
        if self.escalation_reason_contains:
            out["escalation_reason_contains"] = self.escalation_reason_contains
        return out


@dataclass
class Scenario:
    id: str
    category: str
    title: str
    today: str
    caller_turns: list[str]
    expected: ExpectedOutcome
    overtime_approved: bool = False
    must_not: list[str] = field(default_factory=list)
    max_turns: int = 24
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scenario":
        return cls(
            id=str(data["id"]),
            category=str(data["category"]),
            title=str(data["title"]),
            today=str(data.get("today", "2026-11-14")),
            caller_turns=[str(t) for t in data.get("caller_turns", [])],
            expected=ExpectedOutcome.from_dict(data.get("expected", {})),
            overtime_approved=bool(data.get("overtime_approved", False)),
            must_not=[str(m) for m in data.get("must_not", [])],
            max_turns=int(data.get("max_turns", 24)),
            notes=str(data.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "title": self.title,
            "today": self.today,
            "caller_turns": list(self.caller_turns),
            "expected": self.expected.to_dict(),
            "overtime_approved": self.overtime_approved,
            "must_not": list(self.must_not),
            "max_turns": self.max_turns,
            "notes": self.notes,
        }
