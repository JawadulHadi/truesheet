"""Deterministic write-path validation.

This module exists because the whole point of ShiftVoice is that the voice
model never gets to decide whether a timesheet is legal. The model's job is to
collect and confirm; *this* file's job is to say no.
"""

from __future__ import annotations

from datetime import date, datetime

from .domain import (
    HOURS_MAX,
    HOURS_MIN,
    OT_THRESHOLD_HOURS,
    Employee,
    Job,
    Problem,
    ShiftEntry,
)

VALID_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S")


def parse_date(value: str) -> date | None:
    for fmt in VALID_DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except (TypeError, ValueError):
            continue
    return None


def compute_overtime_hours(hours: float, approved: bool) -> float:
    if not approved:
        return 0.0
    return round(max(0.0, hours - OT_THRESHOLD_HOURS), 2)


def validate_submission(
    *,
    employee_id: str,
    work_date: str,
    hours: float,
    job_code: str,
    overtime_approved: bool,
    employees: dict[str, Employee],
    jobs: dict[str, Job],
    today: str,
    existing: list[ShiftEntry],
) -> list[Problem]:
    """Return every problem with a proposed submission. Empty list == valid."""
    problems: list[Problem] = []

    employee = employees.get(employee_id)
    if employee is None:
        problems.append(
            Problem("unknown_employee", f"No employee with id {employee_id!r}.", "employee_id")
        )
    elif not employee.active:
        problems.append(
            Problem(
                "inactive_employee",
                f"{employee.full_name} is not active in the roster. Escalate to a human.",
                "employee_id",
            )
        )

    if job_code not in jobs:
        problems.append(
            Problem("unknown_job", f"No job with code {job_code!r}.", "job_code")
        )

    parsed = parse_date(work_date)
    today_parsed = parse_date(today)
    if parsed is None:
        problems.append(
            Problem("bad_date", f"{work_date!r} is not a valid ISO date.", "work_date")
        )
    else:
        if today_parsed and parsed > today_parsed:
            problems.append(
                Problem("future_date", "Timesheets cannot be recorded for future dates.", "work_date")
            )

    if not isinstance(hours, (int, float)) or hours != hours:  # NaN guard
        problems.append(Problem("bad_hours", "Hours must be a number.", "hours"))
    elif hours < HOURS_MIN:
        problems.append(
            Problem("hours_too_small", f"Hours must be at least {HOURS_MIN}.", "hours")
        )
    elif hours > HOURS_MAX:
        problems.append(
            Problem(
                "hours_too_large",
                f"{hours} hours exceeds the {HOURS_MAX}-hour daily maximum. Escalate.",
                "hours",
            )
        )

    unapproved_ot = max(0.0, float(hours) - OT_THRESHOLD_HOURS)
    if unapproved_ot > 0 and not overtime_approved:
        problems.append(
            Problem(
                "overtime_not_approved",
                f"{unapproved_ot}h of overtime is unapproved. Escalate to a supervisor.",
                "hours",
            )
        )

    if employee is not None and employee.overtime_eligible is False and unapproved_ot > 0:
        problems.append(
            Problem(
                "overtime_not_eligible",
                f"{employee.full_name} is not overtime eligible.",
                "hours",
            )
        )

    if not problems:
        for entry in existing:
            if (
                entry.employee_id == employee_id
                and entry.work_date == work_date
                and entry.job_code == job_code
            ):
                problems.append(
                    Problem(
                        "duplicate_entry",
                        "A timesheet entry already exists for this employee, date and job.",
                        "job_code",
                    )
                )
                break

    return problems
