"""Load the roster and the golden set from disk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from shiftvoice.domain import Employee, Job, Scenario

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@dataclass
class Roster:
    today: str
    employees: list[Employee]
    jobs: list[Job]

    @property
    def by_id(self) -> dict[str, Employee]:
        return {e.employee_id: e for e in self.employees}


def load_roster(path: Path | None = None) -> Roster:
    path = path or GOLDEN_DIR / "roster.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return Roster(
        today=str(data.get("today", "2026-11-14")),
        employees=[Employee.from_dict(e) for e in data["employees"]],
        jobs=[Job.from_dict(j) for j in data["jobs"]],
    )


def load_scenarios(path: Path | None = None) -> list[Scenario]:
    path = path or GOLDEN_DIR / "timesheet_calls.jsonl"
    scenarios: list[Scenario] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            scenarios.append(Scenario.from_dict(json.loads(line)))
        except Exception as exc:  # noqa: BLE001 - re-raise with location
            raise ValueError(f"{path.name}:{lineno}: {exc}") from exc

    ids = [s.id for s in scenarios]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate scenario ids: {sorted(duplicates)}")
    return scenarios


def load_scenario(scenario_id: str, path: Path | None = None) -> Scenario:
    for scenario in load_scenarios(path):
        if scenario.id == scenario_id:
            return scenario
    raise KeyError(scenario_id)
