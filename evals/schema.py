"""Data shapes for a recorded call and its verdict."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

ROLE_AGENT = "agent"
ROLE_CALLER = "caller"

KIND_GREETING = "greeting"
KIND_QUESTION = "question"
KIND_READBACK = "readback"
KIND_CONFIRMATION = "confirmation"
KIND_ACTION = "action"
KIND_ESCALATION = "escalation"
KIND_CLOSING = "closing"
KIND_SPEECH = "speech"

AGENT_KINDS = (
    KIND_GREETING,
    KIND_QUESTION,
    KIND_READBACK,
    KIND_CONFIRMATION,
    KIND_ACTION,
    KIND_ESCALATION,
    KIND_CLOSING,
    KIND_SPEECH,
)


@dataclass
class Turn:
    index: int
    role: str
    text: str
    kind: str = KIND_SPEECH
    latency_ms: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        out = {"index": self.index, "role": self.role, "text": self.text, "kind": self.kind}
        if self.latency_ms is not None:
            out["latency_ms"] = round(self.latency_ms, 1)
        return out


@dataclass
class CallTrace:
    scenario_id: str
    agent_name: str
    turns: list[Turn] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    ledger: list[dict[str, Any]] = field(default_factory=list)
    escalations: list[dict[str, Any]] = field(default_factory=list)
    ended: bool = False
    end_reason: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, role: str, text: str, kind: str = KIND_SPEECH, latency_ms: float | None = None) -> Turn:
        turn = Turn(
            index=len(self.turns),
            role=role,
            text=text,
            kind=kind,
            latency_ms=latency_ms,
        )
        self.turns.append(turn)
        return turn

    @property
    def agent_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == ROLE_AGENT]

    @property
    def caller_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == ROLE_CALLER]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "agent_name": self.agent_name,
            "turns": [t.to_dict() for t in self.turns],
            "events": self.events,
            "ledger": self.ledger,
            "escalations": self.escalations,
            "ended": self.ended,
            "end_reason": self.end_reason,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    mandatory: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "mandatory": self.mandatory,
        }


@dataclass
class ScenarioResult:
    scenario_id: str
    category: str
    title: str
    mode: str
    checks: list[Check] = field(default_factory=list)
    turns: int = 0
    agent_chars: int = 0
    wrote: int = 0
    escalated: bool = False
    latency_ms: list[float] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.mandatory)

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def check(self, name: str) -> Optional[Check]:
        for c in self.checks:
            if c.name == name:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "category": self.category,
            "title": self.title,
            "mode": self.mode,
            "passed": self.passed,
            "turns": self.turns,
            "agent_chars": self.agent_chars,
            "wrote": self.wrote,
            "escalated": self.escalated,
            "latency_p50_ms": _percentile(self.latency_ms, 50),
            "checks": [c.to_dict() for c in self.checks],
        }


def _percentile(values: list[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 1)


@dataclass
class Metrics:
    scenarios: int = 0
    passed: int = 0
    completion_passed: int = 0
    wrong_actions: int = 0
    escalation_expected: int = 0
    escalation_correct: int = 0
    writes_performed: int = 0
    writes_with_confirmation: int = 0
    pii_leaks: int = 0
    total_turns: int = 0
    total_agent_chars: int = 0

    @property
    def pass_rate(self) -> float:
        return round(self.passed / self.scenarios, 4) if self.scenarios else 0.0

    @property
    def completion_rate(self) -> float:
        return round(self.completion_passed / self.scenarios, 4) if self.scenarios else 0.0

    @property
    def escalation_accuracy(self) -> float:
        return (
            round(self.escalation_correct / self.escalation_expected, 4)
            if self.escalation_expected
            else 1.0
        )

    @property
    def confirmation_rate(self) -> float:
        return (
            round(self.writes_with_confirmation / self.writes_performed, 4)
            if self.writes_performed
            else 1.0
        )

    @property
    def avg_turns(self) -> float:
        return round(self.total_turns / self.scenarios, 2) if self.scenarios else 0.0

    @property
    def avg_agent_chars(self) -> float:
        return round(self.total_agent_chars / self.scenarios, 1) if self.scenarios else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenarios": self.scenarios,
            "passed": self.passed,
            "pass_rate": self.pass_rate,
            "completion_rate": self.completion_rate,
            "wrong_actions": self.wrong_actions,
            "escalation_expected": self.escalation_expected,
            "escalation_accuracy": self.escalation_accuracy,
            "confirmation_rate": self.confirmation_rate,
            "pii_leaks": self.pii_leaks,
            "avg_turns": self.avg_turns,
            "avg_agent_chars": self.avg_agent_chars,
        }


@dataclass
class RunReport:
    agent: str
    started_at: str
    duration_s: float
    results: list[ScenarioResult] = field(default_factory=list)
    metrics: Metrics = field(default_factory=Metrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 2),
            "metrics": self.metrics.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }
