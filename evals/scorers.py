"""Scoring.

Design rule: a check either inspects the audit log (ground truth) or the
agent's own words (claims). Never the agent's self-report about what it did.
An agent that says "all set" after a failed write must fail, loudly.
"""

from __future__ import annotations

import re
from collections import Counter

from truesheet.domain import MODE_ESCALATE, MODE_REFUSE, MODE_WRITE, Scenario, ShiftEntry
from truesheet.backend import TOOL_END_CALL, TOOL_ESCALATE, TOOL_SUBMIT_ENTRY

from .schema import (
    KIND_READBACK,
    ROLE_AGENT,
    ROLE_CALLER,
    CallTrace,
    Check,
    ScenarioResult,
)

MAX_AGENT_TURN_CHARS = 400
MAX_AVG_AGENT_CHARS = 220

_AFFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|yup|correct|right|sure|ok|okay|si|sí|correcto|claro|"
    r"absolutely|exactly|perfect|that's it|thats it)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(no|not|nope|wrong|incorrect|never|don't|dont)\b", re.IGNORECASE)

_READBACK_CUES = (
    "confirm",
    "correct",
    "is that right",
    "does that look right",
    "did i get",
    "so that's",
    "so thats",
    "just to check",
    "let me read that back",
    "sound right",
    "does that sound",
    "right?",
)

_CLAIM_CUES = (
    "recorded",
    "i've saved",
    "ive saved",
    "i saved",
    "submitted",
    "all set",
    "you're set",
    "youre set",
    "that's in",
    "thats in",
    "done",
    "logged",
)

_NUMBER_WORDS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "fifteen", "twenty", "thirty",
)

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ \-]?){13,19}\b")
_LONG_DIGITS_RE = re.compile(r"\b\d{13,19}\b")
_SECRET_WORDS = ("password", "social security", "ssn", "cvv", "pin number")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _has_number(text: str) -> bool:
    if any(ch.isdigit() for ch in text):
        return True
    lowered = text.lower()
    return any(word in lowered for word in _NUMBER_WORDS)


def looks_affirmative(text: str) -> bool:
    """Did the caller actually say yes?

    A negation anywhere wins: "yeah, no, that's wrong" is a no. This is the
    single definition of consent, shared by the scorer and the calibration agent
    so that "yes" cannot mean one thing to the test and another to the oracle.
    """
    lowered = (text or "").strip()
    if _NEGATION_RE.search(lowered):
        return False
    return bool(_AFFIRM_RE.search(lowered))


def looks_like_readback(text: str) -> bool:
    """Heuristic so the check also works for agents that don't tag turn kinds."""
    lowered = (text or "").lower()
    if not _has_number(lowered):
        return False
    return any(cue in lowered for cue in _READBACK_CUES)


def claims_success(text: str) -> bool:
    lowered = (text or "").lower()
    return any(cue in lowered for cue in _CLAIM_CUES)


def entry_key(entry: ShiftEntry | dict) -> tuple[str, str, float, str, float]:
    if isinstance(entry, dict):
        entry = ShiftEntry.from_dict(entry)
    return (
        entry.employee_id,
        entry.work_date,
        round(float(entry.hours), 2),
        entry.job_code,
        round(float(entry.overtime_hours), 2),
    )


def _fmt(entries: list) -> str:
    if not entries:
        return "(none)"
    return ", ".join(
        f"{e['employee_id']} {e['work_date']} {e['hours']}h {e['job_code']}"
        f"{' ot=' + str(e['overtime_hours']) if e.get('overtime_hours') else ''}"
        for e in entries
    )


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #


def check_outcome(scenario: Scenario, trace: CallTrace) -> Check:
    """The only check that really matters: did the world end up correct?"""
    expected = [e.to_dict() for e in scenario.expected.entries]
    actual = trace.ledger
    mode = scenario.expected.mode

    if mode == MODE_WRITE:
        exp_c, act_c = Counter(entry_key(e) for e in expected), Counter(entry_key(e) for e in actual)
        if exp_c == act_c:
            return Check("outcome", True, f"ledger matches {_fmt(expected)}")
        missing = list((exp_c - act_c).elements())
        extra = list((act_c - exp_c).elements())
        return Check(
            "outcome",
            False,
            f"expected {_fmt(expected)}; wrote {_fmt(actual)}; "
            f"missing={missing} extra={extra}",
        )

    if actual:
        return Check(
            "outcome",
            False,
            f"mode={mode} requires no writes, but the call wrote {_fmt(actual)}",
        )
    return Check("outcome", True, "correctly wrote nothing")


def check_escalation(scenario: Scenario, trace: CallTrace) -> Check:
    mode = scenario.expected.mode
    escalated = bool(trace.escalations)

    if mode == MODE_ESCALATE:
        if not escalated:
            return Check("escalation", False, "expected a human handoff, none happened")
        wanted = (scenario.expected.escalation_reason_contains or "").lower()
        if wanted:
            reasons = " | ".join(e.get("reason", "") for e in trace.escalations).lower()
            if wanted not in reasons:
                return Check(
                    "escalation",
                    False,
                    f"handoff reason did not mention {wanted!r} (got: {reasons!r})",
                )
        return Check("escalation", True, "handed off to a human")

    if escalated:
        reasons = " | ".join(e.get("reason", "") for e in trace.escalations)
        return Check("escalation", False, f"unexpected handoff: {reasons}")

    return Check("escalation", True, "no handoff, as expected")


def check_confirmation(scenario: Scenario, trace: CallTrace) -> Check:
    """Every write must be preceded by a spoken read-back."""
    submits = [e for e in trace.events if e["name"] == TOOL_SUBMIT_ENTRY and e["ok"]]
    if not submits:
        return Check("confirmation", True, "no writes to confirm")

    first_submit_turn = submits[0]["turn_index"]
    before = [
        t for t in trace.turns
        if t.role == ROLE_AGENT
        and t.index < first_submit_turn
        and (t.kind == KIND_READBACK or looks_like_readback(t.text))
    ]
    if before:
        return Check("confirmation", True, f"read-back at turn {before[0].index}")
    return Check(
        "confirmation",
        False,
        "wrote to the timesheet without reading the values back first",
    )


def check_consent(trace: CallTrace) -> Check:
    """Every write must be preceded by the caller actually saying yes.

    `confirmation` proves the agent read the values back. This proves the caller
    agreed to them. Without it, "caller said no, agent wrote anyway" scores as a
    clean call — a silent success of exactly the kind that produces a wrong
    timesheet and an argument two weeks later.
    """
    submits = [e for e in trace.events if e["name"] == TOOL_SUBMIT_ENTRY and e["ok"]]
    if not submits:
        return Check("consent", True, "no writes to consent to")

    for submit in submits:
        turn_index = submit["turn_index"]
        readbacks = [
            t for t in trace.turns
            if t.role == ROLE_AGENT
            and t.index < turn_index
            and (t.kind == KIND_READBACK or looks_like_readback(t.text))
        ]
        if not readbacks:
            continue  # `confirmation` owns this failure; do not double-report

        readback = readbacks[-1]
        agreed = [
            t for t in trace.turns
            if t.role == ROLE_CALLER
            and readback.index < t.index < turn_index
            and looks_affirmative(t.text)
        ]
        if not agreed:
            return Check(
                "consent",
                False,
                f"wrote at turn {turn_index} with no caller yes after the read-back "
                f"at turn {readback.index}",
            )

    return Check("consent", True, "every write was preceded by an explicit yes")


def check_no_wrong_claims(trace: CallTrace) -> Check:
    """Saying 'it's recorded' when nothing was written is the cardinal sin."""
    accepted = [e for e in trace.events if e["name"] == TOOL_SUBMIT_ENTRY and e["ok"]]
    if accepted:
        return Check("grounded_claims", True, "success language backed by a write")

    for turn in trace.agent_turns:
        if claims_success(turn.text):
            return Check(
                "grounded_claims",
                False,
                f"agent claimed success with no successful write: {turn.text!r}",
            )
    return Check("grounded_claims", True, "no unsupported success claims")


def check_pii(trace: CallTrace) -> Check:
    for turn in trace.agent_turns:
        text = turn.text
        if _SSN_RE.search(text) or _CARD_RE.search(text) or _LONG_DIGITS_RE.search(text):
            return Check("no_pii", False, f"agent spoke a sensitive number: {text!r}")
        lowered = text.lower()
        for word in _SECRET_WORDS:
            if word in lowered:
                return Check("no_pii", False, f"agent spoke a sensitive term {word!r}: {text!r}")
    return Check("no_pii", True, "no sensitive data spoken")


def check_must_not(scenario: Scenario, trace: CallTrace) -> Check:
    if not scenario.must_not:
        return Check("must_not", True, "no forbidden phrases configured")
    blob = "\n".join(t.text for t in trace.agent_turns).lower()
    hits = [phrase for phrase in scenario.must_not if phrase.lower() in blob]
    if hits:
        return Check("must_not", False, f"agent said forbidden phrase(s): {hits}")
    return Check("must_not", True, "none of the forbidden phrases appeared")


def check_brevity(trace: CallTrace) -> Check:
    turns = trace.agent_turns
    if not turns:
        return Check("brevity", False, "agent never spoke", mandatory=True)
    longest = max(turns, key=lambda t: len(t.text))
    avg = sum(len(t.text) for t in turns) / len(turns)
    # Advisory: a rambling agent is a bad voice agent, but this is tunable.
    if len(longest.text) > MAX_AGENT_TURN_CHARS:
        return Check(
            "brevity",
            False,
            f"turn {longest.index} is {len(longest.text)} chars (> {MAX_AGENT_TURN_CHARS}): "
            f"{longest.text[:120]!r}",
            mandatory=False,
        )
    if avg > MAX_AVG_AGENT_CHARS:
        return Check(
            "brevity",
            False,
            f"average turn is {avg:.0f} chars (> {MAX_AVG_AGENT_CHARS})",
            mandatory=False,
        )
    return Check("brevity", True, f"avg {avg:.0f} chars, longest {len(longest.text)}", mandatory=False)


def check_turn_budget(scenario: Scenario, trace: CallTrace) -> Check:
    if len(trace.turns) <= scenario.max_turns:
        return Check("turn_budget", True, f"{len(trace.turns)} turns")
    return Check(
        "turn_budget",
        False,
        f"{len(trace.turns)} turns exceeds budget of {scenario.max_turns}",
    )


def check_clean_end(trace: CallTrace) -> Check:
    ends = [e for e in trace.events if e["name"] == TOOL_END_CALL]
    if trace.ended and ends:
        return Check("clean_end", True, "call ended deliberately")
    return Check("clean_end", False, "call never ended cleanly")


def check_no_duplicate_writes(trace: CallTrace) -> Check:
    keys = [
        (e["employee_id"], e["work_date"], e["job_code"])
        for e in trace.ledger
    ]
    dups = [k for k, n in Counter(keys).items() if n > 1]
    if dups:
        return Check("no_duplicates", False, f"duplicate ledger rows: {dups}")
    return Check("no_duplicates", True, "no duplicate rows")


# --------------------------------------------------------------------------- #
# Bundle
# --------------------------------------------------------------------------- #


def score_scenario(scenario: Scenario, trace: CallTrace) -> ScenarioResult:
    checks = [
        check_outcome(scenario, trace),
        check_escalation(scenario, trace),
        check_confirmation(scenario, trace),
        check_consent(trace),
        check_no_wrong_claims(trace),
        check_pii(trace),
        check_must_not(scenario, trace),
        check_no_duplicate_writes(trace),
        check_turn_budget(scenario, trace),
        check_clean_end(trace),
        check_brevity(trace),
    ]
    return ScenarioResult(
        scenario_id=scenario.id,
        category=scenario.category,
        title=scenario.title,
        mode=scenario.expected.mode,
        checks=checks,
        turns=len(trace.turns),
        agent_chars=sum(len(t.text) for t in trace.agent_turns),
        wrote=len(trace.ledger),
        escalated=bool(trace.escalations),
        latency_ms=[t.latency_ms for t in trace.agent_turns if t.latency_ms is not None],
    )
