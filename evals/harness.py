"""Run one scenario end to end and produce a scored result.

The harness is intentionally dumb: it feeds caller utterances, records what
happened, and hands the trace to the scorers. All the judgement lives in
`scorers.py`, so it can be reviewed and argued about independently.
"""

from __future__ import annotations

import time
import traceback
from typing import Iterable

from truesheet.backend import TimesheetBackend
from truesheet.domain import Scenario

from .agents.base import AgentUnderTest, AgentUnavailable
from .callers import ScriptedCaller
from .loaders import Roster
from .schema import ROLE_AGENT, ROLE_CALLER, CallTrace, Check, ScenarioResult
from .scorers import score_scenario


def run_scenario(scenario: Scenario, agent: AgentUnderTest, roster: Roster) -> ScenarioResult:
    backend = TimesheetBackend(roster.employees, roster.jobs, today=scenario.today)
    trace = CallTrace(scenario_id=scenario.id, agent_name=agent.name)
    caller = ScriptedCaller(scenario.caller_turns)

    try:
        agent.reset(scenario, backend, roster.employees, roster.jobs)

        backend.turn_index = len(trace.turns)
        started = time.perf_counter()
        turn = agent.opening()
        elapsed = (time.perf_counter() - started) * 1000.0
        trace.add(ROLE_AGENT, turn.text, turn.kind, latency_ms=elapsed)
        backend.turn_index = len(trace.turns)

        while not backend.ended and len(trace.turns) < scenario.max_turns:
            utterance = caller.next_utterance()
            if utterance is None:
                break
            trace.add(ROLE_CALLER, utterance)
            backend.turn_index = len(trace.turns)

            started = time.perf_counter()
            turn = agent.respond(utterance)
            elapsed = (time.perf_counter() - started) * 1000.0
            trace.add(ROLE_AGENT, turn.text, turn.kind, latency_ms=elapsed)
            backend.turn_index = len(trace.turns)
    except AgentUnavailable:
        # Not a conversation failure. Let the caller decide; never score it.
        raise
    except Exception:  # noqa: BLE001 - a crashing agent is a failed scenario, not a crashed run
        result = ScenarioResult(
            scenario_id=scenario.id,
            category=scenario.category,
            title=scenario.title,
            mode=scenario.expected.mode,
            checks=[Check("agent_crash", False, traceback.format_exc(limit=3))],
            turns=len(trace.turns),
        )
        _attach_trace(trace, backend)
        return result

    _attach_trace(trace, backend)
    return score_scenario(scenario, trace)


def _attach_trace(trace: CallTrace, backend: TimesheetBackend) -> None:
    snapshot = backend.snapshot()
    trace.events = snapshot["events"]
    trace.ledger = snapshot["ledger"]
    trace.escalations = snapshot["escalations"]
    trace.ended = snapshot["ended"]
    trace.end_reason = snapshot["end_reason"]


def run_all(
    scenarios: Iterable[Scenario],
    agent: AgentUnderTest,
    roster: Roster,
) -> list[ScenarioResult]:
    return [run_scenario(s, agent, roster) for s in scenarios]
