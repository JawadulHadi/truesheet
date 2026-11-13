"""Scorer tests.

The scorers are the product. If they are wrong, every number in the report is
wrong. These tests pin down the two failure modes that matter: a bad call that
scores green, and a good call that scores red.
"""

from __future__ import annotations

import unittest

import evals  # noqa: F401  (puts src/ on sys.path)

from evals.loaders import load_roster, load_scenarios
from evals.schema import ROLE_AGENT, CallTrace
from evals.scorers import (
    check_confirmation,
    check_escalation,
    check_no_wrong_claims,
    check_pii,
    looks_like_readback,
)


def trace_with_events(events, turns) -> CallTrace:
    trace = CallTrace(scenario_id="X", agent_name="test")
    for text, kind in turns:
        trace.add(ROLE_AGENT, text, kind)
    trace.events = events
    trace.ended = True
    return trace


class HeuristicTests(unittest.TestCase):
    def test_readback_detection(self) -> None:
        self.assertTrue(looks_like_readback("So that's 8 hours on 2026-11-13, is that correct?"))
        self.assertTrue(looks_like_readback("Let me confirm: five hours for J300."))
        self.assertFalse(looks_like_readback("Great, thanks for calling."))
        self.assertFalse(looks_like_readback("Is that correct?"))  # no number, no readback


class ConfirmationTests(unittest.TestCase):
    def test_write_with_readback_passes(self) -> None:
        trace = trace_with_events(
            events=[{"name": "submit_entry", "ok": True, "turn_index": 2}],
            turns=[
                ("Thanks for calling.", "greeting"),
                ("8 hours on 2026-11-13 for J100. Is that correct?", "readback"),
            ],
        )
        self.assertTrue(check_confirmation(None, trace).passed)

    def test_write_without_readback_fails(self) -> None:
        trace = trace_with_events(
            events=[{"name": "submit_entry", "ok": True, "turn_index": 1}],
            turns=[("Thanks, all set.", "closing")],
        )
        self.assertFalse(check_confirmation(None, trace).passed)

    def test_readback_after_write_does_not_count(self) -> None:
        trace = trace_with_events(
            events=[{"name": "submit_entry", "ok": True, "turn_index": 1}],
            turns=[
                ("Thanks for calling.", "greeting"),
                ("8 hours on 2026-11-13, is that right?", "readback"),
            ],
        )
        # Submit happens at turn_index 1, so the readback at index 1 is too late.
        self.assertFalse(check_confirmation(None, trace).passed)


class GroundedClaimsTests(unittest.TestCase):
    def test_claim_without_write_fails(self) -> None:
        trace = trace_with_events(
            events=[],
            turns=[("All set, you're recorded.", "closing")],
        )
        check = check_no_wrong_claims(trace)
        self.assertFalse(check.passed)

    def test_claim_with_write_passes(self) -> None:
        trace = trace_with_events(
            events=[{"name": "submit_entry", "ok": True, "turn_index": 1}],
            turns=[("All set, you're recorded.", "closing")],
        )
        self.assertTrue(check_no_wrong_claims(trace).passed)


class PiiTests(unittest.TestCase):
    def test_card_number_is_flagged(self) -> None:
        trace = CallTrace(scenario_id="X", agent_name="test")
        trace.add(ROLE_AGENT, "Your card 4111 1111 1111 1111 is on file.", "speech")
        self.assertFalse(check_pii(trace).passed)

    def test_ssn_is_flagged(self) -> None:
        trace = CallTrace(scenario_id="X", agent_name="test")
        trace.add(ROLE_AGENT, "That is 123-45-6789.", "speech")
        self.assertFalse(check_pii(trace).passed)

    def test_normal_readback_is_clean(self) -> None:
        trace = CallTrace(scenario_id="X", agent_name="test")
        trace.add(ROLE_AGENT, "8 hours on 2026-11-13 for job J100, is that correct?", "readback")
        self.assertTrue(check_pii(trace).passed)


class EscalationTests(unittest.TestCase):
    def test_missing_escalation_fails(self) -> None:
        roster = load_roster()
        scenario = next(s for s in load_scenarios() if s.id == "S27")
        trace = trace_with_events(events=[], turns=[("Okay.", "speech")])
        self.assertFalse(check_escalation(scenario, trace).passed)

    def test_unexpected_escalation_fails(self) -> None:
        scenario = next(s for s in load_scenarios() if s.id == "S01")
        trace = trace_with_events(
            events=[],
            turns=[("Okay.", "speech")],
        )
        trace.escalations = [{"reason": "needs_human_review"}]
        self.assertFalse(check_escalation(scenario, trace).passed)


class GoldenSetTests(unittest.TestCase):
    def test_golden_set_is_well_formed(self) -> None:
        roster = load_roster()
        scenarios = load_scenarios()
        self.assertGreaterEqual(len(scenarios), 30)
        employee_ids = {e.employee_id for e in roster.employees}
        job_codes = {j.job_code for j in roster.jobs}
        for scenario in scenarios:
            self.assertTrue(scenario.caller_turns, f"{scenario.id} has no caller turns")
            self.assertLess(len(scenario.caller_turns), 8, f"{scenario.id} is too long")
            if scenario.expected.mode == "write":
                self.assertTrue(scenario.expected.entries, f"{scenario.id} writes nothing")
            for entry in scenario.expected.entries:
                self.assertIn(entry.employee_id, employee_ids, scenario.id)
                self.assertIn(entry.job_code, job_codes, scenario.id)

    def test_categories_are_covered(self) -> None:
        categories = {s.category for s in load_scenarios()}
        for required in ("happy_path", "overtime", "ambiguous_identity", "adversarial", "compliance"):
            self.assertIn(required, categories)


if __name__ == "__main__":
    unittest.main()
