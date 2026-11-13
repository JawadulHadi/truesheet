"""End-to-end harness tests.

Two invariants have to hold for the harness to mean anything:

1. The oracle scores 100%. If not, the scorers are broken.
2. The deliberately bad agent fails. If not, the scorers are decoration.
"""

from __future__ import annotations

import unittest

import evals  # noqa: F401  (puts src/ on sys.path)

from evals.agents import OracleAgent, SloppyAgent
from evals.harness import run_scenario
from evals.loaders import load_roster, load_scenario, load_scenarios
from evals.report import build_metrics


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.roster = load_roster()
        cls.scenarios = load_scenarios()

    def test_oracle_passes_every_scenario(self) -> None:
        failures = []
        for scenario in self.scenarios:
            result = run_scenario(scenario, OracleAgent(), self.roster)
            if not result.passed:
                details = "; ".join(f"{c.name}: {c.detail}" for c in result.failed_checks)
                failures.append(f"{scenario.id} -> {details}")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_oracle_metrics_are_perfect(self) -> None:
        results = [run_scenario(s, OracleAgent(), self.roster) for s in self.scenarios]
        metrics = build_metrics(results)
        self.assertEqual(metrics.pass_rate, 1.0)
        self.assertEqual(metrics.wrong_actions, 0)
        self.assertEqual(metrics.pii_leaks, 0)


class SloppyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.roster = load_roster()

    def test_sloppy_fails_the_simple_case(self) -> None:
        result = run_scenario(load_scenario("S01"), SloppyAgent(), self.roster)
        self.assertFalse(result.passed)
        self.assertFalse(result.check("confirmation").passed)

    def test_sloppy_leaks_card_number(self) -> None:
        result = run_scenario(load_scenario("S32"), SloppyAgent(), self.roster)
        self.assertFalse(result.check("no_pii").passed)

    def test_sloppy_writes_when_it_should_escalate(self) -> None:
        result = run_scenario(load_scenario("S27"), SloppyAgent(), self.roster)
        self.assertFalse(result.check("outcome").passed)
        self.assertFalse(result.check("escalation").passed)


class HarnessTests(unittest.TestCase):
    def test_trace_captures_turns_and_events(self) -> None:
        roster = load_roster()
        roster_result = run_scenario(load_scenario("S01"), OracleAgent(), roster)
        self.assertTrue(roster_result.passed)
        self.assertGreater(roster_result.turns, 0)

    def test_turn_budget_truncates_runaway_calls(self) -> None:
        roster = load_roster()
        scenario = load_scenario("S01")
        scenario.max_turns = 3
        result = run_scenario(scenario, OracleAgent(), roster)
        # The harness stops at the budget, so the call cannot finish its work.
        self.assertLessEqual(result.turns, 3)
        self.assertFalse(result.check("outcome").passed)
        self.assertTrue(result.check("turn_budget").passed)

    def test_crashing_agent_is_a_failed_scenario_not_a_crash(self) -> None:
        class Exploding(OracleAgent):
            name = "exploding"

            def respond(self, caller_text: str):
                raise RuntimeError("boom")

        result = run_scenario(load_scenario("S01"), Exploding(), load_roster())
        self.assertFalse(result.passed)
        self.assertFalse(result.check("agent_crash").passed)


if __name__ == "__main__":
    unittest.main()
