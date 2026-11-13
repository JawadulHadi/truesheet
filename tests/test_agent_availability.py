"""An agent that cannot run must never be reported as an agent that scored zero.

The distinction sounds pedantic until the first time a missing API key is
misread as "the model only passed 0 of 35 calls" and someone starts rewriting a
system prompt that was never sent.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import types
import unittest
from unittest import mock

import evals  # noqa: F401  (puts src/ on sys.path)

from evals import run as run_module
from evals.agents.base import AgentUnavailable
from evals.agents.gemini import GeminiAgent
from evals import agents as agent_registry


def fake_google_genai() -> dict[str, types.ModuleType]:
    """Stand-in for an installed google-genai, so we can test the key check."""
    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    genai.Client = object  # only needs to exist for the success path
    google.genai = genai
    return {"google": google, "google.genai": genai}


def without_keys() -> dict[str, object]:
    return {k: v for k, v in os.environ.items() if k not in ("GOOGLE_API_KEY", "GEMINI_API_KEY")}


class PreflightTest(unittest.TestCase):
    def test_missing_package_is_agent_unavailable(self) -> None:
        with mock.patch.dict(sys.modules, {"google": None}):
            with self.assertRaises(AgentUnavailable) as caught:
                GeminiAgent().preflight()
        self.assertIn("pip install google-genai", str(caught.exception))

    def test_missing_key_is_agent_unavailable(self) -> None:
        with mock.patch.dict(sys.modules, fake_google_genai()):
            with mock.patch.dict(os.environ, without_keys(), clear=True):
                with self.assertRaises(AgentUnavailable) as caught:
                    GeminiAgent().preflight()
        message = str(caught.exception)
        self.assertIn("GOOGLE_API_KEY", message)
        self.assertIn("GEMINI_API_KEY", message)

    def test_present_key_passes_preflight(self) -> None:
        with mock.patch.dict(sys.modules, fake_google_genai()):
            with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}, clear=True):
                GeminiAgent().preflight()  # must not raise

    def test_base_agent_preflight_is_a_no_op(self) -> None:
        from evals.agents.oracle import OracleAgent

        OracleAgent().preflight()  # agents with no dependencies always run


class CliExitCodeTest(unittest.TestCase):
    def test_unavailable_agent_exits_three_and_writes_no_report(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules, {"google": None}):
            with contextlib.redirect_stderr(stderr):
                code = run_module.main(["--agent", "gemini", "--limit", "1", "--no-write"])

        self.assertEqual(code, 3)
        output = stderr.getvalue()
        self.assertIn("AGENT UNAVAILABLE", output)
        self.assertIn("No scenarios were run and no scores were recorded", output)
        self.assertNotIn("pass rate", output)

    def test_unavailable_agent_says_one_scenario_was_queued(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules, {"google": None}):
            with contextlib.redirect_stderr(stderr):
                run_module.main(["--agent", "gemini", "--scenario", "S01", "--no-write"])
        self.assertIn("1 scenario was queued", stderr.getvalue())

    def test_oracle_still_exits_zero(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_module.main(["--agent", "oracle", "--no-write", "--quiet"]), 0)


class HarnessNeverScoresUnavailableTest(unittest.TestCase):
    def test_agent_unavailable_propagates_instead_of_scoring_zero(self) -> None:
        from evals.harness import run_scenario
        from evals.loaders import load_roster, load_scenarios

        class DeadAgent(agent_registry.AgentUnderTest):
            name = "dead"

            def reset(self, *args, **kwargs) -> None:
                raise AgentUnavailable("no network")

            def opening(self):  # pragma: no cover - never reached
                raise AssertionError("opening must not be called")

            def respond(self, caller_text):  # pragma: no cover - never reached
                raise AssertionError("respond must not be called")

        scenario = load_scenarios()[0]
        with self.assertRaises(AgentUnavailable):
            run_scenario(scenario, DeadAgent(), load_roster())


if __name__ == "__main__":
    unittest.main()
