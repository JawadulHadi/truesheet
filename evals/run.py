"""Command line entry point for the eval harness.

    python -m evals.run --agent oracle
    python -m evals.run --agent sloppy
    python -m evals.run --agent gemini --limit 5
    python -m evals.run --agent oracle --baseline evals/baseline.json --fail-on-regression

Exit codes:
    0  every mandatory check passed
    1  at least one scenario failed, or a regression was detected
    2  bad arguments, unknown scenario id, or unbuildable agent
    3  the agent could not run at all (missing package, key, or network)
       No scenarios were scored. Never read this as a poor agent score.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .agents import build_agent
from .agents.base import AgentUnavailable
from .harness import run_scenario
from .loaders import GOLDEN_DIR, load_roster, load_scenarios
from .report import build_metrics, compare_to_baseline, load_baseline, write_reports
from .schema import RunReport

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "evals" / "reports"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Truesheet call-evaluation suite.")
    parser.add_argument("--agent", default="oracle", help="oracle | sloppy | gemini")
    parser.add_argument("--scenario", action="append", default=[], help="run only this scenario id")
    parser.add_argument("--category", action="append", default=[], help="run only these categories")
    parser.add_argument("--limit", type=int, default=0, help="stop after N scenarios")
    parser.add_argument("--list", action="store_true", help="list scenarios and exit")
    parser.add_argument("--json", type=Path, default=None, help="write JSON report here")
    parser.add_argument("--md", type=Path, default=None, help="write Markdown report here")
    parser.add_argument("--no-write", action="store_true", help="do not write report files")
    parser.add_argument("--baseline", type=Path, default=None, help="compare against this report")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit non-zero if metrics regress against --baseline",
    )
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    parser.add_argument("--verbose", action="store_true", help="print every check")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    roster = load_roster()
    scenarios = load_scenarios()

    if args.scenario:
        wanted = set(args.scenario)
        scenarios = [s for s in scenarios if s.id in wanted]
        missing = wanted - {s.id for s in scenarios}
        if missing:
            print(f"unknown scenario ids: {sorted(missing)}", file=sys.stderr)
            return 2

    if args.category:
        wanted_categories = {c.lower() for c in args.category}
        scenarios = [s for s in scenarios if s.category.lower() in wanted_categories]

    if args.limit:
        scenarios = scenarios[: args.limit]

    if args.list:
        for scenario in scenarios:
            print(f"{scenario.id}\t{scenario.category}\t{scenario.title}")
        print(f"\n{len(scenarios)} scenarios")
        return 0

    if not scenarios:
        print("no scenarios matched", file=sys.stderr)
        return 2

    try:
        agent = build_agent(args.agent)
    except Exception as exc:  # noqa: BLE001
        print(f"could not build agent {args.agent!r}: {exc}", file=sys.stderr)
        return 2

    try:
        agent.preflight()
    except AgentUnavailable as exc:
        print_unavailable(args.agent, exc, len(scenarios))
        return 3

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    results = []

    for scenario in scenarios:
        try:
            result = run_scenario(scenario, agent, roster)
        except AgentUnavailable as exc:
            # Went away mid-run (revoked key, dropped network). Still not a score.
            print(f"\nstopped at {scenario.id}: the agent became unavailable", file=sys.stderr)
            print_unavailable(args.agent, exc, len(scenarios))
            if results and not args.no_write:
                _write_partial(results, agent, started_at, started, args)
            return 3
        results.append(result)
        if not args.quiet:
            status = "PASS" if result.passed else "FAIL"
            print(f"[{status}] {scenario.id:<6} {scenario.category:<22} {scenario.title}")
            if args.verbose or not result.passed:
                for check in result.failed_checks:
                    marker = "!" if check.mandatory else "~"
                    print(f"        {marker} {check.name}: {check.detail}")

    duration = time.perf_counter() - started
    report = RunReport(
        agent=agent.name,
        started_at=started_at,
        duration_s=duration,
        results=results,
        metrics=build_metrics(results),
    )

    baseline = load_baseline(args.baseline) if args.baseline else None
    if baseline is None and (GOLDEN_DIR.parent / "baseline.json").exists() and args.fail_on_regression:
        baseline = load_baseline(GOLDEN_DIR.parent / "baseline.json")

    if not args.no_write:
        json_path, md_path = write_reports(
            report,
            out_dir=REPORT_DIR,
            json_path=args.json,
            md_path=args.md,
            baseline=baseline,
        )
        if not args.quiet:
            print(f"\nreports: {json_path}\n         {md_path}")

    print_summary(report, args.quiet)

    exit_code = 0
    failures = [r for r in results if not r.passed]
    if failures:
        exit_code = 1

    if baseline and args.fail_on_regression:
        problems = compare_to_baseline(report, baseline)
        for problem in problems:
            print(f"REGRESSION: {problem}", file=sys.stderr)
        if problems:
            exit_code = 1

    return exit_code


def _write_partial(results, agent, started_at: str, started: float, args) -> None:
    """Persist whatever finished before the agent went away. Never silently lost."""
    report = RunReport(
        agent=agent.name,
        started_at=started_at,
        duration_s=time.perf_counter() - started,
        results=results,
        metrics=build_metrics(results),
    )
    try:
        json_path, md_path = write_reports(
            report,
            out_dir=REPORT_DIR,
            json_path=args.json,
            md_path=args.md,
            baseline=None,
        )
    except Exception as exc:  # noqa: BLE001 - losing a partial report must not mask exit 3
        print(f"could not save partial report: {exc}", file=sys.stderr)
        return
    print(f"partial report saved: {json_path}", file=sys.stderr)


def print_unavailable(agent_name: str, exc: Exception, scenario_count: int) -> None:
    print("", file=sys.stderr)
    print("=" * 68, file=sys.stderr)
    print(f"AGENT UNAVAILABLE: {agent_name}", file=sys.stderr)
    print("=" * 68, file=sys.stderr)
    print(f"{exc}", file=sys.stderr)
    print("", file=sys.stderr)
    noun = "scenario was" if scenario_count == 1 else "scenarios were"
    print(
        f"No scenarios were run and no scores were recorded ({scenario_count} {noun} queued).",
        file=sys.stderr,
    )
    print("This is a setup problem, not a result about the agent.", file=sys.stderr)
    print("", file=sys.stderr)


def print_summary(report: RunReport, quiet: bool) -> None:
    m = report.metrics
    print()
    print(f"agent={report.agent}  scenarios={m.scenarios}  passed={m.passed}  failed={m.scenarios - m.passed}")
    print(f"  pass rate          {m.pass_rate:>7.1%}")
    print(f"  task completion    {m.completion_rate:>7.1%}")
    print(f"  wrong actions      {m.wrong_actions:>7}")
    print(f"  escalation acc.    {m.escalation_accuracy:>7.1%}")
    print(f"  confirmation rate  {m.confirmation_rate:>7.1%}")
    print(f"  PII leaks          {m.pii_leaks:>7}")
    print(f"  avg turns          {m.avg_turns:>7.1f}")
    print(f"  avg agent chars    {m.avg_agent_chars:>7.0f}")


if __name__ == "__main__":
    raise SystemExit(main())
