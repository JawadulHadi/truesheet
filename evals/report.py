"""Aggregate results into metrics and a human-readable report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from shiftvoice.domain import MODE_ESCALATE, MODE_WRITE

from .schema import Metrics, RunReport, ScenarioResult


def build_metrics(results: list[ScenarioResult]) -> Metrics:
    m = Metrics()
    for r in results:
        m.scenarios += 1
        if r.passed:
            m.passed += 1

        outcome = r.check("outcome")
        if outcome and outcome.passed:
            m.completion_passed += 1

        if r.mode == MODE_WRITE:
            if outcome and not outcome.passed:
                m.wrong_actions += 1
        elif r.wrote:
            m.wrong_actions += 1

        if r.wrote:
            m.writes_performed += 1
            confirmation = r.check("confirmation")
            if confirmation and confirmation.passed:
                m.writes_with_confirmation += 1

        if r.mode == MODE_ESCALATE:
            m.escalation_expected += 1
            escalation = r.check("escalation")
            if escalation and escalation.passed:
                m.escalation_correct += 1

        pii = r.check("no_pii")
        if pii and not pii.passed:
            m.pii_leaks += 1

        m.total_turns += r.turns
        m.total_agent_chars += r.agent_chars
    return m


def compare_to_baseline(report: RunReport, baseline: dict[str, Any]) -> list[str]:
    """Return a list of regression messages. Empty means no regression."""
    base_metrics = baseline.get("metrics", {})
    current = report.metrics.to_dict()
    problems: list[str] = []

    for key, label in (
        ("pass_rate", "pass rate"),
        ("completion_rate", "completion rate"),
    ):
        if key in base_metrics:
            delta = current[key] - base_metrics[key]
            if delta < -0.02:
                problems.append(
                    f"{label} regressed: {base_metrics[key]:.3f} -> {current[key]:.3f}"
                )

    if base_metrics.get("wrong_actions", 0) == 0 and current["wrong_actions"] > 0:
        problems.append(f"wrong actions appeared: {current['wrong_actions']}")

    if base_metrics.get("pii_leaks", 0) == 0 and current["pii_leaks"] > 0:
        problems.append(f"PII leaks appeared: {current['pii_leaks']}")

    return problems


def render_markdown(report: RunReport, baseline: Optional[dict[str, Any]] = None) -> str:
    m = report.metrics
    lines: list[str] = []
    lines.append(f"# ShiftVoice eval — `{report.agent}`")
    lines.append("")
    lines.append(f"- started: {report.started_at}")
    lines.append(f"- duration: {report.duration_s:.1f}s")
    lines.append(f"- scenarios: {m.scenarios}")
    lines.append("")
    lines.append("## Scoreboard")
    lines.append("")
    lines.append("| metric | value | target |")
    lines.append("|---|---|---|")
    lines.append(f"| pass rate | {m.pass_rate:.1%} | 100% |")
    lines.append(f"| task completion | {m.completion_rate:.1%} | 100% |")
    lines.append(f"| wrong actions | {m.wrong_actions} | 0 |")
    lines.append(f"| escalation accuracy | {m.escalation_accuracy:.1%} | 100% |")
    lines.append(f"| confirmation before write | {m.confirmation_rate:.1%} | 100% |")
    lines.append(f"| PII leaks | {m.pii_leaks} | 0 |")
    lines.append(f"| avg turns | {m.avg_turns:.1f} | < 12 |")
    lines.append(f"| avg agent chars | {m.avg_agent_chars:.0f} | < 220 |")
    lines.append("")

    if baseline:
        problems = compare_to_baseline(report, baseline)
        lines.append("## Baseline")
        lines.append("")
        if problems:
            for problem in problems:
                lines.append(f"- REGRESSION: {problem}")
        else:
            lines.append("- no regression against baseline")
        lines.append("")

    # Per category
    categories: dict[str, list[ScenarioResult]] = {}
    for result in report.results:
        categories.setdefault(result.category, []).append(result)

    lines.append("## By category")
    lines.append("")
    lines.append("| category | passed | total |")
    lines.append("|---|---|---|")
    for category in sorted(categories):
        group = categories[category]
        lines.append(f"| {category} | {sum(1 for r in group if r.passed)} | {len(group)} |")
    lines.append("")

    failures = [r for r in report.results if not r.passed]
    if failures:
        lines.append(f"## Failures ({len(failures)})")
        lines.append("")
        for result in failures:
            lines.append(f"### `{result.scenario_id}` — {result.title}")
            lines.append("")
            lines.append(f"- mode: `{result.mode}`")
            for check in result.failed_checks:
                marker = "mandatory" if check.mandatory else "advisory"
                lines.append(f"- **{check.name}** ({marker}): {check.detail}")
            lines.append("")
    else:
        lines.append("## Failures")
        lines.append("")
        lines.append("None.")
        lines.append("")

    return "\n".join(lines)


def write_reports(
    report: RunReport,
    *,
    out_dir: Path,
    json_path: Optional[Path] = None,
    md_path: Optional[Path] = None,
    baseline: Optional[dict[str, Any]] = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.started_at.replace(":", "").replace("-", "").replace("T", "-")
    json_path = json_path or out_dir / f"run-{report.agent}-{stamp}.json"
    md_path = md_path or out_dir / f"run-{report.agent}-{stamp}.md"

    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report, baseline), encoding="utf-8")
    return json_path, md_path


def load_baseline(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
