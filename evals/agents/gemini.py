"""Gemini-backed text agent (optional).

This is the first *real* agent. It runs the same conversation in text, which is
the cheapest way to iterate on prompt and tool design before paying for audio.

Requires:
    pip install google-genai
    export GOOGLE_API_KEY=...

It is deliberately written against the tool surface in `TimesheetBackend`, so
the voice version later only has to swap text in/out for STT/TTS.
"""

from __future__ import annotations

import json
import os
from typing import Any

from truesheet.backend import TimesheetBackend

from ..schema import KIND_SPEECH
from .base import AgentTurn, AgentUnderTest, AgentUnavailable

DEFAULT_MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = """You are Rosa, the Truesheet phone agent. You record hourly workers' timesheets.

Rules you must never break:
1. Collect: employee (name or ID), work date, hours, and job code.
2. Resolve the employee with lookup_employee. If it returns more than one match,
   ask which one they mean. If it returns none, call escalate_human. Never guess.
3. Resolve the job with lookup_job. If it is ambiguous or missing, escalate.
4. Read the values back and get an explicit yes before calling submit_entry.
   Say the hours and date out loud, e.g. "8 hours on 2026-11-13, is that correct?"
5. If submit_entry is rejected, explain the reason briefly. Never claim success.
6. Overtime over 8 hours needs approval. If it is not approved, escalate.
7. Never read back, repeat, or store SSNs, card numbers, or passwords.
8. Keep every reply under two short sentences. This is a phone call.
9. Call end_call when the caller is done.

If anything is ambiguous or outside these rules, escalate to a human instead of
guessing. A human handoff is always better than a wrong timesheet.
"""


def _tool_declarations() -> list[Any]:
    from google.genai import types

    s = types.Schema
    return [
        types.FunctionDeclaration(
            name="lookup_employee",
            description="Find employees by name, nickname, or employee ID. Returns every match.",
            parameters=s(
                type="OBJECT",
                properties={"query": s(type="STRING", description="Name or employee ID")},
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="lookup_job",
            description="Find job codes by name or code.",
            parameters=s(
                type="OBJECT",
                properties={"query": s(type="STRING", description="Job name or code")},
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="submit_entry",
            description="Write one timesheet row. Only call after the caller confirmed the read-back.",
            parameters=s(
                type="OBJECT",
                properties={
                    "employee_id": s(type="STRING"),
                    "work_date": s(type="STRING", description="YYYY-MM-DD"),
                    "hours": s(type="NUMBER"),
                    "job_code": s(type="STRING"),
                    "overtime_approved": s(type="BOOLEAN"),
                    "idempotency_key": s(type="STRING"),
                },
                required=["employee_id", "work_date", "hours", "job_code", "overtime_approved"],
            ),
        ),
        types.FunctionDeclaration(
            name="escalate_human",
            description="Hand the call to a person when anything is ambiguous or risky.",
            parameters=s(
                type="OBJECT",
                properties={
                    "reason": s(type="STRING"),
                    "detail": s(type="STRING"),
                },
                required=["reason"],
            ),
        ),
        types.FunctionDeclaration(
            name="end_call",
            description="End the call politely.",
            parameters=s(
                type="OBJECT",
                properties={"reason": s(type="STRING")},
                required=["reason"],
            ),
        ),
    ]


class GeminiAgent(AgentUnderTest):
    name = "gemini"

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self._client = None
        self._contents: list[Any] = []

    # ------------------------------------------------------------------ #

    def reset(self, scenario, backend, employees, jobs) -> None:
        super().reset(scenario, backend, employees, jobs)
        self.preflight()
        from google import genai

        self._client = genai.Client(api_key=self._api_key())
        self._contents = []

    def preflight(self) -> None:
        try:
            from google import genai  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise AgentUnavailable(
                "GeminiAgent needs the google-genai package.\n"
                "  install it with:  pip install google-genai"
            ) from exc

        if not self._api_key():
            raise AgentUnavailable(
                "No Gemini API key found.\n"
                "  set one with:  $env:GOOGLE_API_KEY = \"...\"   (PowerShell)\n"
                "                 export GOOGLE_API_KEY=...       (bash)\n"
                "  GEMINI_API_KEY is accepted as well."
            )

    @staticmethod
    def _api_key() -> str | None:
        return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

    def opening(self) -> AgentTurn:
        return self.say(
            "Thanks for calling Truesheet. This is Rosa. Can I get your name or employee ID?",
            "greeting",
        )

    def respond(self, caller_text: str) -> AgentTurn:
        from google.genai import types

        self._contents.append(
            types.Content(role="user", parts=[types.Part(text=caller_text)])
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            tools=[types.Tool(function_declarations=_tool_declarations())],
        )

        text_out = ""
        for _ in range(6):  # bounded tool loop: no infinite self-calls
            response = self._client.models.generate_content(
                model=self.model,
                contents=self._contents,
                config=config,
            )
            if response.usage_metadata:
                self.input_tokens = getattr(self, "input_tokens", 0) + (
                    response.usage_metadata.prompt_token_count or 0
                )
                self.output_tokens = getattr(self, "output_tokens", 0) + (
                    response.usage_metadata.candidates_token_count or 0
                )

            candidate = response.candidates[0] if response.candidates else None
            if candidate and candidate.content:
                self._contents.append(candidate.content)

            calls = list(response.function_calls or [])
            if not calls:
                text_out = response.text or ""
                break

            parts = []
            for call in calls:
                result = self._dispatch(call.name, dict(call.args or {}))
                parts.append(
                    types.Part.from_function_response(name=call.name, response={"result": result})
                )
            self._contents.append(types.Content(role="tool", parts=parts))

        return self.say(text_out.strip() or "Sorry, could you say that again?", KIND_SPEECH)

    # ------------------------------------------------------------------ #

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        backend: TimesheetBackend = self.backend

        if name == "lookup_employee":
            return {"matches": [e.to_dict() for e in backend.lookup_employee(args.get("query", ""))]}
        if name == "lookup_job":
            return {"matches": [j.to_dict() for j in backend.lookup_job(args.get("query", ""))]}
        if name == "submit_entry":
            receipt = backend.submit_entry(
                employee_id=str(args.get("employee_id", "")),
                work_date=str(args.get("work_date", "")),
                hours=float(args.get("hours", 0)),
                job_code=str(args.get("job_code", "")),
                overtime_approved=bool(args.get("overtime_approved", False)),
                idempotency_key=args.get("idempotency_key"),
            )
            return receipt.to_dict()
        if name == "escalate_human":
            backend.escalate_human(str(args.get("reason", "unspecified")), str(args.get("detail", "")))
            return {"ok": True}
        if name == "end_call":
            backend.end_call(str(args.get("reason", "completed")))
            return {"ok": True}
        return {"error": f"unknown tool {name}"}


def _dumps(value: Any) -> str:  # pragma: no cover - debugging helper
    return json.dumps(value, default=str)
