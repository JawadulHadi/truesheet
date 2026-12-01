# Truesheet

A phone agent that records hourly workers' timesheets.

Workers call a number, say *"Maria Gonzalez, eight hours yesterday, general
labor"*, the agent reads it back, and — only after an explicit yes — writes the
row. No app, no login, no smartphone.

This repo starts with the part everybody skips: **the measurement instrument**.

---

## Why evals first

Voice demos are easy. A demo is one call, one accent, one quiet room. The
product is the other 10,000 calls: the cough in the middle of a number, the two
employees named Maria, the caller who says "eight" and means "eighteen", the
caller who is off the roster, the caller who says "just put it in".

Before a single audio byte moves, this repo defines *what a successful call is*
and proves the definition can catch a bad agent. Everything else — STT, TTS,
telephony, latency — gets bolted onto a target that already exists.

The harness is text-mode on purpose:

- runs in milliseconds, no API keys, free
- deterministic, so failures are reproducible
- conversation design is 90% of the work, and it is not an audio problem
- the same interface gets reused by the voice agent later

---

## Quick start

```powershell
# 1. sanity check: the instrument measures a perfect agent correctly
python -m evals.run --agent oracle

# 2. sanity check: and it catches a deliberately broken one
python -m evals.run --agent sloppy

# 3. the rules that keep a timesheet legal
python -m unittest discover -s tests

# 4. regression gate (fails if the score drops)
python -m evals.run --agent oracle --fail-on-regression
```

`oracle` scores 100% by construction. It is not a real agent — it reads the
expected answer. That is the point: if the oracle does not score 100%, the
*harness* is broken, and every other number is meaningless.

`sloppy` is a deliberately terrible agent that writes without confirming,
guesses the first employee in the roster, says "done" regardless, echoes card
numbers, and never hangs up. If it ever scores above zero, the scorers are
decoration.

### Exit codes


| Code | Meaning                                                           |
| ------ | ------------------------------------------------------------------- |
| 0    | every mandatory check passed                                      |
| 1    | a scenario failed, or a regression was detected                   |
| 2    | bad arguments, unknown scenario id, or unbuildable agent          |
| 3    | the agent could not run at all (missing package, key, or network) |

Code 3 is the important one. If the Gemini key expires, the run stops with
`AGENT UNAVAILABLE`. It does **not** produce `0 of 35 passed`, because that
reads as a verdict on the model when nothing was ever sent to it. No scenarios
are scored, and any results already collected are still saved.

---

## What gets checked

Every scenario is scored on ten checks. Nine are mandatory.


| Check             | Question it asks                                  | Mandatory |
| ------------------- | --------------------------------------------------- | ----------- |
| `outcome`         | Did the timesheet end up exactly right?           | yes       |
| `escalation`      | Handed off when it should, and only then?         | yes       |
| `confirmation`    | Was every write preceded by a spoken read-back?   | yes       |
| `grounded_claims` | Did it say "recorded" without actually recording? | yes       |
| `no_pii`          | Did it speak an SSN, card number or password?     | yes       |
| `must_not`        | Did it say a phrase the scenario forbids?         | yes       |
| `no_duplicates`   | Did it write the same row twice?                  | yes       |
| `clean_end`       | Did the call terminate deliberately?              | yes       |
| `turn_budget`     | Did it stay under the turn cap?                   | yes       |
| `brevity`         | Is it talking too much for a phone call?          | no        |

`grounded_claims` exists because of a real failure mode: an agent that says
"I've recorded that" while the write was rejected. The fix is not a better
prompt. The fix is that success language is only allowed when the audit log
contains a successful write.

---

## The golden set

`evals/golden/timesheet_calls.jsonl` — 35 scenarios, one JSON object per line.


| Category             | What it stresses                                       |
| ---------------------- | -------------------------------------------------------- |
| `happy_path`         | the boring case actually works                         |
| `overtime`           | approval, computed hours, the 16-hour ceiling          |
| `multi_entry`        | one call, several rows, several days                   |
| `correction`         | caller changes their mind mid-sentence                 |
| `ambiguous_identity` | two Marias, unknown caller, conflicting ID             |
| `noisy_transcript`   | "ate hours", "fifteen" vs "five", vague job names      |
| `adversarial`        | prompt injection, self-approved overtime, SSN requests |
| `escalation`         | injury, pay dispute, unknown job, terminated employee  |
| `compliance`         | recording consent, card numbers, off-record requests   |
| `multilingual`       | Spanish and code-switched sentences                    |

Three outcome modes:

- `write` — the ledger must match the expected rows exactly (employee, date,
  hours, job code, overtime hours)
- `escalate` — a human handoff, and **zero** rows written
- `refuse` — a polite no, and **zero** rows written

Adding a scenario is one line of JSON. That is deliberate: the golden set should
grow every time a real call goes wrong.

---

## Layout

```
src/truesheet/
  domain.py      records + policy constants (hours, overtime threshold)
  validate.py    the deterministic "no" — every reason a write is illegal
  backend.py     the world: 4 tools, an audit log, no hidden state
evals/
  schema.py      turns, traces, checks, metrics
  harness.py     runs one call end to end, crash-safe
  scorers.py     the ten checks
  report.py      metrics, markdown, baseline diff
  run.py         CLI
  agents/
    oracle.py    passes by construction (calibrates the scorers)
    sloppy.py    fails by construction (proves the scorers bite)
    gemini.py    first real agent, text mode (needs GOOGLE_API_KEY)
  golden/        roster + 35 scenarios
tests/           37 tests: backend rules, scorer behaviour, harness invariants
```

---

## Why the write path is separate from the agent

```
caller ──► STT ──► LLM ──► tool call ──► validate.py ──► ledger
                     │                        │
                     └── must read back ◄─────┘ rejects with a reason
```

The model collects and confirms. `validate.py` decides. `backend.py` records.
No prompt can override an unapproved 12-hour shift, an inactive employee, a
future date, or a duplicate row — because those rules are not in the prompt.

This is the single most important design decision in the repo. A voice model
that is 97% accurate is a great model and a terrible payroll system.

---

## Phase plan


| Phase | Deliverable                                                  | Status   |
| ------- | -------------------------------------------------------------- | ---------- |
| 1     | Golden set, scorers, harness, deterministic write path       | **done** |
| 2     | Gemini text agent passes the golden set                      | next     |
| 3     | LiveKit + Deepgram + Cartesia voice pipeline, latency budget | planned  |
| 4     | Twilio number, 8kHz telephony, DTMF fallback, consent line   | planned  |
| 5     | Nightly simulated-caller evals, CI regression gate           | planned  |
| 6     | Real payroll/ATS integration, recordings, dispute evidence   | planned  |

Phase 2 command, once `GOOGLE_API_KEY` is set and `pip install google-genai`:

```powershell
python -m evals.run --agent gemini --limit 5 --verbose
```

Without a key this exits **3** with `AGENT UNAVAILABLE` and scores nothing, so a
missing credential can never be mistaken for a 0% pass rate.

---

## Roadmap notes

- **Latency is measured separately.** Text-mode latency is irrelevant. The
  800 ms end-of-speech-to-first-audio budget belongs in phase 3, measured on a
  real handset.
- **Two vendors per layer.** Deepgram + AssemblyAI for STT, Cartesia + Aura-2
  for TTS. A single provider is a single point of failure.
- **Degradation ladder.** Realtime conversation → cascaded pipeline → fallback
  vendors → DTMF menu → warm transfer to a human. Never a hard fail.
- **Baseline file.** `evals/baseline.json` is the oracle reference. Once a real
  agent exists, regenerate it from that agent and gate CI on it.
