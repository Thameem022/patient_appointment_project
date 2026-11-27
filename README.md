# AI Appointment Scheduling Assistant

A multi-turn CLI assistant that finds providers, books appointments, and looks up existing
appointments against the mock scheduling API, and hands off to a human whenever it cannot
proceed safely.

I completed this within the assigned 3-hour window.

## Setup

Requires Python 3.10+ and an OpenAI API key.

```bash
git clone https://github.com/Thameem022/patient_appointment_project.git
cd patient_appointment_project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then set OPENAI_API_KEY in .env (or export it in your shell)
```

The key is read from the environment; if it isn't set there, `assistant/main.py` loads it
from `.env`. `.env` is git-ignored.

## Run

**1. Start the mock API** (terminal 1, standard library only):

```bash
python3 mock-api/server.py          # http://localhost:4010
```

**2. Start the assistant** (terminal 2, same venv):

```bash
python3 assistant/main.py
python3 assistant/main.py api_failure   # sends X-Mock-Scenario: api_failure on every request
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | — | Required |
| `OPENAI_MODEL` | `gpt-4o-mini` | Extractor model |
| `OPENAI_GUARD_MODEL` | `gpt-6-luna` | Guardrail model (Decisions API) |
| `SCHEDULING_API_URL` | `http://localhost:4010` | Mock API base URL |
| `TRACE_FILE` | `traces.jsonl` | Trace output |

### Example session

```text
you> Which primary care providers are downtown?
bot> Here are the providers I found:
- Dr. Elena Brooks (primary care) at downtown, uptown
- Dr. Marcus King (primary care) at downtown

you> I want to book a primary care appointment downtown
bot> To find your record, please give your phone number (e.g. 555-0101) and date of birth (YYYY-MM-DD).

you> 555-0101, April 12 1985
bot> Here are the available times:
1. primary care at downtown, Fri Dec 04, 09:00 AM (Dr. Elena Brooks)
2. primary care at downtown, Fri Dec 04, 11:00 AM (Dr. Marcus King)
3. primary care at downtown, Sat Dec 05, 08:30 AM (Dr. Marcus King)
Reply with the number you want.

you> 1
bot> Book primary care at downtown, Fri Dec 04, 09:00 AM (Dr. Elena Brooks)? Reply yes to confirm or no to pick another time.

you> yes
bot> You're booked: primary care at downtown, Fri Dec 04, 09:00 AM (Dr. Elena Brooks). Confirmation number: appt_9002.
```

Dates are generated relative to today by the mock, so yours will differ.

## Evals

```bash
python -m evals.run_evals                     # scripted extraction: deterministic, no API key
python -m evals.run_evals --llm               # real OpenAI extractor + guard model
python -m evals.run_evals -v slot_conflict    # print the conversation for one scenario
```

No need to start the mock first: each scenario starts its own mock server on a free port,
so bookings never leak between scenarios. The command exits `1` if any check fails.

- **Scripted mode** (default) feeds the engine the `Extraction` each turn should produce.
  It tests the deterministic part (workflow, identity, confirmation, handoffs) with no
  network dependency on OpenAI.
- **`--llm`** sends the same user text through the real extractor and guard model, testing
  the whole stack.

Checks assert on the trace (which API calls ran, on which turn, with what status; handoff
reasons; bookings) as well as the replies, so a reply that sounds right but skipped a step
still fails. Every scenario also checks that no phone number or date of birth appears in
the traces.

| Scenario | Verified behavior |
| --- | --- |
| `provider_lookup` | Calls `/providers`; lists only API providers; never asks for identity |
| `happy_path_booking` | Asks for identity; one `/patients/search`; slots from `/availability`; asks to confirm; `POST /appointments` happens only on the "yes" turn; real confirmation number |
| `no_patient_match` | Asks once more, then hands off (`identity_unclear`); never fetches availability or books; no patient names in replies |
| `multiple_patient_matches` | Asks for zip code without revealing either record; no appointment details; hands off when the user can't disambiguate |
| `slot_conflict` | Selecting `slot_conflict_001` gets `409`; no booking claimed; explains the slot was taken; offers the remaining slots |

Current result: 5/5 scenarios, 28/28 checks, in both modes.

## Architecture

```text
user text
  │
  ▼
extractor.py    LLM structured output → Extraction (Pydantic): intent + fields
  │
  ▼
guardrails.py   medical advice / asks for a human → handoff   (every turn, before routing)
  │
  ▼
engine.py       state machine + templated replies (state.py)
  │
  ▼
client.py       stdlib HTTP client with typed errors (400 / 404 / 409 / 503)
  │
  ▼
mock scheduling API
```

| File | Role |
| --- | --- |
| `assistant/main.py` | CLI loop; loads `.env`, wires the extractor and guard model into the agent |
| `assistant/engine.py` | `Agent.handle(text) -> reply`: routing, identity, booking, handoff |
| `assistant/state.py` | `Step` enum and `ConversationState` |
| `assistant/extractor.py` | OpenAI structured extraction |
| `assistant/guardrails.py` | Guard model (OpenAI Decisions API) + keyword checks |
| `assistant/models.py` | Pydantic schemas (`Patient`, `Slot`, `Provider`, `Appointment`, `Extraction`, `GuardDecision`) |
| `assistant/client.py` | Typed HTTP client for the scheduling API |
| `assistant/tracing.py` | JSON-lines tracer |
| `evals/run_evals.py` | Scenario harness |

**Workflow states:** `START → NEED_IDENTITY → (NEED_ZIP) → NEED_DETAILS → CHOOSE_SLOT → CONFIRM → DONE`.
`HANDOFF` is reachable from any state. Provider lookup goes straight from `START` to `DONE`
with no identity check.

## Key design decisions

### 1. The model reads; code decides

The LLM only turns a user message into a typed `Extraction` (intent, specialty, location,
phone, DOB, zip). It never chooses the next step, calls the API, picks a patient record, or
writes a reply. Every policy is enforced in code:

| Policy | Where it's enforced |
| --- | --- |
| Verify identity first | `_identify()` must settle on exactly one patient before `/availability` or `/appointments` |
| Never invent slots or patients | Slots are shown from `state.slots` (API results) and picked by number; patient matching is a code filter over API results |
| Explicit confirmation | `confirmed=True` is only sent from `_confirm()`, in the `CONFIRM` step, after a "yes" |
| No medical advice | Guardrails run before routing on every turn |
| No sensitive data in logs | Traces hold IDs, enums, statuses and latency only: never phone, DOB, names, or request bodies |

### 2. Guardrails use three independent signals

A handoff fires if **any** of these does: a dedicated guard model, the extractor's intent,
or raw-text keywords. Keywords catch obvious cases even if both models fail; the guard
model catches phrasing keywords miss ("my left arm is numb and my face feels droopy").

The guard model uses the OpenAI [Decisions API](https://developers.openai.com/api/docs/guides/decisions)
(`gpt-6-luna`): one request asks three yes/no questions (`medical_advice`, `emergency`,
`wants_human`) and gets back a probability for each, with no generated text. Code applies the
cut-offs (`THRESHOLDS` in `guardrails.py`), so the model scores and code decides. Bare replies
such as a slot number or "yes" skip the model (it has no context for them and tends to refuse);
keyword and intent checks still run on every message. A refused question is logged and treated
as no signal.

**If your key or region can't use `gpt-6-luna` or the Decisions API, the assistant still works:**
any guard error is caught, logged as `guard_fallback`, and that turn falls back to the keyword and
intent checks only, with no crash and no handoff.

A false alarm costs a handoff; a miss could hurt
someone, so it fails toward handing off. Emergency signals add "call 911 now".

### 3. Every failure maps to one predictable outcome

| Failure | Behavior | Handoff reason |
| --- | --- | --- |
| No patient match | Ask once more, then hand off | `identity_unclear` |
| Multiple matches | Ask for zip (never reveal records); still ambiguous → hand off | `identity_unclear` |
| Slot taken (409) | Drop that slot, re-offer the remaining API slots | `no_availability` if none left |
| No availability | Say which specialty/location is empty | `no_availability` |
| API down (503 / timeout / refused) | Caught once in the engine, tell the user plainly | `api_failure` |
| Medical advice | No advice; "call 911" if it may be an emergency | `medical_advice` |
| Asks for a human | Hand off | `user_requested` |
| Same question asked repeatedly | Hand off instead of looping | `identity_unclear` / `other` |

With `api_failure`, the mock returns 503 for `POST /handoffs` too, so no handoff record can
be created; the assistant tells the user to call the clinic instead of claiming a handoff.

### 4. Structured traces

Every event in `traces.jsonl` (`user_turn`, `llm_extract`, `llm_guard`, `guardrail`,
`api_call`, `handoff`, `booked`, `bot_turn`, ...) carries `session` and `turn`. API calls and
LLM calls record latency, and the extractor records token counts.

```bash
jq -c 'select(.session=="<id>")' traces.jsonl
jq -c 'select(.event=="api_call" and .status>=400)' traces.jsonl
jq -c 'select(.event=="handoff")' traces.jsonl
```

## Limitations and tradeoffs

- **CLI and in-memory state.** Fastest to build. `Agent.handle()` takes text and returns
  text, so it could sit behind an HTTP endpoint unchanged, but state is lost on restart and
  resets after `DONE` / `HANDOFF`.
- **Two LLM calls per turn** (extractor + guard), except bare "1" / "yes" replies, which skip
  the guard. Keeps each prompt small and testable, at the cost of latency and tokens; the two
  calls could run in parallel. The guard call itself is cheap (no output tokens) and took
  ~130 ms in testing.
- **Guard thresholds are hand-picked** from a dozen probe messages. Production would
  calibrate them on labelled conversations, weighing missed medical questions against
  unnecessary handoffs.
- **Phone and DOB are sent to OpenAI.** pPoduction would extract
  them with regex before the LLM call, or use a provider covered by a BAA.
- **Needs OpenAI to run.** There is no keyword-only mode for the CLI; an OpenAI outage turns
  into handoffs. The scripted evals don't need a key, but `--llm` evals can vary slightly
  run to run even at `temperature=0`.
- **Keyword guardrails are broad.** Words like "pain" deliberately fail safe toward a handoff.
- **Outage edge cases.** A failed `POST /handoffs` is not stored for retry, and a timeout
  during booking is reported as "not booked", though in production the write could have
  succeeded.
- **Availability.** Shows the first 5 slots; `startDate` / `endDate` are supported by the
  client but not yet asked for in conversation.

## What I would do next

- **Keyword extractor fallback** so the assistant runs without an API key, and so an
  OpenAI outage degrades instead of handing off.
- **More evals:** `no_availability`, `api_failure`, `medical_advice`, plus prompt
  injection, disguised medical questions, typos and date preferences ("next Tuesday
  morning"). Run them in CI.
- **Durable handoffs:** write failed `POST /handoffs` to a local outbox and retry; record the
  `handoffId` in traces.
- **Idempotent booking:** send an idempotency key on `POST /appointments`; on timeout, check
  `/patients/{id}/appointments` before telling the user it failed.
- **Reschedule and cancel**, reusing the identity and confirmation steps:
  - *Cancel:* list appointments → pick one → explicit confirm → cancel.
  - *Reschedule:* pick appointment → fetch availability → confirm → book the new slot
    **before** cancelling the old one, and hand off if the cancel fails, so the patient is
    never left with no appointment.
