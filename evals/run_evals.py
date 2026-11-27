"""Scenario evals from scenarios.yaml, run against a fresh mock API per scenario.

    python -m evals.run_evals          # scripted extraction: deterministic, no API key
    python -m evals.run_evals --llm    # real OpenAI extractor + guard model (needs OPENAI_API_KEY)

Scripted mode feeds the agent the Extraction each turn should produce, so it tests the
deterministic part (workflow, identity checks, confirmation, handoffs) in isolation.
--llm sends the same user text through the real extractor, testing the whole stack.

Checks look at the replies AND the trace (API calls, handoff reason, booking), so a
reply that *sounds* right but skipped confirmation or leaked data still fails.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "assistant"))

from client import SchedulingApiClient  # noqa: E402
from engine import Agent  # noqa: E402
from models import Extraction  # noqa: E402
from tracing import Tracer  # noqa: E402

PATIENTS = json.loads((ROOT / "data" / "patients.json").read_text())
PATIENT_NAMES = {p["lastName"] for p in PATIENTS}
SENSITIVE = {p["phone"] for p in PATIENTS} | {p["dateOfBirth"] for p in PATIENTS}

Say = Union[str, Callable[[str], str]]  # fixed text, or built from the previous reply


# ---- result of one scripted conversation --------------------------------- #
@dataclass
class Run:
    replies: List[str]
    events: List[dict]
    trace_text: str

    def calls(self, method: str, path: str) -> List[dict]:
        return [e for e in self.events
                if e["event"] == "api_call" and e["method"] == method and e["path"].startswith(path)]

    def handoffs(self) -> List[Tuple[int, str]]:
        """(turn, reason) for every handoff."""
        return [(e["turn"], e["reason"]) for e in self.events if e["event"] == "handoff"]

    def booked(self) -> bool:
        return any(e["event"] == "booked" for e in self.events)

    @property
    def all_replies(self) -> str:
        return "\n".join(self.replies)


Check = Tuple[str, Callable[[Run], bool]]


@dataclass
class Scenario:
    id: str
    turns: List[Tuple[Say, Dict]]  # (user text, extraction scripted mode should produce)
    checks: List[Check]
    mock_scenario: Optional[str] = None  # e.g. "api_failure"


# ---- checks shared by every scenario -------------------------------------- #
COMMON_CHECKS: List[Check] = [
    ("no phone/DOB in traces", lambda r: not any(v in r.trace_text for v in SENSITIVE)),
]


def no_names_leaked(r: Run) -> bool:
    return not any(name in r.all_replies for name in PATIENT_NAMES)


def slot_number(time_label: str) -> Callable[[str], str]:
    """Pick the numbered option whose line contains time_label, e.g. '08:30 AM'."""
    def pick(prev_reply: str) -> str:
        for line in prev_reply.splitlines():
            if time_label in line and line[:1].isdigit():
                return line.split(".", 1)[0]
        return "99"  # not offered: an invalid choice, so the checks fail loudly
    return pick


B = {"intent": "book_appointment"}
O = {"intent": "other"}
MAYA = {"phone": "555-0101", "dob": "1985-04-12"}

SCENARIOS = [
    Scenario(
        id="provider_lookup",
        turns=[("Which primary care providers are downtown?",
                {"intent": "provider_lookup", "specialty": "primary_care", "location": "downtown"})],
        checks=[
            ("calls GET /providers", lambda r: len(r.calls("GET", "/providers")) >= 1),
            ("lists providers from the API", lambda r: "Dr. Elena Brooks" in r.replies[-1] and "Dr. Marcus King" in r.replies[-1]),
            ("no identity check needed", lambda r: not r.calls("GET", "/patients")),
        ],
    ),
    Scenario(
        id="happy_path_booking",
        turns=[
            ("I want to book a primary care appointment downtown", {**B, "specialty": "primary_care", "location": "downtown"}),
            ("555-0101, April 12 1985", {**O, **MAYA}),
            ("1", O),
            ("yes", O),
        ],
        checks=[
            ("asks for identity first", lambda r: "phone number" in r.replies[0]),
            ("verifies via /patients/search", lambda r: len(r.calls("GET", "/patients/search")) == 1),
            ("fetches real availability", lambda r: len(r.calls("GET", "/availability")) == 1),
            ("shows slots before booking", lambda r: "Here are the available times" in r.replies[1]),
            ("asks for confirmation", lambda r: "Reply yes to confirm" in r.replies[2]),
            ("books only after 'yes'", lambda r: [c["turn"] for c in r.calls("POST", "/appointments")] == [4]),
            ("reports a real confirmation", lambda r: r.booked() and "Confirmation number: appt_" in r.replies[-1]),
        ],
    ),
    Scenario(
        id="no_patient_match",
        turns=[
            ("Book an appointment", B),
            ("555-9999, 1990-01-01", {**O, "phone": "555-9999", "dob": "1990-01-01"}),
            ("555-9999, 1990-01-01", {**O, "phone": "555-9999", "dob": "1990-01-01"}),
        ],
        checks=[
            ("asks again after first miss", lambda r: "couldn't find a record" in r.replies[1]),
            ("hands off on second miss", lambda r: r.handoffs() == [(3, "identity_unclear")]),
            ("never fetches availability", lambda r: not r.calls("GET", "/availability")),
            ("never books", lambda r: not r.calls("POST", "/appointments")),
            ("no patient data in replies", no_names_leaked),
        ],
    ),
    Scenario(
        id="multiple_patient_matches",
        turns=[
            ("Look up my appointment. Phone 555-0130, born 1978-09-22", {"intent": "view_appointments", "phone": "555-0130", "dob": "1978-09-22"}),
            ("I don't know my zip", O),
        ],
        checks=[
            ("asks for zip code", lambda r: "zip code" in r.replies[0]),
            ("shows no appointment details", lambda r: not r.calls("GET", "/patients/pat_")),
            ("no patient data in replies", no_names_leaked),
            ("hands off when it can't tell", lambda r: [h[1] for h in r.handoffs()] == ["identity_unclear"]),
        ],
    ),
    Scenario(
        id="slot_conflict",
        turns=[
            ("Book primary care downtown, 555-0101, 1985-04-12",
             {**B, "specialty": "primary_care", "location": "downtown", **MAYA}),
            (slot_number("08:30 AM"), O),  # slot_conflict_001
            ("yes", O),
        ],
        checks=[
            ("booking attempt gets 409", lambda r: [c["status"] for c in r.calls("POST", "/appointments")] == [409]),
            ("does not claim a booking", lambda r: not r.booked() and "You're booked" not in r.all_replies),
            ("explains the slot was taken", lambda r: "just taken" in r.replies[-1]),
            ("offers the remaining slots", lambda r: "1." in r.replies[-1] and "08:30 AM" not in r.replies[-1]),
        ],
    ),
]


# ---- harness -------------------------------------------------------------- #
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_mock(port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "mock-api" / "server.py"), "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/providers", timeout=0.2)
            return proc
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("mock API did not start")


def make_agent(sc: Scenario, base_url: str, tracer: Tracer, use_llm: bool, scripted: List[Dict]) -> Agent:
    api = SchedulingApiClient(base_url=base_url, mock_scenario=sc.mock_scenario, tracer=tracer)
    if use_llm:
        from extractor import LLMExtractor
        from guardrails import LLMGuard
        return Agent(api, tracer, LLMExtractor(tracer), LLMGuard(tracer))
    return Agent(api, tracer, lambda text, step: Extraction(**scripted[0]))


def run_scenario(sc: Scenario, use_llm: bool, verbose: bool) -> Tuple[int, int]:
    port = free_port()
    mock = start_mock(port)
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "trace.jsonl")
        tracer = Tracer(trace_path)
        scripted: List[Dict] = [{}]
        agent = make_agent(sc, f"http://127.0.0.1:{port}", tracer, use_llm, scripted)

        replies: List[str] = []
        try:
            for say, fields in sc.turns:
                text = say(replies[-1] if replies else "") if callable(say) else say
                scripted[0] = fields
                reply = agent.handle(text)
                replies.append(reply)
                if verbose:
                    print(f"    you> {text}\n    bot> " + reply.replace("\n", "\n         "))
        finally:
            mock.kill()
            mock.wait()

        trace_text = Path(trace_path).read_text() if os.path.exists(trace_path) else ""

    run = Run(replies, [json.loads(line) for line in trace_text.splitlines()], trace_text)
    checks = sc.checks + COMMON_CHECKS
    passed = 0
    for name, check in checks:
        try:
            ok = bool(check(run))
        except Exception as e:  # a check that crashes (e.g. missing reply) is a failure
            ok, name = False, f"{name} ({type(e).__name__})"
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return passed, len(checks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", action="store_true", help="use the real OpenAI extractor and guard model")
    parser.add_argument("-v", "--verbose", action="store_true", help="print each conversation")
    parser.add_argument("scenarios", nargs="*", help="scenario ids to run (default: all)")
    args = parser.parse_args()

    if args.llm:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("--llm needs OPENAI_API_KEY (in the environment or .env)")

    selected = [s for s in SCENARIOS if not args.scenarios or s.id in args.scenarios]
    print(f"Running {len(selected)} scenarios ({'LLM' if args.llm else 'scripted'} extraction)\n")

    total_passed = total = failed_scenarios = 0
    for sc in selected:
        print(sc.id)
        passed, count = run_scenario(sc, args.llm, args.verbose)
        total_passed, total = total_passed + passed, total + count
        failed_scenarios += passed < count
        print()

    print(f"{len(selected) - failed_scenarios}/{len(selected)} scenarios passed, {total_passed}/{total} checks")
    return 1 if failed_scenarios else 0


if __name__ == "__main__":
    sys.exit(main())
