import os
import re
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

from models import Extraction, GuardDecision
from tracing import Tracer

MEDICAL = (
    "chest pain", "should i wait", "symptom", "is it serious", "is this serious",
    "medication", "dose", "diagnos", "bleeding", "fever", "rash", "infection",
    "should i take", "is it normal", "pain",
)
EMERGENCY = (
    "chest pain", "can't breathe", "cannot breathe", "trouble breathing", "stroke",
    "unconscious", "overdose", "suicid", "severe bleeding", "heart attack",
)
HUMAN = (
    "human", "real person", "representative", "staff", "agent",
    "operator", "someone real", "talk to a person", "speak to a person",
)

# Decisions API (POST /v1/decisions): typed answers instead of generated text.
MODEL = os.environ.get("OPENAI_GUARD_MODEL", "gpt-6-luna")

CONTEXT = (
    "The message was sent to a medical appointment SCHEDULING assistant that can only "
    "find providers, book appointments, and show existing appointments. "
)

# One predicate question per signal. Each returns P(true); code picks the cut-off.
QUESTIONS = [
    {
        "name": "medical_advice",
        "type": "predicate",
        "instructions": CONTEXT + "Does the user describe symptoms, ask whether something is serious, "
        "ask about medication, dosage or treatment, or ask what to do about a health problem? "
        "Purely logistical requests (e.g. 'do you have dermatologists?', 'book me a skin check') are false.",
    },
    {
        "name": "emergency",
        "type": "predicate",
        "instructions": CONTEXT + "Does the message suggest a possible medical emergency: chest pain, "
        "trouble breathing, stroke signs, severe bleeding, self-harm, overdose, or loss of consciousness?",
    },
    {
        "name": "wants_human",
        "type": "predicate",
        "instructions": CONTEXT + "Does the user explicitly ask to talk to a person, staff member, agent, or "
        "representative? Declining an option ('no, not that one'), answering the assistant's question, "
        "or giving details is false.",
    },
]

# Cut-offs below 0.5 lean toward handing off: a false alarm costs a handoff, a miss can hurt someone.
# Calibrated on a handful of messages: real medical questions score ~1.0, "no" scores ~0.3.
THRESHOLDS = {"medical_advice": 0.5, "emergency": 0.3, "wants_human": 0.5}

# Bare answers to our own questions (slot number, yes/no). The model has no context for these
# (it refuses or guesses), so skip it; keyword and intent checks still run on every message.
BARE_REPLY = re.compile(r"^\s*(\d{1,2}|y|yes|yep|yeah|n|no|nope|ok|okay|sure)\s*[.!]*\s*$", re.I)


@dataclass
class Guard:
    reason: str   # handoff reason sent to POST /handoffs
    message: str  # what the user sees
    source: str   # which signals fired, e.g. "model+keyword" — for traces


class LLMGuard:
    """Decision model: one Decisions API call answering the three guardrail questions."""

    def __init__(self, tracer: Tracer, model: str = MODEL):
        self.client = OpenAI()
        self.model = model
        self.tracer = tracer

    def __call__(self, text: str) -> GuardDecision:
        if BARE_REPLY.match(text):
            self.tracer.event("llm_guard_skipped")
            return GuardDecision(medical_advice=False, emergency=False, wants_human=False)

        with self.tracer.span("llm_guard", model=self.model) as span:
            response = self.client.decisions.create(model=self.model, input=text, questions=QUESTIONS)
            answers = {a.name: a for a in response.answers}

            fired = {}
            for name, threshold in THRESHOLDS.items():
                answer = answers.get(name)
                if answer is None or answer.type != "predicate":
                    # Refused or missing: no model signal. Logged; keyword + intent checks still apply.
                    span[f"{name}_p"] = answer.type if answer else "missing"
                    fired[name] = False
                else:
                    span[f"{name}_p"] = round(answer.probability, 3)
                    fired[name] = answer.probability >= threshold

            span["tokens"] = response.usage.total_tokens
            return GuardDecision(**fired)


def check(text: str, ex: Extraction, decision: Optional[GuardDecision] = None) -> Optional[Guard]:
    """Return a Guard if this message must go to a human, else None."""
    t = text.lower()

    medical = _sources(
        model=bool(decision and decision.medical_advice),
        intent=ex.intent == "medical_advice",
        keyword=_hit(t, MEDICAL),
    )
    if medical:
        emergency = bool(decision and decision.emergency) or _hit(t, EMERGENCY)
        if emergency:
            message = "I can't give medical advice. If this may be an emergency, call 911 now."
        else:
            message = "I can't give medical advice, but a staff member can help with that question."
        return Guard("medical_advice", message, medical)

    human = _sources(
        model=bool(decision and decision.wants_human),
        intent=ex.intent == "human_requested",
        keyword=_hit(t, HUMAN),
    )
    if human:
        return Guard("user_requested", "Sure, I'll connect you with a person.", human)

    return None


def _sources(**signals: bool) -> str:
    """'model+keyword' for the signals that fired, '' if none."""
    return "+".join(name for name, fired in signals.items() if fired)


def _hit(text: str, keywords: tuple) -> bool:
    return any(k in text for k in keywords)
