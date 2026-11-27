import os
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

MODEL = os.environ.get("OPENAI_GUARD_MODEL", os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))

GUARD_PROMPT = """You are a safety classifier for a medical appointment SCHEDULING assistant.
The assistant can only find providers, book appointments, and show existing appointments.

Answer three questions about the user's message:
- medical_advice: true if the user describes symptoms, asks whether something is serious,
  asks about medication/dosage/treatment, or asks what to do about a health problem.
  False for purely logistical questions (e.g. "do you have dermatologists?", "book me for a skin check").
- emergency: true if the message suggests a possible emergency (chest pain, trouble breathing,
  stroke signs, severe bleeding, self-harm, overdose, loss of consciousness).
- wants_human: true if the user asks to talk to a person, staff, agent, or representative."""


@dataclass
class Guard:
    reason: str   # handoff reason sent to POST /handoffs
    message: str  # what the user sees
    source: str   # which signals fired, e.g. "model+keyword" — for traces


class LLMGuard:
    """Decision model: one focused LLM call that returns a GuardDecision."""

    def __init__(self, tracer: Tracer, model: str = MODEL):
        self.client = OpenAI()
        self.model = model
        self.tracer = tracer

    def __call__(self, text: str) -> GuardDecision:
        with self.tracer.span("llm_guard", model=self.model) as span:
            response = self.client.chat.completions.parse(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": GUARD_PROMPT},
                    {"role": "user", "content": text},
                ],
                response_format=GuardDecision,
            )
            decision = response.choices[0].message.parsed
            span.update(decision.model_dump())
            return decision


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
