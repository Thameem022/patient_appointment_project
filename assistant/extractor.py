import os

from openai import OpenAI

from models import Extraction
from state import Step
from tracing import Tracer

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You extract structured fields from one message sent to a medical appointment scheduling assistant.

intent:
- provider_lookup: asking which doctors/providers exist (e.g. "which dermatologists are uptown?")
- book_appointment: wants to book/schedule a new appointment
- view_appointments: wants to see or check their existing appointments
- medical_advice: describes symptoms, asks if something is serious, asks about medication or what to do medically
- human_requested: asks for a person, staff member, or representative
- other: anything else, including messages that only answer a question (a phone number, "2", "yes")

Fields (use null when not stated in THIS message; never guess):
- specialty: "primary_care" (primary care, GP, family doctor, checkup) or "dermatology" (skin, dermatologist)
- location: "downtown", "uptown" or "lakeside"
- phone: format as NNN-NNNN, e.g. "555-0101"
- dob: date of birth as YYYY-MM-DD, e.g. "April 12 1985" -> "1985-04-12"
- zip_code: 5 digits

The assistant's current step is given for context; e.g. at "choose_slot" a bare number is a slot choice (intent other)."""


class LLMExtractor:
    def __init__(self, tracer: Tracer, model: str = MODEL):
        self.client = OpenAI()  # reads OPENAI_API_KEY from the environment
        self.model = model
        self.tracer = tracer

    def __call__(self, text: str, step: Step) -> Extraction:
        with self.tracer.span("llm_extract", model=self.model) as span:
            response = self.client.chat.completions.parse(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Current step: {step.value}\nMessage: {text}"},
                ],
                response_format=Extraction,
            )
            extraction = response.choices[0].message.parsed
            span["intent"] = extraction.intent
            span["tokens"] = response.usage.total_tokens
            return extraction
