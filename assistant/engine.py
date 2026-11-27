"""Conversation engine: the LLM extracts fields, this code decides what happens next."""

import re
from datetime import datetime
from typing import Callable, Dict, Optional

import guardrails
from client import ApiError, SchedulingApiClient, ServiceUnavailableError, SlotConflictError
from models import Appointment, Extraction, GuardDecision, Patient, Provider, Slot
from state import ConversationState, Step
from tracing import Tracer

MAX_IDENTITY_ATTEMPTS = 2  # failed patient searches before handing off
MAX_REPEATS = 2            # same question in a row before handing off
MAX_SLOTS_SHOWN = 5

YES = re.compile(r"\b(y|yes|yep|yeah|ok|okay|sure|confirm|book it)\b")
NO = re.compile(r"\b(no|nope|not|cancel|stop|wait|don't|dont)\b|n't\b")

IDENTITY_PROMPTS = {"phone": "phone number (e.g. 555-0101)", "dob": "date of birth (YYYY-MM-DD)"}
REMEMBERED_FIELDS = ("phone", "dob", "zip_code", "specialty", "location")


class Agent:
    def __init__(
        self,
        api: SchedulingApiClient,
        tracer: Tracer,
        extractor: Callable[[str, Step], Extraction],
        guard_model: Optional[Callable[[str], GuardDecision]] = None,
    ):
        self.api = api
        self.tracer = tracer
        self.extractor = extractor
        self.guard_model = guard_model
        self.state = ConversationState()
        self._provider_names: Optional[Dict[str, str]] = None

    # ---- entry point ------------------------------------------------------ #
    def handle(self, text: str) -> str:
        """One user message in, one assistant reply out."""
        self.tracer.next_turn()
        if self.state.step in (Step.DONE, Step.HANDOFF):
            self.state = ConversationState()

        reply = self._reply(text)
        self.tracer.event("bot_turn", step=self.state.step.value)
        return reply

    def _reply(self, text: str) -> str:
        try:
            ex = self.extractor(text, self.state.step)
        except Exception as e:
            # LLM down or bad output: don't guess what the user meant, hand off.
            # Keyword guardrails still run, so an emergency still gets "call 911".
            self.tracer.event("extractor_error", error=type(e).__name__)
            guard = guardrails.check(text, Extraction(intent="other"))
            if guard:
                return self._handoff(guard.reason, guard.message)
            return self._handoff("other", "I'm having trouble understanding messages right now.")

        self.tracer.event("user_turn", intent=ex.intent, step=self.state.step.value)
        try:
            return self._route(text, ex)
        except ServiceUnavailableError:
            return self._handoff("api_failure", "Our scheduling system is unavailable right now, so I can't finish this.")
        except ApiError as e:
            return self._handoff("other", f"Something went wrong on our side ({e.code}).")

    # ---- routing ---------------------------------------------------------- #
    def _route(self, text: str, ex: Extraction) -> str:
        s = self.state

        guard = guardrails.check(text, ex, self._guard_decision(text))
        if guard:
            self.tracer.event("guardrail", reason=guard.reason, source=guard.source, intent=ex.intent)
            return self._handoff(guard.reason, guard.message)

        # Did the user change what they're asking for (not just answer the question)?
        changed_request = ex.intent == "view_appointments" or self._differs(ex, "specialty", "location")
        # A corrected phone/DOB before we've settled on a patient means search again.
        if not s.patient and self._differs(ex, "phone", "dob"):
            s.candidates = []
        self._remember(ex)

        # Steps waiting for a specific answer. A valid answer always wins; only a
        # message that isn't one (and changes the request) leaves the step.
        if s.step in (Step.CHOOSE_SLOT, Step.CONFIRM):
            if s.step == Step.CHOOSE_SLOT:
                reply = self._choose_slot(text)
                retry = f"Please reply with a number from 1 to {len(s.slots)}."
            else:
                reply = self._confirm(text)
                retry = "Please reply yes to book, or no to pick another time."
            if reply is not None or not changed_request:
                return reply or retry
            s.slots, s.selected_slot = [], None
            s.step = Step.START

        if s.intent == "provider_lookup":
            return self._providers()
        if s.intent in ("book_appointment", "view_appointments"):
            return self._patient_flow()
        return "I can help you find a provider, book an appointment, or check your appointments. What would you like to do?"

    def _guard_decision(self, text: str) -> Optional[GuardDecision]:
        if not self.guard_model:
            return None
        try:
            return self.guard_model(text)
        except Exception as e:
            # Decision model down: keyword + intent checks still run.
            self.tracer.event("guard_fallback", error=type(e).__name__)
            return None

    def _differs(self, ex: Extraction, *names: str) -> bool:
        """True if the extraction has a new value for any of these fields."""
        return any(getattr(ex, n) and getattr(ex, n) != getattr(self.state, n) for n in names)

    def _remember(self, ex: Extraction) -> None:
        for name in REMEMBERED_FIELDS:
            value = getattr(ex, name)
            if value:
                setattr(self.state, name, value)
        if ex.intent != "other":
            self.state.intent = ex.intent

    # ---- provider lookup (no identity needed) ----------------------------- #
    def _providers(self) -> str:
        s = self.state
        providers = [Provider(**p) for p in self.api.search_providers(s.specialty, s.location)]
        s.step = Step.DONE
        if not providers:
            what = _label(s.specialty) + " providers" if s.specialty else "providers"
            where = f" at {s.location}" if s.location else ""
            return f"There are no {what}{where} in our system. Try another location or specialty."
        lines = [f"- {p.name} ({_label(p.specialty)}) at {', '.join(p.locations)}" for p in providers]
        return "Here are the providers I found:\n" + "\n".join(lines)

    # ---- identity --------------------------------------------------------- #
    def _identify(self) -> Optional[str]:
        """Return a question or handoff message, or None once exactly one patient is known."""
        s = self.state
        if s.patient:
            return None

        missing = s.missing_identity()
        if missing:
            question = "To find your record, please give your " + " and ".join(IDENTITY_PROMPTS[m] for m in missing) + "."
            return self._ask(Step.NEED_IDENTITY, question, "identity_unclear")

        if not s.candidates:
            s.candidates = [Patient(**p) for p in self.api.search_patients(s.phone, s.dob)]
            s.identity_attempts += 1

        if not s.candidates:
            if s.identity_attempts >= MAX_IDENTITY_ATTEMPTS:
                return self._handoff("identity_unclear", "I still couldn't find a record with those details.")
            s.phone = s.dob = None
            s.step = Step.NEED_IDENTITY
            return "I couldn't find a record with that phone number and date of birth. Please check them and send both again."

        if len(s.candidates) == 1:
            s.patient = s.candidates[0]
            return None

        # Several matches: never reveal them, ask for the one field that differs.
        if not s.zip_code:
            if s.step == Step.NEED_ZIP:
                return self._handoff("identity_unclear", "I need the zip code to tell the records apart.")
            s.step = Step.NEED_ZIP
            return "I found more than one record with those details. What is the zip code on your account?"

        matches = [p for p in s.candidates if p.zipCode == s.zip_code]
        if len(matches) == 1:
            s.patient = matches[0]
            return None
        return self._handoff("identity_unclear", "I couldn't confidently confirm which record is yours.")

    # ---- booking / viewing ------------------------------------------------ #
    def _patient_flow(self) -> str:
        s = self.state
        question = self._identify()
        if question:
            return question

        if s.intent == "view_appointments":
            return self._appointments()

        if s.missing_details():
            return self._ask(
                Step.NEED_DETAILS,
                "Which specialty do you need: primary care or dermatology? You can also name a location (downtown, uptown, lakeside).",
                "other",
            )

        slots = [Slot(**x) for x in self.api.search_availability(s.patient.patientId, s.specialty, s.location)]
        s.slots = [x for x in slots if x.available][:MAX_SLOTS_SHOWN]
        if not s.slots:
            where = f" at {s.location}" if s.location else ""
            return self._handoff("no_availability", f"There are no open {_label(s.specialty)} appointments{where}.")

        s.step = Step.CHOOSE_SLOT
        return "Here are the available times:\n" + self._slot_list() + "\nReply with the number you want."

    def _ask(self, step: Step, question: str, reason: str) -> str:
        """Ask a question; hand off if we keep asking the same one with no progress."""
        s = self.state
        s.repeats = s.repeats + 1 if (s.step == step and s.last_question == question) else 0
        if s.repeats >= MAX_REPEATS:
            return self._handoff(reason, "I'm having trouble getting the details I need.")
        s.step, s.last_question = step, question
        return question

    def _choose_slot(self, text: str) -> Optional[str]:
        """Reply to a slot choice, or None if the message isn't a valid choice."""
        s = self.state
        m = re.search(r"\b(\d{1,2})\b", text)
        if not m or not 1 <= int(m.group(1)) <= len(s.slots):
            return None
        s.selected_slot = s.slots[int(m.group(1)) - 1]
        s.step = Step.CONFIRM
        return f"Book {self._describe(s.selected_slot)}? Reply yes to confirm or no to pick another time."

    def _confirm(self, text: str) -> Optional[str]:
        """Reply to yes/no, or None if the message is neither."""
        s = self.state
        t = text.lower().replace("’", "'")
        if NO.search(t):
            s.selected_slot = None
            s.step = Step.CHOOSE_SLOT
            return "No problem. Pick another number:\n" + self._slot_list()
        if not YES.search(t):
            return None

        slot = s.selected_slot
        try:
            appt = Appointment(**self.api.book_appointment(s.patient.patientId, slot.slotId, confirmed=True))
        except SlotConflictError:
            s.slots = [x for x in s.slots if x.slotId != slot.slotId]
            s.selected_slot = None
            if not s.slots:
                return self._handoff("no_availability", "That time was just taken and there are no other open times.")
            s.step = Step.CHOOSE_SLOT
            return "Sorry, that time was just taken by someone else. Here are the remaining options:\n" + self._slot_list()

        s.step = Step.DONE
        self.tracer.event("booked", appointment_id=appt.appointmentId)
        return f"You're booked: {self._describe(slot)}. Confirmation number: {appt.appointmentId}."

    def _appointments(self) -> str:
        s = self.state
        appts = [Appointment(**a) for a in self.api.get_patient_appointments(s.patient.patientId)]
        s.step = Step.DONE
        if not appts:
            return "You don't have any appointments on file."
        lines = [f"- {_label(a.specialty)} at {a.location}, {_when(a.startTime)} ({a.status})" for a in appts]
        return "Your appointments:\n" + "\n".join(lines)

    # ---- handoff ---------------------------------------------------------- #
    def _handoff(self, reason: str, message: str) -> str:
        s = self.state
        summary = f"intent={s.intent}; step={s.step.value}; specialty={s.specialty}; location={s.location}"
        s.step = Step.HANDOFF
        s.handoff_reason = reason
        self.tracer.event("handoff", reason=reason)
        try:
            res = self.api.create_handoff(reason, summary, s.patient.patientId if s.patient else None)
        except ApiError:
            return f"{message} Please call the clinic directly so a staff member can help you."
        return f"{message} I've passed this to a staff member who will follow up (reference {res['handoffId']})."

    # ---- formatting ------------------------------------------------------- #
    def _slot_list(self) -> str:
        return "\n".join(f"{i}. {self._describe(x)}" for i, x in enumerate(self.state.slots, 1))

    def _describe(self, slot: Slot) -> str:
        return f"{_label(slot.specialty)} at {slot.location}, {_when(slot.startTime)} ({self._provider_name(slot.providerId)})"

    def _provider_name(self, provider_id: str) -> str:
        if self._provider_names is None:
            self._provider_names = {p["providerId"]: p["name"] for p in self.api.search_providers()}
        return self._provider_names.get(provider_id, provider_id)


def _label(specialty: str) -> str:
    return specialty.replace("_", " ")


def _when(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%a %b %d, %I:%M %p")
