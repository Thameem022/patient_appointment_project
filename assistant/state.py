from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from models import Patient, Slot


class Step(str, Enum):
    START = "start"
    NEED_IDENTITY = "need_identity"
    NEED_ZIP = "need_zip"
    NEED_DETAILS = "need_details"
    CHOOSE_SLOT = "choose_slot"
    CONFIRM = "confirm"
    DONE = "done"
    HANDOFF = "handoff"


@dataclass
class ConversationState:
    step: Step = Step.START
    intent: Optional[str] = None

    phone: Optional[str] = None
    dob: Optional[str] = None
    zip_code: Optional[str] = None
    specialty: Optional[str] = None
    location: Optional[str] = None

    identity_attempts: int = 0
    last_question: Optional[str] = None  # to notice when we're repeating ourselves
    repeats: int = 0
    candidates: list[Patient] = field(default_factory=list)
    patient: Optional[Patient] = None
    slots: list[Slot] = field(default_factory=list)
    selected_slot: Optional[Slot] = None

    handoff_reason: Optional[str] = None

    def missing_identity(self) -> list[str]:
        return [name for name in ("phone", "dob") if not getattr(self, name)]

    def missing_details(self) -> list[str]:
        return [] if self.specialty else ["specialty"]
