from typing import Literal, Optional

from pydantic import BaseModel

Specialty = Literal["primary_care", "dermatology"]
Location = Literal["downtown", "uptown", "lakeside"]


class Patient(BaseModel):
    patientId: str
    firstName: str
    lastName: str
    dateOfBirth: str
    phone: str
    zipCode: str
    establishedPatient: bool


class Slot(BaseModel):
    slotId: str
    providerId: str
    specialty: str
    location: str
    startTime: str
    available: bool


class Provider(BaseModel):
    providerId: str
    name: str
    specialty: str
    locations: list[str]
    modalities: list[str]


class Appointment(BaseModel):
    appointmentId: str
    patientId: str
    providerId: str
    specialty: str
    location: str
    startTime: str
    status: str


class GuardDecision(BaseModel):
    medical_advice: bool
    emergency: bool
    wants_human: bool


class Extraction(BaseModel):
    intent: Literal["provider_lookup", "book_appointment", "view_appointments", "medical_advice", "human_requested", "other"]
    specialty: Optional[Specialty] = None
    location: Optional[Location] = None
    phone: Optional[str] = None
    dob: Optional[str] = None
    zip_code: Optional[str] = None
