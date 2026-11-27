from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from tracing import Tracer

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = os.environ.get("SCHEDULING_API_URL", "http://localhost:4010")
DEFAULT_TIMEOUT = 10.0

SPECIALTIES = ("primary_care", "dermatology")
LOCATIONS = ("downtown", "uptown", "lakeside")
HANDOFF_REASONS = (
    "user_requested",
    "identity_unclear",
    "unsupported_request",
    "medical_advice",
    "api_failure",
    "no_availability",
    "other",
)

class ApiError(Exception):
    """Base error for any non-success response or transport failure."""

    def __init__(self, status: Optional[int], code: str, message: str):
        super().__init__(f"[{status}] {code}: {message}")
        self.status = status
        self.code = code
        self.message = message


class BadRequestError(ApiError):
    """400 – invalid or missing input (incl. confirmation_required)."""


class NotFoundError(ApiError):
    """404 – resource does not exist."""


class SlotConflictError(ApiError):
    """409 – the selected slot is no longer available."""


class ServiceUnavailableError(ApiError):
    """503, connection refused, or timeout – the scheduling system is down."""


_STATUS_TO_ERROR = {
    400: BadRequestError,
    404: NotFoundError,
    409: SlotConflictError,
    503: ServiceUnavailableError,
}

class SchedulingApiClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        mock_scenario: Optional[str] = None,
        tracer: Optional[Tracer] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.mock_scenario = mock_scenario
        self.tracer = tracer

    def search_patients(self, phone: str, dob: str) -> List[Dict[str, Any]]:
        data = self._request("GET", "/patients/search", params={"phone": phone, "dob": dob})
        return data.get("matches", [])

    def get_patient_appointments(self, patient_id: str) -> List[Dict[str, Any]]:
        path = f"/patients/{urllib.parse.quote(patient_id, safe='')}/appointments"
        data = self._request("GET", path)
        return data.get("appointments", [])

    def search_providers(
        self, specialty: Optional[str] = None, location: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        data = self._request(
            "GET", "/providers", params={"specialty": specialty, "location": location}
        )
        return data.get("providers", [])

    def search_availability(
        self,
        patient_id: str,
        specialty: str,
        location: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        data = self._request(
            "GET",
            "/availability",
            params={
                "patientId": patient_id,
                "specialty": specialty,
                "location": location,
                "startDate": start_date,
                "endDate": end_date,
            },
        )
        return data.get("slots", [])

    def book_appointment(self, patient_id: str, slot_id: str, confirmed: bool) -> Dict[str, Any]:
        data = self._request(
            "POST",
            "/appointments",
            body={"patientId": patient_id, "slotId": slot_id, "confirmed": confirmed},
        )
        return data["appointment"]

    def create_handoff(
        self, reason: str, summary: str, patient_id: Optional[str] = None
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"reason": reason, "summary": summary}
        if patient_id:
            body["patientId"] = patient_id
        return self._request("POST", "/handoffs", body=body)

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = self.base_url + path
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            if clean:
                url += "?" + urllib.parse.urlencode(clean)

        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if self.mock_scenario:
            headers["X-Mock-Scenario"] = self.mock_scenario

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        started = time.perf_counter()
        status: Optional[int] = None
        error_code: Optional[str] = None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = resp.status
                payload = _parse_json(resp.read())
                return payload
        except urllib.error.HTTPError as err:
            status = err.code
            payload = _parse_json(err.read())
            code = error_code = payload.get("code", "http_error")
            message = payload.get("message", err.reason or "Request failed")
            error_cls = _STATUS_TO_ERROR.get(status, ApiError)
            if status >= 500 and error_cls is ApiError:
                error_cls = ServiceUnavailableError
            raise error_cls(status, code, message) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            reason = getattr(err, "reason", err)
            error_code = "connection_error"
            raise ServiceUnavailableError(None, "connection_error", str(reason)) from None
        finally:
            # Trace method/path/status/latency only — never query params or bodies,
            # which contain phone numbers and dates of birth.
            if self.tracer:
                self.tracer.event(
                    "api_call",
                    method=method,
                    path=path,
                    status=status,
                    error_code=error_code,
                    latency_ms=round((time.perf_counter() - started) * 1000, 1),
                )


def _parse_json(raw: bytes) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
