"""Backend client used by the dialogs. In-process by default; HTTP when BACKEND_MODE=http."""
from __future__ import annotations

import logging

import httpx

from app.backend.service import FakeBackend
from app.config import get_settings

log = logging.getLogger(__name__)


class BackendError(RuntimeError):
    pass


class BackendClient:
    def __init__(self, mode: str | None = None, backend: FakeBackend | None = None):
        s = get_settings()
        self.mode = mode or s.backend_mode
        self._local = backend or FakeBackend()
        self._http = None
        if self.mode == "http":
            self._http = httpx.Client(base_url=s.backend_base_url, timeout=10.0,
                                      headers={"Authorization": f"Bearer {s.mock_api_token}"})

    def _call(self, method: str, path: str, local_fn, json: dict | None = None):
        if self._http is None:
            return local_fn()
        try:
            resp = self._http.request(method, path, json=json)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            log.error("backend %s %s failed: %s", method, path, exc)
            raise BackendError(str(exc)) from exc

    def lookup_members(self, dob: str, zip_code: str, ssn4: str) -> list[dict]:
        data = self._call("POST", "/members/lookup",
                          lambda: {"queryResult": self._local.lookup_members(dob, zip_code, ssn4)},
                          {"dob": dob, "zip": zip_code, "ssn4": ssn4})
        return data.get("queryResult", [])

    def get_member_data(self, name_id: str) -> dict:
        return self._call("GET", f"/members/{name_id}/data", lambda: self._local.get_member_data(name_id))

    def hours_of_operation(self) -> list[dict]:
        data = self._call("GET", "/operations/hours", lambda: {"queryResult": self._local.hours_of_operation()})
        return data.get("queryResult", [])

    def call_center_status(self) -> dict:
        return self._call("GET", "/operations/call-center", self._local.call_center_status)

    def save_call_summary(self, payload: dict) -> dict:
        return self._call("POST", "/calls/summary", lambda: self._local.save_call_summary(payload), payload)

    def send_sms(self, to: str, body: str) -> dict:
        return self._call("POST", "/sms", lambda: self._local.send_sms(to, body), {"to": to, "body": body})

    def schedule_callback(self, number: str, session_id: str, reason: str) -> dict:
        return self._call("POST", "/callbacks", lambda: self._local.schedule_callback(number, session_id, reason),
                          {"number": number, "sessionId": session_id, "reason": reason})
