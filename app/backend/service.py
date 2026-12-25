"""Fake insurance back office.

Stands in for the back-office systems a production bot would call:
  member lookup       -> lookup_members()
  member data         -> get_member_data()   (policies + claims + NSF payments)
  hours of operation  -> hours_of_operation()
  call center status  -> call_center_status()
  call summary        -> save_call_summary()
  SMS                 -> send_sms()
  callbacks           -> schedule_callback()
Data lives in data/fake_db.json; writes go to data/runtime/*.jsonl.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings

_lock = threading.Lock()


class FakeBackend:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or get_settings().data_dir
        self.db = json.loads((self.data_dir / "fake_db.json").read_text(encoding="utf-8"))
        self.runtime = self.data_dir / "runtime"

    # ---- authentication ------------------------------------------------
    def lookup_members(self, dob: str, zip_code: str, ssn4: str) -> list[dict]:
        """All profiles matching DOB + ZIP + last-4 SSN (any company)."""
        out = []
        for p in self.db["people"]:
            if p["dateOfBirth"] == dob and p["zip"] == zip_code and p["last4SSN"] == ssn4:
                out.append({k: v for k, v in p.items() if not k.startswith("_")})
        return out

    # ---- policy / claims ------------------------------------------------
    def get_member_data(self, name_id: str) -> dict:
        policies = self.db["policies"].get(name_id)
        claims = self.db["claims"].get(name_id)
        nsf = self.db.get("nsf_payments", {}).get(name_id, [])
        if policies is None:
            policy_status = "not_found"
        elif not policies:
            policy_status = "empty"
        else:
            policy_status = "found"
        return {
            "policyData": policies or [],
            "claimsData": claims or [],
            "nsfPayment": nsf,
            "policyStatus": policy_status,
            "claimsStatus": "not_found" if claims is None else ("empty" if not claims else "found"),
            "isMultiPolicy": bool(policies and len(policies) > 1),
            "isMultiClaims": bool(claims and len(claims) > 1),
        }

    # ---- operations ----------------------------------------------------
    def hours_of_operation(self) -> list[dict]:
        return self.db.get("hours_of_operation", [])

    def call_center_status(self) -> dict:
        return self.db.get("call_center", {"status": "open", "agents_available": True})

    def save_call_summary(self, payload: dict) -> dict:
        record = {"id": str(uuid.uuid4()), "receivedAt": _now(), **payload}
        self._append("call_summaries.jsonl", record)
        return {"status": "accepted", "id": record["id"]}

    def send_sms(self, to: str, body: str) -> dict:
        record = {"id": str(uuid.uuid4()), "to": to, "body": body, "sentAt": _now()}
        self._append("sms_outbox.jsonl", record)
        return {"status": "SUCCESS", "id": record["id"]}

    def schedule_callback(self, number: str, session_id: str, reason: str) -> dict:
        record = {"id": str(uuid.uuid4()), "number": number, "sessionId": session_id,
                  "reason": reason, "createdAt": _now()}
        self._append("callbacks.jsonl", record)
        return {"status": "SCHEDULED", "id": record["id"]}

    def _append(self, filename: str, record: dict) -> None:
        with _lock:
            self.runtime.mkdir(parents=True, exist_ok=True)
            with open(self.runtime / filename, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
