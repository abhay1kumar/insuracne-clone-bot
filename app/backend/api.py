"""REST facade over the fake backend, so the bot can also talk to it over HTTP
(BACKEND_MODE=http) exactly like it would talk to a real system of record."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel

from app.backend.service import FakeBackend
from app.config import get_settings

router = APIRouter(prefix="/mock-api", tags=["mock backend"])
_backend = FakeBackend()


def _auth(authorization: str = Header(default="")) -> None:
    if authorization != f"Bearer {get_settings().mock_api_token}":
        raise HTTPException(status_code=401, detail="invalid token")


class AuthLookup(BaseModel):
    dob: str
    zip: str
    ssn4: str


class SmsIn(BaseModel):
    to: str
    body: str


class CallbackIn(BaseModel):
    number: str
    sessionId: str
    reason: str = ""


@router.post("/members/lookup", dependencies=[Depends(_auth)])
def lookup(body: AuthLookup) -> dict:
    return {"queryResult": _backend.lookup_members(body.dob, body.zip, body.ssn4)}


@router.get("/members/{name_id}/data", dependencies=[Depends(_auth)])
def member_data(name_id: str) -> dict:
    return _backend.get_member_data(name_id)


@router.get("/operations/hours", dependencies=[Depends(_auth)])
def hours() -> dict:
    return {"queryResult": _backend.hours_of_operation()}


@router.get("/operations/call-center", dependencies=[Depends(_auth)])
def call_center() -> dict:
    return _backend.call_center_status()


@router.post("/calls/summary", dependencies=[Depends(_auth)])
def call_summary(body: dict) -> dict:
    return _backend.save_call_summary(body)


@router.post("/sms", dependencies=[Depends(_auth)])
def sms(body: SmsIn) -> dict:
    return _backend.send_sms(body.to, body.body)


@router.post("/callbacks", dependencies=[Depends(_auth)])
def callbacks(body: CallbackIn) -> dict:
    return _backend.schedule_callback(body.number, body.sessionId, body.reason)
