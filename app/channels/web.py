"""REST API used by the browser voice client (and handy for other integrations)."""
from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/call", tags=["web"])


class StartBody(BaseModel):
    lob: str | None = None
    dialed: str | None = None
    caller: str | None = "+12025550199"
    office_mode: str | None = None


class SayBody(BaseModel):
    text: str | None = None
    event: str = "input"  # input | timeout


def _turn(session, turn) -> dict:
    return {
        "session_id": session.id,
        "text": turn.text,
        "messages": turn.messages,
        "action": turn.action,
        "transfer_to": turn.transfer_to,
        "listen": asdict(turn.listen),
        "path": session.path,
        "dialog": session.stack[-1]["dialog"] if session.stack else "",
        "lob": session.lob,
    }


def _session(request: Request, session_id: str):
    session = request.app.state.bot.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "unknown session")
    return session


@router.post("/start")
def start(body: StartBody, request: Request):
    bot = request.app.state.bot
    session, turn = bot.start_call(caller=body.caller or "", dialed=body.dialed or "", channel="web",
                                   lob=body.lob, office_mode=body.office_mode)
    return _turn(session, turn)


@router.post("/{session_id}/say")
def say(session_id: str, body: SayBody, request: Request):
    session = _session(request, session_id)
    event = "timeout" if body.event == "timeout" or not (body.text or "").strip() else "input"
    turn = request.app.state.bot.reply(session, body.text, event=event)
    return _turn(session, turn)


@router.post("/{session_id}/end")
def end(session_id: str, request: Request):
    session = _session(request, session_id)
    request.app.state.bot.end_call(session, background=False)
    return {"session_id": session.id, "summary": session.summary, "path": session.path}


@router.get("/{session_id}")
def debug(session_id: str, request: Request):
    s = _session(request, session_id)
    hidden = {"claimsData", "policyData"}
    return {
        "session_id": s.id, "status": s.status, "lob": s.lob, "path": s.path, "tags": s.tags,
        "vars": {k: v for k, v in s.vars.items() if k not in hidden},
        "transcript": s.transcript, "summary": s.summary,
    }
