"""Bot assembly: wires the engine, dialogs, brain and backend together and keeps
sessions in memory (swap SessionStore for Redis or a database in production)."""
from __future__ import annotations

import logging
import threading

from app.backend.client import BackendClient
from app.config import get_settings
from app.dialogs.authentication import Authentication
from app.dialogs.conversation import Feedback, FollowUp, Welcome
from app.dialogs.policy_claims import ClaimStatus, PolicyDetails
from app.dialogs.transfers import (CallbackConfirmation, CancelPolicy, Deflection, DirectAgent, Failover,
                                   HealthcareProvider, MakePayment, NoAgents)
from app.engine.core import Engine, Session, Turn
from app.engine.summary import finalize
from app.llm.claude import build_brain

log = logging.getLogger(__name__)

DIALOGS = [Welcome(), FollowUp(), Feedback(), Authentication(), PolicyDetails(), ClaimStatus(), MakePayment(),
           CancelPolicy(), HealthcareProvider(), DirectAgent(), Failover(), NoAgents(), CallbackConfirmation(),
           Deflection()]


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def put(self, session: Session) -> None:
        with self._lock:
            self._sessions[session.id] = session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def all(self) -> list[Session]:
        return list(self._sessions.values())


class VoiceBot:
    """Runs calls with the LangGraph agent when Claude is available, else with the dialog engine.

    `llm` lets tests (or another deployment) pass a LangChain chat model directly.
    """

    def __init__(self, brain=None, backend=None, settings=None, llm=None):
        self.settings = settings or get_settings()
        self.brain = brain or build_brain()
        self.backend = backend or BackendClient()
        self.engine = Engine(self.brain, self.backend, self.settings, {d.name: d for d in DIALOGS})
        self.agent = self._build_agent(llm)
        self.sessions = SessionStore()
        self._lock = threading.Lock()
        log.info("VoiceBot ready (mode=%s, brain=%s, backend=%s)", self.mode, self.brain.name, self.backend.mode)

    @property
    def mode(self) -> str:
        return "agent" if self.agent else "dialogs"

    def _build_agent(self, llm):
        if llm is None:
            if self.settings.llm_mode == "offline" or self.brain.name != "claude":
                return None          # no Claude credentials: the dialog engine runs the calls
            try:
                from app.agent.engine import build_llm
                llm = build_llm(self.settings)
            except Exception as exc:  # noqa: BLE001
                log.warning("LangGraph agent unavailable (%s); using the dialog engine", exc)
                return None
        from app.agent.engine import AgentEngine
        return AgentEngine(llm, self.backend, self.settings, fallback_engine=self.engine)

    def _engine_for(self, session: Session):
        if self.agent and not session.agent.get("disabled"):
            return self.agent
        return self.engine

    def start_call(self, caller: str = "", dialed: str = "", channel: str = "web", session_id: str | None = None,
                   lob: str | None = None, office_mode: str | None = None) -> tuple[Session, Turn]:
        session = Session(channel=channel, caller=caller, dialed=dialed)
        if office_mode in ("open", "closed", "auto"):
            session.vars["_office_mode"] = office_mode
        if session_id:
            session.id = session_id
        if lob and not dialed:
            line = self.settings.lob(lob)
            session.dialed = line.dids[0] if line and line.dids else ""
        self.sessions.put(session)
        turn = (self.agent or self.engine).start(session)
        self._after(session, turn)
        return session, turn

    def reply(self, session: Session, text: str | None, event: str = "input") -> Turn:
        with self._lock:  # one turn at a time per process keeps session state consistent
            turn = self._engine_for(session).handle(session, text, event)
        self._after(session, turn)
        return turn

    def end_call(self, session: Session, reason: str = "caller_hangup", background: bool = False) -> None:
        if session.status != "ended":
            session.status = "ended"
            session.end_reason = reason
        self._finalize(session, background)

    def _after(self, session: Session, turn: Turn) -> None:
        # The voice channel finalizes in CallSession.end(), after the caller heard the last words.
        if turn.action in ("hangup", "transfer") and session.channel != "voice":
            self._finalize(session, background=session.channel == "web")

    def _finalize(self, session: Session, background: bool) -> None:
        with self._lock:
            if session.summary is not None or session.vars.get("_finalizing"):
                return
            session.vars["_finalizing"] = True
        if background:
            threading.Thread(target=finalize, args=(session, self.brain, self.backend, self.settings), daemon=True).start()
        else:
            finalize(session, self.brain, self.backend, self.settings)
