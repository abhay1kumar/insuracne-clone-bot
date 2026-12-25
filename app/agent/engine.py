"""AgentEngine: runs a call with the LangGraph agent. Same interface as the dialog Engine
(`start(session)` / `handle(session, text, event)` -> Turn), so voice, chat and the CLI work with either.

Fallback: if Claude fails mid-call (network, rate limit, refusal...), the call switches to the
offline dialog engine for the rest of the call. Verification carries over, because both engines
read the same session variables.
"""
from __future__ import annotations

import logging
import re
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import build_graph
from app.agent.prompts import GREETING, SYSTEM
from app.agent.tools import CallContext
from app.engine.core import Listen, Session, Turn
from app.utils import speech

log = logging.getLogger(__name__)
MAX_SILENCE = 3
RECURSION_LIMIT = 12           # caps model + tool steps in one caller turn


def build_llm(settings):
    """Claude through LangChain. Effort low for phone latency; server-side refusal fallback on."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=settings.claude_model, max_tokens=4000, effort=settings.claude_effort,
                         timeout=settings.claude_timeout, max_retries=1,
                         betas=["server-side-fallback-2026-07-01"], model_kwargs={"fallbacks": "default"})


def listen_for(text: str) -> Listen:
    """Let the keypad know how many digits the question needs."""
    t = text.lower()
    if "date of birth" in t or "birthday" in t:
        return Listen(mode="any", max_digits=8)
    if "zip" in t:
        return Listen(mode="any", max_digits=5)
    if "social security" in t or "last four" in t:
        return Listen(mode="any", max_digits=4)
    return Listen()


class AgentEngine:
    name = "agent"

    def __init__(self, llm, backend, settings, fallback_engine):
        self.graph = build_graph(llm)
        self.backend, self.settings, self.fallback = backend, settings, fallback_engine

    # ---- public API ------------------------------------------------------------------------
    def start(self, session: Session) -> Turn:
        session.lob = self.settings.lob_for_number(session.dialed)
        if session.lob == "na":
            session.lob = self.settings.dev_default_lob
        session.vars["lob"] = session.lob
        session.visit("Welcome")
        session.tag("Lob", session.lob)
        greeting = GREETING.format(brand=self._ctx(session).brand)
        session.agent = {"messages": [AIMessage(greeting)]}
        return self._turn(session, greeting)

    def handle(self, session: Session, text: str | None, event: str = "input") -> Turn:
        if session.status == "ended":
            return Turn(["This call has ended."], action="hangup")
        if event == "timeout" or not (text or "").strip():
            return self._silence(session)
        session.agent["silence"] = 0
        session.log("caller", text)
        session.vars.setdefault("firstUserInput", text)
        ctx = self._ctx(session)
        ctx.state.pop("action", None)
        try:
            result = self.graph.invoke(
                {"messages": [*session.agent["messages"], HumanMessage(text)]},
                {"configurable": {"call": ctx, "system_prompt": self._system(ctx)}, "recursion_limit": RECURSION_LIMIT})
        except Exception as exc:  # noqa: BLE001 - any LLM/tool failure: the offline engine takes over
            log.warning("agent failed (%s); switching this call to the offline dialog engine", exc)
            return self._fall_back(session, text)

        new = result["messages"][len(session.agent["messages"]) + 1:]
        session.agent["messages"] = result["messages"]
        spoken = " ".join(m.text.strip() for m in new if isinstance(m, AIMessage) and m.text.strip())
        action = ctx.state.get("action")
        if action:
            spoken = f"{spoken} {ctx.state.get('closing', '')}".strip()
            session.status = "ended"
            session.end_reason = "transferred" if action == "transfer" else "completed"
            return self._turn(session, spoken, action=action, transfer_to=ctx.state.get("transfer_to"))
        return self._turn(session, spoken or "Sorry, could you say that again?")

    # ---- helpers ---------------------------------------------------------------------------
    def _ctx(self, session: Session) -> CallContext:
        return CallContext(session, self.backend, self.settings)

    def _system(self, ctx: CallContext) -> str:
        return SYSTEM.format(brand=ctx.brand, website=ctx.website, today=speech.date_for_voice(date.today()))

    def _turn(self, session: Session, text: str, action: str = "listen", transfer_to: str | None = None) -> Turn:
        session.log("bot", text)
        session.last_turn_text = text
        if action == "listen":
            session.last_prompt = text
        return Turn([text], action=action, transfer_to=transfer_to, listen=listen_for(text))

    def _silence(self, session: Session) -> Turn:
        """No input: re-prompt twice, then end politely. No model call needed."""
        session.log("caller", "<no input>")
        n = session.agent.get("silence", 0) + 1
        session.agent["silence"] = n
        if n >= MAX_SILENCE:
            session.status, session.end_reason = "ended", "no_input"
            brand = self._ctx(session).brand
            return self._turn(session, f"I'm sorry, I can't hear you. Please call us back any time. "
                                       f"Thank you for calling {brand}.", action="hangup")
        last = session.last_prompt or "How can I help you today?"
        question = re.findall(r"[^.!?]*\?", last)
        return self._turn(session, "Sorry, I didn't hear anything. " + (question[-1].strip() if question else last))

    def _fall_back(self, session: Session, text: str) -> Turn:
        """Continue this call on the offline dialog engine, as if the caller just said `text` to the greeting."""
        session.agent["disabled"] = True
        session.stack = [{"dialog": "welcome", "data": {}, "then": None, "wait": "input",
                          "ask": {"prompt": session.last_prompt, "mode": "speech", "interrupts": [], "timeouts": 0}}]
        session.transcript.pop()   # the dialog engine logs the caller's words itself
        return self.fallback.handle(session, text)
