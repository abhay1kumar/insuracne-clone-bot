"""Dialog engine: sessions, turns, a dialog stack and step handlers.

A *dialog* is a class with
step methods (``s_<step>``). A step either speaks and waits for the caller
(``ctx.ask``), jumps to another step (``ctx.goto``), runs a sub-dialog and
comes back (``ctx.call``), ends itself (``ctx.finish``), or ends the call
(``ctx.hangup`` / ``ctx.transfer``).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.utils.pii import redact

DEFAULT_INTERRUPTS = ("repeat", "hold", "agent")


@dataclass
class Listen:
    """What the channel should listen for next."""
    mode: str = "speech"          # speech | digits | any
    timeout: int = 8              # seconds of silence before a timeout event
    max_digits: int | None = None  # DTMF digits to collect (if any)
    hints: list[str] = field(default_factory=list)


@dataclass
class Turn:
    messages: list[str]
    action: str = "listen"        # listen | hangup | transfer
    transfer_to: str | None = None
    listen: Listen = field(default_factory=Listen)

    @property
    def text(self) -> str:
        return " ".join(m.strip() for m in self.messages if m and m.strip())


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    channel: str = "web"
    caller: str = ""
    dialed: str = ""
    lob: str = "na"
    started_at: float = field(default_factory=time.time)
    vars: dict[str, Any] = field(default_factory=dict)        # == BotUserSession
    stack: list[dict] = field(default_factory=list)
    pending_intents: list[tuple[str, str]] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    path: list[str] = field(default_factory=list)              # "Conversation Path"
    tags: dict[str, list[str]] = field(default_factory=dict)   # analytics tags
    last_turn_text: str = ""
    last_prompt: str = ""
    status: str = "active"         # active | ended
    end_reason: str = ""
    summary: str | None = None
    agent: dict[str, Any] = field(default_factory=dict)        # LangGraph agent state (agent mode)

    def tag(self, key: str, value: str) -> None:
        self.tags.setdefault(key, []).append(value)

    def visit(self, name: str) -> None:
        if not self.path or self.path[-1] != name:
            self.path.append(name)
        self.tag("Flow", name)

    def log(self, role: str, text: str) -> None:
        if text:
            self.transcript.append({"role": role, "text": text, "ts": round(time.time() - self.started_at, 2)})

    def redacted_transcript(self) -> str:
        return "\n".join(f"{t['role']}: {redact(t['text'])}" for t in self.transcript)


class Dialog:
    """Base class for dialogs. Subclasses define ``name`` and ``s_<step>`` methods."""
    name = "dialog"

    def run(self, ctx: "Ctx", frame: dict, step: str, text: str | None) -> None:
        handler = getattr(self, f"s_{step}", None)
        if handler is None:
            raise RuntimeError(f"{self.name}: unknown step {step!r}")
        handler(ctx, frame["data"], text)


class Ctx:
    """Per-turn execution context handed to step handlers."""

    def __init__(self, engine: "Engine", session: Session):
        self.engine = engine
        self.session = session
        self.messages: list[str] = []
        self.action = "listen"
        self.transfer_to: str | None = None
        self.listen = Listen()
        self._next: tuple[str, str | None] | None = None  # (step, text) for the top frame

    # ---- convenience -------------------------------------------------
    @property
    def brain(self):
        return self.engine.brain

    @property
    def backend(self):
        return self.engine.backend

    @property
    def settings(self):
        return self.engine.settings

    @property
    def vars(self) -> dict:
        return self.session.vars

    @property
    def brand(self) -> str:
        lob = self.settings.lob(self.session.lob)
        return lob.spoken if lob else "our company"

    @property
    def website(self) -> str:
        lob = self.settings.lob(self.session.lob)
        return lob.website_spoken if lob else self.settings.lob_a.website_spoken

    @property
    def frame(self) -> dict:
        return self.session.stack[-1]

    # ---- actions -----------------------------------------------------
    def say(self, text: str | None) -> None:
        if text and text.strip():
            self.messages.append(text.strip())

    def ask(self, step: str, prompt: str | None, *, mode: str = "speech", max_digits: int | None = None,
            timeout: int = 8, interrupts: tuple[str, ...] = DEFAULT_INTERRUPTS,
            timeout_prompt: str | None = None, hints: list[str] | None = None,
            timeout_step: str | None = None) -> None:
        self.say(prompt)
        f = self.frame
        f["wait"] = step
        f["ask"] = {"prompt": prompt or self.session.last_prompt, "mode": mode, "max_digits": max_digits,
                    "timeout": timeout, "interrupts": list(interrupts), "timeout_prompt": timeout_prompt,
                    "timeouts": 0, "hints": hints or [],
                    "timeout_step": timeout_step}
        if prompt:
            self.session.last_prompt = prompt
        self.listen = Listen(mode=mode, timeout=timeout, max_digits=max_digits, hints=hints or [])
        self._next = None

    def goto(self, step: str, text: str | None = None) -> None:
        self._next = (step, text)

    def call(self, dialog: str, then: str, **data) -> None:
        """Run ``dialog`` now; when it finishes, continue this dialog at step ``then``."""
        self.frame["then"] = then
        self.session.stack.append({"dialog": dialog, "data": dict(data), "then": None, "wait": None, "ask": None})
        self._next = ("start", None)

    def finish(self, **result) -> None:
        """End the current dialog; resume the parent (or move on when the stack is empty)."""
        self.session.stack.pop()
        if self.session.stack:
            parent = self.session.stack[-1]
            parent["data"]["_result"] = result
            self._next = (parent.pop("then", None) or "__resume__", None)
        else:
            self._next = None
            self.engine.on_root_finished(self, result)

    def start_root(self, dialog: str, **data) -> None:
        """Replace the whole stack with a new top-level dialog."""
        self.session.stack = [{"dialog": dialog, "data": dict(data), "then": None, "wait": None, "ask": None}]
        self._next = ("start", None)

    def hangup(self, text: str | None = None, reason: str = "completed") -> None:
        self.say(text)
        self.action = "hangup"
        self.session.status = "ended"
        self.session.end_reason = reason
        self._next = None

    def transfer(self, number: str, text: str | None = None) -> None:
        self.say(text)
        self.action = "transfer"
        self.transfer_to = number
        self.session.status = "ended"
        self.session.end_reason = "transferred"
        self._next = None


class Engine:
    """Drives one turn of a call. Dialogs are registered by name."""
    MAX_STEPS = 60

    def __init__(self, brain, backend, settings, dialogs: dict[str, Dialog]):
        self.brain = brain
        self.backend = backend
        self.settings = settings
        self.dialogs = dialogs

    # ---- public API --------------------------------------------------
    def start(self, session: Session) -> Turn:
        session.lob = self.settings.lob_for_number(session.dialed)
        if session.lob == "na" and session.channel in ("web", "voice", "cli", "test"):
            session.lob = self.settings.dev_default_lob  # dev/test channels default to one line
        ctx = Ctx(self, session)
        ctx.start_root("welcome")
        return self._drain(ctx)

    def handle(self, session: Session, text: str | None, event: str = "input") -> Turn:
        ctx = Ctx(self, session)
        if session.status == "ended":
            return Turn(["This call has ended."], action="hangup")
        if not session.stack:
            ctx.start_root("follow_up")
            return self._drain(ctx)
        frame = session.stack[-1]
        if event == "timeout":
            self._on_timeout(ctx, frame)
            return self._drain(ctx)

        text = (text or "").strip()
        session.log("caller", text)
        ask = frame.get("ask") or {}
        if ask.get("on_hold"):
            ask["on_hold"] = False
            from app.nlu import patterns as P
            if P.has(text, "READY") or not text:
                ctx.say("Thanks.")
                ctx.ask(frame["wait"], ask.get("prompt"), mode=ask.get("mode", "speech"),
                        max_digits=ask.get("max_digits"), interrupts=tuple(ask.get("interrupts") or ()))
                return self._drain(ctx)
        if self._interrupt(ctx, frame, text):
            return self._drain(ctx)
        ctx.goto(frame["wait"], text)
        return self._drain(ctx)

    # ---- hooks used by Ctx ------------------------------------------
    def on_root_finished(self, ctx: Ctx, result: dict) -> None:
        s = ctx.session
        if s.status == "ended":
            return
        if result.get("next_intent"):
            s.pending_intents.insert(0, (result["next_intent"], result.get("utterance", "")))
        if s.pending_intents:
            intent, utterance = s.pending_intents.pop(0)
            ctx.start_root(intent, utterance=utterance)
        else:
            ctx.start_root("follow_up")

    # ---- internals ---------------------------------------------------
    def _interrupt(self, ctx: Ctx, frame: dict, text: str) -> bool:
        from app.nlu import patterns as P
        allowed = set((frame.get("ask") or {}).get("interrupts") or ())
        if not allowed or not text:
            return False
        s = ctx.session
        if "repeat" in allowed and P.has(text, "REPEAT") and len(text.split()) <= 8:
            s.tag("Interaction", "Repeat")
            ctx.say(s.last_turn_text or s.last_prompt)
            ctx.listen = Listen(mode=frame["ask"].get("mode", "speech"), max_digits=frame["ask"].get("max_digits"))
            return True
        if "hold" in allowed and P.has(text, "HOLD") and len(text.split()) <= 10:
            s.tag("Interaction", "Hold")
            s.visit("Hold On")
            frame["ask"]["on_hold"] = True
            ctx.say("Sure, take your time. Please let me know once you are ready.")
            ctx.listen = Listen(mode="any", timeout=30, max_digits=frame["ask"].get("max_digits"))
            return True
        if "agent" in allowed and P.has(text, "AGENT"):
            ctx.vars["TRANSFER_REASON_CODE"] = "EXPLICIT_AGENT_TRANSFER"
            ctx.call("direct_agent", then="__resume__")
            return True
        return False

    def _on_timeout(self, ctx: Ctx, frame: dict) -> None:
        ask = frame.get("ask") or {}
        ask["timeouts"] = ask.get("timeouts", 0) + 1
        ctx.session.log("caller", "<no input>")
        if ask.get("timeout_step"):
            ctx.goto(ask["timeout_step"], None)
            return
        if ask["timeouts"] >= 3:
            if ctx.vars.get("_no_input_failover") or frame["dialog"] == "failover":
                ctx.hangup(f"Sorry, I'm having trouble hearing you. Thank you for calling {ctx.brand}. Goodbye.",
                           reason="no_input")
                return
            ctx.vars["_no_input_failover"] = True
            ctx.vars["agentTransferReason"] = "No Input"
            ctx.call("failover", then="__resume__")
            return
        prompt = ask.get("timeout_prompt") or f"Sorry, I didn't hear anything. {ask.get('prompt') or ''}"
        ctx.say(prompt)
        ctx.listen = Listen(mode=ask.get("mode", "speech"), timeout=ask.get("timeout", 8), max_digits=ask.get("max_digits"))

    def _drain(self, ctx: Ctx) -> Turn:
        steps = 0
        while ctx._next is not None and ctx.session.stack and ctx.action == "listen":
            steps += 1
            if steps > self.MAX_STEPS:
                raise RuntimeError("dialog loop detected")
            step, text = ctx._next
            ctx._next = None
            frame = ctx.session.stack[-1]
            if step == "__resume__":
                ask = frame.get("ask") or {}
                if frame.get("wait"):
                    ctx.ask(frame["wait"], ask.get("prompt"), mode=ask.get("mode", "speech"),
                            max_digits=ask.get("max_digits"), interrupts=tuple(ask.get("interrupts") or ()))
                else:
                    ctx.finish()
                continue
            frame["wait"] = None
            self.dialogs[frame["dialog"]].run(ctx, frame, step, text)
        turn = Turn(messages=ctx.messages, action=ctx.action, transfer_to=ctx.transfer_to, listen=ctx.listen)
        if turn.text:
            ctx.session.last_turn_text = turn.text
            ctx.session.log("bot", turn.text)
        return turn
