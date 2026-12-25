"""One voice call, as a state machine. It drives the insurance dialog engine (VoiceBot).

    idle -start()-> speaking (greeting)
                       | caller heard it
                       v
    +-------------> listening <---------------------------------+
    |                  | VAD: "speech_end" (or typed text / keypad) |
    |                  v                                         |
    |               thinking   STT -> dialog engine (+ Claude)   |
    |                  | first audio                             |
    |                  v                                         |
    |               speaking -- caller heard it -----------------+
    |                  |
    +-- barge-in ------+  the caller talks over the bot: stop, tell the browser to drop
                          queued audio ("clear"), listen. See "Barge-in" below.

    any state -> transferring (agent transfer) -> ended
    any state -> ended (bot hangs up, caller hangs up, max duration)

Barge-in (interrupting the bot) has to ignore breaths, sighs, coughs and the bot's own echo:
- Only *pitched* audio counts (a voice has a pitch, a breath is hiss: see vad.py), and it must
  last `barge_in_ms` (500 ms), so "mm-hmm" and coughs are ignored too.
- While the bot is *speaking*, that is still not enough: the audio so far goes to STT, and the
  bot stops only if it contains a real word (not "um" or "hmm"). Costs ~300 ms; a breath can
  never cut the bot off.
- Browser mode (no server STT): the browser's recogniser sends its first words ("interim"),
  and the bot stops only if the server also heard a voice on the mic at the same time.
- While the bot is *thinking*, nothing is playing, so pitched speech alone interrupts (fast).

Design notes:
- If the caller pauses mid-answer ("March fourteenth ... nineteen sixty two"), we may already
  be thinking when they continue. We cancel and merge both parts ("carry-over"). The dialog
  state is rolled back to before the cancelled turn, so the merged answer goes to the same
  question instead of the next one.
- Barge-in while the bot is *speaking* keeps the new dialog state: the caller is answering
  the prompt they interrupted, which is how IVR barge-in normally works.
- "Speaking" lasts until the caller has heard the audio (we track playback time).
- Silence is handled by the dialog engine (re-prompt, then failover after three), using the
  timeout each prompt asks for.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Awaitable, Callable

from app.engine.core import Listen, Session, Turn
from app.voice.audio import duration_s, frame_bytes, to_array
from app.voice.metrics import CallMeter, TurnMetrics
from app.voice.providers import STT, TTS, Transcript
from app.voice.vad import Endpointer, VADConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionConfig:
    allow_barge_in: bool = True
    barge_in_ms: int = 500                # pitched speech needed before barge-in is considered
    voice_seen_ms: int = 200              # browser mode: pitched speech that proves the mic heard a voice
    voice_recent_s: float = 2.0
    max_call_s: float = 900.0
    browser_ms_per_char: float = 60.0     # speaking-rate estimate when the browser does TTS
    tick_s: float = 0.25
    vad: VADConfig = dataclasses.field(default_factory=VADConfig)


class CallSession:
    def __init__(self, *, bot, stt: STT, tts: TTS | None,
                 send_event: Callable[[dict], Awaitable[None]],
                 send_audio: Callable[[bytes], Awaitable[None]],
                 cfg: SessionConfig | None = None, lob: str | None = None, office_mode: str | None = None,
                 caller: str = "+12025550199", clock: Callable[[], float] = time.monotonic):
        self.bot, self.stt, self.tts = bot, stt, tts
        self._send_event, self._send_audio = send_event, send_audio
        self.cfg = cfg or SessionConfig()
        self.lob, self.office_mode, self.caller = lob, office_mode, caller
        self.clock = clock

        self.call: Session | None = None       # the dialog engine's session
        self.state = "idle"
        self.ended = False
        self.record: dict | None = None
        self.endpointer = Endpointer(self.cfg.vad)
        self.meter = CallMeter()
        self._listen = Listen()
        self._buf = b""
        self._turn_task: asyncio.Task | None = None
        self._watchdog: asyncio.Task | None = None
        self._agent_lock = asyncio.Lock()
        self._current: TurnMetrics | None = None
        self._turn_audio = b""
        self._turn_text: str | None = None
        self._carry_audio = b""
        self._carry_text = ""
        self._playback_until = 0.0
        self._closing = False
        self._confirm_task: asyncio.Task | None = None   # "did the caller say a word?" check
        self._next_confirm_ms = self.cfg.barge_in_ms
        self._pending_pcm = b""                          # an utterance that ended during that check
        self._voice_seen_at = -1e9
        self._turn_no = 0
        self._started = self._last_activity = clock()

    # ---- public API ------------------------------------------------------------------
    async def start(self) -> None:
        self._started = self._last_activity = self.clock()
        self.call, greeting = await asyncio.to_thread(
            self.bot.start_call, caller=self.caller, channel="voice", lob=self.lob, office_mode=self.office_mode)
        brand = self.bot.settings.lob(self.call.lob)
        await self._emit({"type": "hello", "call_id": self.call.id, "brand": brand.name if brand else "",
                          "mode": getattr(self.bot, "mode", "dialogs"),
                          "stt": self.stt.name, "tts": self.tts.name if self.tts else "browser",
                          "end_silence_ms": self.cfg.vad.end_silence_ms,
                          "barge_in_ms": self.cfg.barge_in_ms if self.cfg.allow_barge_in else None})
        self._watchdog = asyncio.create_task(self._watch())
        self._turn_task = asyncio.create_task(self._deliver(greeting, None, self.clock()))

    async def feed_audio(self, pcm16: bytes) -> None:
        if self.ended:
            return
        self._buf += pcm16
        fb = frame_bytes()
        while len(self._buf) >= fb and not self.ended:
            frame, self._buf = self._buf[:fb], self._buf[fb:]
            await self._on_frame(frame)

    async def feed_text(self, text: str) -> None:
        """Typed text, browser speech recognition or keypad digits. Skips VAD and STT."""
        if self.ended or not text.strip():
            return
        if self._bot_busy():
            if not self.cfg.allow_barge_in:
                await self._emit({"type": "ignored", "reason": "bot_speaking"})
                return
            await self._barge_in()
        self._last_activity = self.clock()
        self._turn_task = asyncio.create_task(self._run_turn(b"", self.clock(), typed=text.strip()))

    async def feed_interim(self, text: str) -> None:
        """Browser mode: the recogniser's first words while the caller is still talking.
        Interrupts the bot only if they are real words and the mic really heard a voice."""
        if self.ended or not (self.cfg.allow_barge_in and self._bot_busy()) or not has_words(text):
            return
        if self.clock() - self._voice_seen_at > self.cfg.voice_recent_s:
            await self._emit({"type": "ignored", "reason": "no_voice_on_mic"})
            return
        await self._barge_in()

    async def end(self, reason: str) -> None:
        if self.ended:
            return
        self.ended = True
        me = asyncio.current_task()
        for t in (self._turn_task, self._watchdog, self._confirm_task):
            if t and t is not me and not t.done():
                t.cancel()
        summary = None
        if self.call:
            # Posts the call summary to the backend (uses Claude when available).
            await asyncio.to_thread(self.bot.end_call, self.call, reason)
            summary = self.call.summary
        secs = self.clock() - self._started
        self.record = {"call_id": self.call.id if self.call else "", "end_reason": reason,
                       "duration_s": round(secs, 2), "latency": self.meter.latency_summary(),
                       "turns": [t.as_dict() for t in self.meter.turns],
                       "path": self.call.path if self.call else [], "summary": summary}
        await self._set_state("ended")
        await self._emit({"type": "metrics", "latency": self.record["latency"]})
        await self._emit({"type": "summary", "text": summary, "path": self.record["path"]})
        await self._emit({"type": "hangup", "reason": reason})

    # ---- audio path -------------------------------------------------------------------
    def _bot_busy(self) -> bool:
        return self.state in ("thinking", "speaking") and not self._closing

    async def _on_frame(self, frame: bytes) -> None:
        events = self.endpointer.process(to_array(frame))
        now = self.clock()
        if "speech_start" in events:
            self._last_activity = now
        run = self.endpointer.pitched_run_ms
        if run == 0:
            self._next_confirm_ms = self.cfg.barge_in_ms
        elif run >= self.cfg.voice_seen_ms:
            self._voice_seen_at = now
        if self.cfg.allow_barge_in and self._bot_busy() and run >= self.cfg.barge_in_ms:
            if self.state == "thinking":
                await self._barge_in()          # nothing is playing: pitched speech is enough
            elif self.stt.name != "none" and not self._confirming() and run >= self._next_confirm_ms:
                # speaking: interrupt only if STT finds a real word (checked again every barge_in_ms)
                self._next_confirm_ms = run + self.cfg.barge_in_ms
                self._confirm_task = asyncio.create_task(self._confirm_barge(self.endpointer.current_audio()))
            # browser mode while speaking: wait for the browser's words (feed_interim)
        if "speech_end" in events:
            pcm = self.endpointer.pop_utterance()
            if self._bot_busy() or self._closing or self.state in ("transferring", "ended"):
                if self._bot_busy():
                    if self._confirming():
                        self._pending_pcm = pcm     # keep it: the check may still decide to interrupt
                    else:
                        await self._emit({"type": "ignored", "reason": "bot_speaking",
                                          "seconds": round(duration_s(pcm), 2)})
                return
            self._last_activity = now
            self._turn_task = asyncio.create_task(self._run_turn(pcm, now))

    def _confirming(self) -> bool:
        return self._confirm_task is not None and not self._confirm_task.done()

    async def _confirm_barge(self, pcm: bytes) -> None:
        """The caller has been talking over the bot for barge_in_ms. Interrupt only if STT hears a word."""
        try:
            tr = await self.stt.transcribe(pcm)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("STT failed during the barge-in check")
            tr = Transcript("")
        words = has_words(tr.text)
        pending, self._pending_pcm = self._pending_pcm, b""
        if self._bot_busy():
            if not words:
                await self._emit({"type": "ignored", "reason": "no_words", "seconds": round(duration_s(pcm), 2)})
                return
            await self._barge_in()
        if pending and words and self.state == "listening" and not self._closing:
            # the caller finished speaking while we were checking: answer what they said
            self._last_activity = self.clock()
            self._turn_task = asyncio.create_task(self._run_turn(pending, self.clock()))

    async def _barge_in(self) -> None:
        was = self.state
        task = self._turn_task
        if task and not task.done():
            task.cancel()
            if was != "thinking":
                # Speaking stops at once. A thinking turn may be inside the dialog engine; it rolls the
                # dialog back when the engine returns, and the next turn waits for that (_agent_lock).
                with suppress(asyncio.CancelledError):
                    await task
        self._playback_until = 0.0
        await self._emit({"type": "clear"})
        m = self._current
        if was == "thinking":
            if self._turn_text:
                self._carry_text = self._turn_text
            else:
                self._carry_audio = self._turn_audio
        elif m is not None and m.turn and m not in self.meter.turns:
            m.interrupted = True
            self.meter.turns.append(m)
        self._current = None
        await self._emit({"type": "barge_in", "during": was})
        await self._set_state("listening")

    # ---- one turn ---------------------------------------------------------------------
    async def _run_turn(self, pcm: bytes, t_end: float, typed: str | None = None, event: str = "input") -> None:
        self._turn_no += 1
        m = TurnMetrics(turn=self._turn_no)
        self._current = m
        await self._set_state("thinking")
        text: str | None = None
        t_last_voice = t_end

        if event == "input":
            if typed is not None:
                text = typed
            else:
                m.endpoint_wait_ms = self.cfg.vad.end_silence_ms
                t_last_voice = t_end - self.cfg.vad.end_silence_ms / 1000
                if self._carry_audio:
                    pcm, self._carry_audio, m.carried_over = self._carry_audio + pcm, b"", True
                self._turn_audio, self._turn_text = pcm, None
                m.audio_in_s = round(duration_s(pcm), 2)
                t0 = self.clock()
                try:
                    tr = await self.stt.transcribe(pcm)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("STT failed")
                    tr = Transcript("")
                m.stt_ms = _ms(self.clock() - t0)
                text = tr.text
            if self._carry_text:
                text, self._carry_text, m.carried_over = f"{self._carry_text} {text}".strip(), "", True
            text = (text or "").strip()
            self._turn_text = text or None
            if not text:
                if self.stt.name == "none" and typed is None:
                    # Browser mode: the browser's recogniser sends the words as text separately.
                    await self._emit({"type": "utterance", "seconds": m.audio_in_s})
                    await self._set_state("listening")
                    return
                await self._speak("Sorry, I didn't catch that. Could you say it again?", None, self.clock())
                return
            await self._emit({"type": "transcript", "role": "caller", "text": text})

        t1 = self.clock()
        turn = await self._agent(text, event)
        m.agent_ms = _ms(self.clock() - t1)
        m.dialog = self._dialog_name()
        await self._deliver(turn, m, t_last_voice)

    async def _agent(self, text: str | None, event: str) -> Turn:
        """Run one dialog-engine turn in a thread. If the turn is cancelled (barge-in while
        thinking), wait for the engine and restore the dialog state from before the turn."""
        async with self._agent_lock:
            snapshot = copy.deepcopy(self.call)
            job = asyncio.ensure_future(asyncio.to_thread(self.bot.reply, self.call, text, event))
            try:
                return await asyncio.shield(job)
            except asyncio.CancelledError:
                with suppress(Exception):
                    await job
                for f in dataclasses.fields(Session):
                    setattr(self.call, f.name, getattr(snapshot, f.name))
                raise

    async def _deliver(self, turn: Turn, m: TurnMetrics | None, t_ref: float) -> None:
        """Speak the bot's turn, then listen, transfer or hang up as the dialog asked."""
        if turn.action != "listen":
            self._closing = True
        if turn.text:
            await self._emit({"type": "reply", "text": turn.text, "dialog": self._dialog_name()})
        if turn.action == "listen":
            # Sent before speaking: the caller may answer (or use the keypad) while the bot still talks.
            self._listen = turn.listen
            await self._emit({"type": "listen", "mode": turn.listen.mode, "max_digits": turn.listen.max_digits,
                              "timeout_s": turn.listen.timeout})
        await self._speak(turn.text, m, t_ref)
        if m is not None:
            if m not in self.meter.turns:
                self.meter.turns.append(m)
            await self._emit({"type": "turn_metrics", **m.as_dict()})
        self._current = None
        if turn.action == "transfer":
            await self._set_state("transferring")
            await self._emit({"type": "transfer", "to": turn.transfer_to})
            await self.end("transferred")
        elif turn.action == "hangup":
            await self.end(self.call.end_reason or "bot_hangup")

    def _dialog_name(self) -> str:
        """The dialog now in charge (e.g. claim_status), for the transcript and latency table."""
        if self.call and self.call.stack:
            return self.call.stack[-1]["dialog"]
        return self.call.path[-1] if self.call and self.call.path else ""

    async def _speak(self, text: str, m: TurnMetrics | None, t_ref: float) -> None:
        m = m or TurnMetrics(turn=0)
        await self._set_state("speaking")
        first = True
        for sentence in split_sentences(text):
            m.tts_chars += len(sentence)
            if self.tts is None:          # the browser speaks it; we estimate how long that takes
                await self._emit({"type": "say", "text": sentence})
                if first:
                    m.voice_to_voice_ms, first = _ms(self.clock() - t_ref), False
                self._extend_playback(len(sentence) * self.cfg.browser_ms_per_char / 1000)
                continue
            t0 = self.clock()
            async for chunk in self.tts.stream(sentence):
                if first:
                    m.tts_first_byte_ms = _ms(self.clock() - t0)
                    m.voice_to_voice_ms, first = _ms(self.clock() - t_ref), False
                await self._send_audio(chunk)
                self._extend_playback(duration_s(chunk, self.tts.sample_rate))
        wait = self._playback_until - self.clock()
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_activity = self.clock()
        if not self._closing:
            await self._set_state("listening")

    # ---- watchdog: silence and max duration --------------------------------------------
    async def _watch(self) -> None:
        while not self.ended:
            await asyncio.sleep(self.cfg.tick_s)
            if self._closing or self.ended:
                continue
            now = self.clock()
            if now - self._started > self.cfg.max_call_s:
                if self._turn_task and not self._turn_task.done():
                    self._turn_task.cancel()
                    await self._emit({"type": "clear"})
                self._closing = True
                await self._speak("We've reached the time limit for this call. Thank you for calling. Goodbye.",
                                  None, now)
                await self.end("max_duration")
                return
            if (self.state == "listening" and not self.endpointer.in_speech
                    and now - self._last_activity > self._listen.timeout):
                # The dialog engine owns the no-input policy: re-prompt, then failover after three.
                self._last_activity = now
                self._turn_task = asyncio.create_task(self._run_turn(b"", now, event="timeout"))

    # ---- helpers ------------------------------------------------------------------------
    def _extend_playback(self, seconds: float) -> None:
        self._playback_until = max(self._playback_until, self.clock()) + seconds

    async def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            await self._emit({"type": "state", "state": state})

    async def _emit(self, event: dict) -> None:
        try:
            await self._send_event(event)
        except Exception:                 # the caller may already have hung up
            log.debug("could not send %s", event.get("type"))


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Speak one sentence at a time, so sentence 1 plays while sentence 2 is synthesised."""
    return [s for s in _SENTENCE_END.split(text or "") if s.strip()]


FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "ahh", "oh", "hm", "hmm", "mm", "mmm", "mhm",
           "huh", "uhhuh", "uh-huh", "mm-hmm"}


def has_words(text: str | None) -> bool:
    """True if the text has a real word, not just "um", "hmm" or noise the recogniser guessed at."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())
    return any(w not in FILLERS for w in words)


def _ms(seconds: float) -> int:
    return int(round(seconds * 1000))
