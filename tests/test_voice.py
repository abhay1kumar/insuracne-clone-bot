"""Voice channel tests. Offline: synthetic audio (a tone = speech, low noise = silence),
fake STT/TTS, the real dialog engine, no network."""
from __future__ import annotations

import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.voice import audio
from app.voice.metrics import percentile
from app.voice.providers import FakeSTT, FakeTTS, NoSTT
from app.voice.session import CallSession, SessionConfig, has_words, split_sentences
from app.voice.vad import Endpointer, periodicity

RNG = np.random.default_rng(7)


def tone(ms: int, amp: int = 8000) -> bytes:
    n = 16000 * ms // 1000
    return (amp * np.sin(2 * np.pi * 220 * np.arange(n) / 16000)).astype("<i2").tobytes()


def quiet(ms: int, amp: int = 30) -> bytes:
    return RNG.normal(0, amp, 16000 * ms // 1000).astype("<i2").tobytes()


def breath(ms: int, amp: int = 4000) -> bytes:
    """Loud hiss with no pitch: what a breath or sigh near the mic looks like."""
    n = 16000 * ms // 1000
    hiss = np.convolve(RNG.normal(0, amp, n + 40), np.ones(12) / 12, "same")[:n]   # breath is mostly low hiss
    return hiss.astype("<i2").tobytes()


def frames(pcm: bytes):
    fb = audio.frame_bytes()
    for i in range(0, len(pcm) - fb + 1, fb):
        yield audio.to_array(pcm[i:i + fb])


# ---- VAD / endpointing ------------------------------------------------------------------
def run_vad(pcm: bytes, ep: Endpointer | None = None):
    ep = ep or Endpointer()
    return [e for f in frames(pcm) for e in ep.process(f)], ep


def test_frame_size():
    assert audio.frame_bytes() == 640            # 20 ms at 16 kHz, 2 bytes per sample


def test_vad_detects_utterance_and_endpoints_after_silence():
    events, ep = run_vad(quiet(500) + tone(400) + quiet(800))
    assert events == ["speech_start", "speech_end"]
    assert 0.9 < audio.duration_s(ep.pop_utterance()) < 1.4   # pre-roll + speech + the silence that ended it


def test_vad_ignores_silence_clicks_and_short_bursts():
    assert run_vad(quiet(1000))[0] == []
    assert run_vad(quiet(300) + tone(80) + quiet(900))[0] == []                  # click
    assert run_vad(quiet(300) + tone(200) + quiet(900))[0] == ["speech_start"]   # too short to be a turn


def test_vad_adapts_to_loud_background_noise():
    noisy = RNG.normal(0, 1500, 16000 * 2).astype("<i2").tobytes()
    events, ep = run_vad(noisy)
    assert "speech_end" not in events
    events, _ = run_vad(tone(400, amp=20000) + RNG.normal(0, 1500, 16000).astype("<i2").tobytes(), ep)
    assert events == ["speech_start", "speech_end"]


def test_pitch_check_separates_voice_from_breath():
    assert periodicity(audio.to_array(tone(40))) > 0.9
    noise = [periodicity(audio.to_array(breath(40))) for _ in range(50)]
    assert max(noise) < 0.5


def test_breath_never_builds_up_barge_in_speech():
    ep = Endpointer()
    run_vad(quiet(500), ep)
    best = 0
    for f in frames(breath(2000)):
        ep.process(f)
        best = max(best, ep.pitched_run_ms)
    assert best < 200                         # loud, but never the pitched speech barge-in needs
    run_vad(quiet(300), ep)
    run_vad(tone(600), ep)
    assert ep.pitched_run_ms >= 500


def test_has_words_ignores_fillers():
    assert has_words("stop") and has_words("yes") and has_words("um I need a claim")
    assert not has_words("") and not has_words("um") and not has_words("Hmm, mm-hmm.")


def test_split_sentences_and_percentile():
    assert split_sentences("Thank you. Now, please say your ZIP code.") == ["Thank you.", "Now, please say your ZIP code."]
    assert percentile([100, 200, 300, 400], 50) == 200


# ---- call session driving the real dialog engine ---------------------------------------------
class Harness:
    def __init__(self, bot, stt, tts=None, **cfg):
        self.events: list[dict] = []
        self.audio: list[bytes] = []

        async def send_event(e):
            self.events.append(e)

        async def send_audio(b):
            self.audio.append(b)

        conf = SessionConfig(**{"tick_s": 0.02, "browser_ms_per_char": 0.5, **cfg})
        self.s = CallSession(bot=bot, stt=stt, tts=tts, send_event=send_event, send_audio=send_audio, cfg=conf)

    def types(self):
        return [e["type"] for e in self.events]

    def replies(self):
        return [e["text"] for e in self.events if e["type"] == "reply"]

    async def until(self, pred, timeout=5.0):
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while not pred():
            if loop.time() > end:
                raise AssertionError(f"timeout; events so far: {self.types()}")
            await asyncio.sleep(0.01)

    async def begin(self):
        await self.s.start()
        await self.s.feed_audio(quiet(300))      # line noise while the greeting plays: VAD learns the floor
        await self.until(lambda: self.s.state == "listening")

    async def speak(self, ms=400):
        await self.s.feed_audio(tone(ms) + quiet(800))

    async def answered(self, n):
        await self.until(lambda: len(self.replies()) >= n and self.s.state in ("listening", "ended"))


@pytest.fixture
def bot(backend):
    from app.bot import VoiceBot
    from app.config import get_settings
    get_settings.cache_clear()
    return VoiceBot(backend=backend)


def run(coro):
    asyncio.run(coro)


def test_greeting_then_spoken_turn_goes_through_stt_and_dialog(bot):
    async def go():
        h = Harness(bot, FakeSTT(["what's my policy status"], delay_s=0.03), FakeTTS(ms_per_char=0.2))
        await h.begin()
        assert "Northwind Life Virtual Assistant" in h.replies()[0]
        await h.speak()
        await h.answered(2)
        assert "date of birth" in h.replies()[1]
        m = next(e for e in h.events if e["type"] == "turn_metrics" and e["turn"] == 1)
        assert m["stt_ms"] >= 10 and m["endpoint_wait_ms"] == 700 and m["dialog"] == "authentication"
        assert m["voice_to_voice_ms"] >= m["endpoint_wait_ms"] + m["stt_ms"]
        listen = [e for e in h.events if e["type"] == "listen"][-1]
        assert listen["max_digits"] == 8           # the keypad knows a date of birth is 8 digits
        await h.s.end("caller_hangup")
    run(go())


def test_full_spoken_authentication(bot):
    async def go():
        script = ["what's my premium", "march fourteenth nineteen sixty two", "six oh six oh one",
                  "one two three four", "Maria Delgado"]
        h = Harness(bot, FakeSTT(script), FakeTTS(ms_per_char=0.2))
        await h.begin()
        for i in range(len(script)):
            await h.speak()
            await h.answered(i + 2)
        assert "I found your account" in h.replies()[-1] and "Eighty Four Dollars" in h.replies()[-1]
        await h.s.end("caller_hangup")
    run(go())


def test_keypad_digits_answer_zip(bot):
    async def go():
        h = Harness(bot, NoSTT())
        await h.begin()
        await h.s.feed_text("policy details")
        await h.answered(2)
        await h.s.feed_text("03141962")              # keypad date of birth
        await h.answered(3)
        await h.s.feed_text("60601")
        await h.answered(4)
        assert "Social Security" in h.replies()[-1]
        await h.s.end("caller_hangup")
    run(go())


def test_browser_mode_says_text_for_the_browser_to_speak(bot):
    async def go():
        h = Harness(bot, NoSTT(), tts=None)
        await h.begin()
        hello = next(e for e in h.events if e["type"] == "hello")
        assert hello["stt"] == "none" and hello["tts"] == "browser"
        assert any(e["type"] == "say" for e in h.events) and not h.audio
        await h.speak()                               # speech is detected but the browser sends the words
        await h.until(lambda: "utterance" in h.types())
        await h.s.end("caller_hangup")
    run(go())


def test_barge_in_while_speaking_flushes_audio(bot):
    async def go():
        # STT runs twice: the barge-in check ("did they say a word?"), then the whole utterance
        h = Harness(bot, FakeSTT(["policy", "policy details"]), FakeTTS(ms_per_char=40))
        await h.s.start()
        await h.s.feed_audio(quiet(300))
        await h.until(lambda: h.s.state == "speaking")
        await h.s.feed_audio(tone(700))              # caller talks over the long greeting
        await h.until(lambda: "clear" in h.types())
        assert next(e for e in h.events if e["type"] == "barge_in")["during"] == "speaking"
        await h.s.feed_audio(quiet(800))
        await h.until(lambda: any("date of birth" in r for r in h.replies()))
        await h.s.end("caller_hangup")
    run(go())


def test_backchannel_does_not_interrupt(bot):
    async def go():
        h = Harness(bot, FakeSTT([]), FakeTTS(ms_per_char=40))
        await h.s.start()
        await h.s.feed_audio(quiet(300))
        await h.until(lambda: h.s.state == "speaking")
        await h.s.feed_audio(tone(160) + quiet(800))   # "mm-hmm" while the bot talks
        assert "clear" not in h.types() and h.s.state == "speaking"
        await h.s.end("caller_hangup")
    run(go())


def test_breathing_does_not_interrupt(bot):
    async def go():
        stt = FakeSTT(["should not be called"])
        h = Harness(bot, stt, FakeTTS(ms_per_char=40))
        await h.s.start()
        await h.s.feed_audio(quiet(300))
        await h.until(lambda: h.s.state == "speaking")
        await h.s.feed_audio(breath(1500) + quiet(300) + breath(1500))   # two long breaths
        await asyncio.sleep(0.05)
        assert "clear" not in h.types() and "barge_in" not in h.types() and h.s.state == "speaking"
        assert stt._script == ["should not be called"]          # not even sent to STT
        await h.s.end("caller_hangup")
    run(go())


def test_voice_without_real_words_does_not_interrupt(bot):
    async def go():
        h = Harness(bot, FakeSTT(lambda pcm: "um"), FakeTTS(ms_per_char=40))
        await h.s.start()
        await h.s.feed_audio(quiet(300))
        await h.until(lambda: h.s.state == "speaking")
        await h.s.feed_audio(tone(700))              # a long "ummm" over the bot
        await h.until(lambda: any(e.get("reason") == "no_words" for e in h.events))
        assert "clear" not in h.types() and h.s.state == "speaking"
        await h.s.end("caller_hangup")
    run(go())


def test_browser_mode_interrupts_on_words_only_with_a_voice_on_the_mic(bot):
    async def go():
        h = Harness(bot, NoSTT(), tts=None, browser_ms_per_char=40)
        await h.s.start()
        await h.s.feed_audio(quiet(300))
        await h.until(lambda: h.s.state == "speaking")
        await h.s.feed_audio(tone(700))              # a voice, but no words from the browser yet
        assert "clear" not in h.types()
        await h.s.feed_interim("hmm")                # filler: ignored
        assert "clear" not in h.types()
        await h.s.feed_interim("I need")             # real words + a voice on the mic: interrupt
        assert "clear" in h.types() and h.s.state == "listening"
        await h.s.end("caller_hangup")
    run(go())


def test_browser_mode_ignores_words_with_no_voice_on_the_mic(bot):
    async def go():
        h = Harness(bot, NoSTT(), tts=None, browser_ms_per_char=40)
        await h.s.start()
        await h.s.feed_audio(quiet(300) + breath(1000))   # only breathing on the mic
        await h.until(lambda: h.s.state == "speaking")
        await h.s.feed_interim("hello there")             # e.g. the recogniser heard the bot's echo
        assert "clear" not in h.types()
        assert any(e.get("reason") == "no_voice_on_mic" for e in h.events)
        await h.s.end("caller_hangup")
    run(go())


def test_carry_over_merges_a_paused_answer(bot):
    """Caller pauses mid-answer ("march fourteenth ... nineteen sixty two"); we start transcribing;
    they continue. The audio of both parts is merged and answers the SAME question."""
    async def go():
        def stt(pcm: bytes) -> str:          # long (merged) audio -> the whole answer
            return "march fourteenth nineteen sixty two" if audio.duration_s(pcm) > 2.0 else "policy details"

        h = Harness(bot, FakeSTT(stt, delay_s=0.3), FakeTTS(ms_per_char=0.2))
        await h.begin()
        await h.speak()
        await h.answered(2)                          # bot asked for the date of birth
        await h.speak()                              # first half -> STT is slow (thinking)...
        await h.until(lambda: h.s.state == "thinking")
        await h.s.feed_audio(tone(700))              # ...caller continues: barge-in during thinking
        assert any(e["type"] == "barge_in" and e["during"] == "thinking" for e in h.events)
        await h.s.feed_audio(quiet(800))
        await h.until(lambda: any(e["type"] == "turn_metrics" and e["carried_over"] for e in h.events))
        assert any("zip code" in r for r in h.replies())
        merged = [e for e in h.events if e["type"] == "turn_metrics" and e["carried_over"]]
        assert merged and merged[0]["dialog"] == "authentication"
        assert h.s.call.vars.get("dob_counter", 0) == 0          # no failed attempt was counted
        await h.s.end("caller_hangup")
    run(go())


def test_rollback_when_cancelled_inside_the_dialog_engine(bot):
    """A barge-in that lands while the engine runs must not leave the dialog moved on."""
    async def go():
        h = Harness(bot, NoSTT())
        await h.begin()
        await h.s.feed_text("policy details")
        await h.answered(2)
        before = h.s.call.stack[-1]["wait"]
        task = asyncio.create_task(h.s._agent("not a date", "input"))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert h.s.call.stack[-1]["wait"] == before and h.s.call.vars.get("dob_counter", 0) == 0
        await h.s.end("caller_hangup")
    run(go())


def test_silence_reprompts_from_the_dialog(bot, monkeypatch):
    async def go():
        h = Harness(bot, NoSTT())
        await h.begin()
        h.s._listen.timeout = 0.1                    # pretend the prompt's no-input timer is short
        await h.until(lambda: len(h.replies()) >= 2)
        assert "policy or claims" in h.replies()[1]   # the Welcome dialog's own no-input prompt
        await h.s.end("caller_hangup")
    run(go())


def test_transfer_ends_call_and_posts_summary(bot, backend):
    async def go():
        h = Harness(bot, NoSTT())
        await h.begin()
        await h.s.feed_text("representative")
        await h.until(lambda: "hangup" in h.types())
        t = next(e for e in h.events if e["type"] == "transfer")
        assert t["to"] == "+12025550151"
        assert h.types()[-1] == "hangup" and backend.summaries
        assert backend.summaries[0]["callWasTransferred"] is True
        assert next(e for e in h.events if e["type"] == "summary")["text"]
    run(go())


def test_websocket_call(backend):
    from app.bot import VoiceBot
    from app.main import app
    from app.voice.api import build_runtime
    app.state.bot = VoiceBot(backend=backend)
    import dataclasses
    rt = build_runtime()
    rt.session_cfg = dataclasses.replace(rt.session_cfg, browser_ms_per_char=0.5)   # don't wait for real speech
    app.state.voice = rt
    with TestClient(app) as c, c.websocket_connect("/voice/call?lob=bpi&office=open") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["brand"] == "Bluepeak Insurance"
        ws.send_bytes(quiet(200))                    # mic audio is accepted
        ws.send_json({"type": "text", "text": "I want to cancel my policy"})
        seen = []
        while True:
            e = ws.receive_json()
            seen.append(e)
            if e["type"] == "hangup":
                break
        assert any(e["type"] == "transfer" and e["to"] == "+12025550153" for e in seen)
        assert any(e["type"] == "say" and "cancelling" in e["text"] for e in seen)
