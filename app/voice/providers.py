"""Speech-to-text (STT) and text-to-speech (TTS) behind two small interfaces.

The call session only knows `STT.transcribe()` and `TTS.stream()`, so swapping Deepgram
for another vendor (or a self-hosted Whisper) means writing one class here.

Without a DEEPGRAM_API_KEY the browser does both jobs: its speech recognition sends text,
and its built-in voice reads the replies. VAD, endpointing and barge-in still run on the
server from the real microphone audio.

The STT here is utterance-level: our endpointer decides the caller has finished, then the
whole utterance goes to STT in one request. Simple and testable; streaming STT would save
roughly 150-400 ms per turn.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Protocol

import httpx
import numpy as np

from app.voice.audio import FRAME_MS, SAMPLE_RATE, duration_s, frame_bytes


@dataclass
class Transcript:
    text: str
    confidence: float | None = None


class STT(Protocol):
    name: str

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> Transcript: ...


class TTS(Protocol):
    name: str
    sample_rate: int

    def stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield PCM16 mono audio as soon as it is produced."""
        ...


# ---- offline providers (browser mode, tests) -------------------------------------------
class NoSTT:
    """Server does not transcribe; the browser's speech recognition sends text instead."""
    name = "none"

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> Transcript:
        return Transcript("")


class FakeSTT:
    """Returns scripted transcripts in order. `delay_s` simulates provider latency."""
    name = "fake"

    def __init__(self, transcripts: list[str] | Callable[[bytes], str], delay_s: float = 0.0):
        self._script = transcripts
        self.delay_s = delay_s

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> Transcript:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if callable(self._script):
            return Transcript(self._script(pcm16), 1.0)
        return Transcript(self._script.pop(0) if self._script else "", 1.0)


class FakeTTS:
    """A quiet tone, `ms_per_char` long per character, in 20 ms frames."""
    name = "fake"

    def __init__(self, ms_per_char: float = 2.0, sample_rate: int = SAMPLE_RATE):
        self.ms_per_char, self.sample_rate = ms_per_char, sample_rate
        self.spoken: list[str] = []

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        self.spoken.append(text)
        frames = max(1, int(len(text) * self.ms_per_char / FRAME_MS))
        n = self.sample_rate * FRAME_MS // 1000
        tone = (800 * np.sin(2 * np.pi * 440 * np.arange(n) / self.sample_rate)).astype("<i2").tobytes()
        for _ in range(frames):
            yield tone
            await asyncio.sleep(0)       # let barge-in cancel us between frames


# ---- Deepgram (cloud, optional) ------------------------------------------------------------
class DeepgramSTT:
    """Pre-recorded endpoint with a raw PCM16 body."""
    name = "deepgram"

    def __init__(self, api_key: str, model: str = "nova-3", language: str = "en-US", timeout_s: float = 8.0):
        self.model, self.language = model, language
        self._client = httpx.AsyncClient(base_url="https://api.deepgram.com", timeout=timeout_s,
                                         headers={"Authorization": f"Token {api_key}"})

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> Transcript:
        if duration_s(pcm16, sample_rate) < 0.1:
            return Transcript("")
        params = {"model": self.model, "language": self.language, "encoding": "linear16",
                  "sample_rate": sample_rate, "channels": 1, "smart_format": "true",
                  # IVR answers are numbers, dates and names: keep digits as digits
                  "numerals": "true"}
        r = await self._client.post("/v1/listen", params=params, content=pcm16,
                                    headers={"Content-Type": "application/octet-stream"})
        r.raise_for_status()
        alt = r.json()["results"]["channels"][0]["alternatives"][0]
        return Transcript(alt.get("transcript", "").strip(), alt.get("confidence"))


class DeepgramTTS:
    """Aura TTS streamed as raw PCM16, so playback starts on the first chunk."""
    name = "deepgram"

    def __init__(self, api_key: str, model: str = "aura-2-thalia-en", sample_rate: int = SAMPLE_RATE,
                 timeout_s: float = 8.0):
        self.model, self.sample_rate = model, sample_rate
        self._client = httpx.AsyncClient(base_url="https://api.deepgram.com", timeout=timeout_s,
                                         headers={"Authorization": f"Token {api_key}"})

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        params = {"model": self.model, "encoding": "linear16", "sample_rate": self.sample_rate, "container": "none"}
        carry = b""
        async with self._client.stream("POST", "/v1/speak", params=params, json={"text": text}) as r:
            r.raise_for_status()
            async for chunk in r.aiter_bytes():
                data = carry + chunk
                cut = len(data) // frame_bytes(self.sample_rate) * frame_bytes(self.sample_rate)
                carry = data[cut:]          # keep whole 20 ms frames
                if cut:
                    yield data[:cut]
        if len(carry) >= 2:
            yield carry[: len(carry) // 2 * 2]
