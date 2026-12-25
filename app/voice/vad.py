"""Voice activity detection (VAD) and endpointing.

Two different questions:
1. VAD: "is this 20 ms frame speech?" -> energy above an adaptive noise floor.
2. Endpointing: "has the caller finished their turn?" -> `end_silence_ms` of silence after real speech.

The noise floor is the quietest frame in the last 1.5 s ("minimum statistics"), so the
detector keeps working when someone calls from a car or a noisy room.

Trade-off: a shorter `end_silence_ms` feels snappier but cuts off callers who
pause while reading a policy number; a longer one feels slow. Every millisecond here is
added to the response time the caller feels.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from app.voice.audio import FRAME_MS, rms_dbfs


@dataclass(frozen=True)
class VADConfig:
    frame_ms: int = FRAME_MS
    start_ms: int = 120             # voiced audio in a row before we call it speech
    end_silence_ms: int = 700       # silence after speech that ends the turn
    min_utterance_ms: int = 250     # shorter bursts are coughs or clicks: dropped
    max_utterance_ms: int = 20_000  # force an end so one long ramble can't block the call
    pre_roll_ms: int = 200          # keep audio from just before speech starts, so the first syllable isn't cut
    margin_db: float = 12.0         # how far above the noise floor counts as speech
    min_speech_db: float = -50.0    # never treat anything quieter than this as speech
    noise_window_ms: int = 1500


class Endpointer:
    """Feed 20 ms PCM16 frames; get "speech_start" / "speech_end" events.
    After "speech_end", `pop_utterance()` returns the caller's audio for STT."""

    def __init__(self, cfg: VADConfig | None = None):
        self.cfg = cfg or VADConfig()
        self.noise_db = -70.0
        self._recent_db: deque[float] = deque(maxlen=max(1, self.cfg.noise_window_ms // self.cfg.frame_ms))
        self.in_speech = False
        self.voiced_run_ms = 0
        self._silence_run_ms = 0
        self._speech_ms = 0
        self._utterance: list[np.ndarray] = []
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.cfg.pre_roll_ms // self.cfg.frame_ms))
        self._ready: list[np.ndarray] | None = None

    def is_voiced(self, frame: np.ndarray) -> bool:
        db = rms_dbfs(frame)
        self._recent_db.append(db)
        self.noise_db = min(self._recent_db)
        return db > max(self.noise_db + self.cfg.margin_db, self.cfg.min_speech_db)

    def process(self, frame: np.ndarray) -> list[str]:
        c = self.cfg
        voiced = self.is_voiced(frame)
        self.voiced_run_ms = self.voiced_run_ms + c.frame_ms if voiced else 0
        events: list[str] = []

        if not self.in_speech:
            self._pre_roll.append(frame)
            if self.voiced_run_ms >= c.start_ms:
                self.in_speech = True
                self._utterance = list(self._pre_roll)
                self._pre_roll.clear()
                self._speech_ms = self.voiced_run_ms
                self._silence_run_ms = 0
                events.append("speech_start")
            return events

        self._utterance.append(frame)
        if voiced:
            self._speech_ms += c.frame_ms
            self._silence_run_ms = 0
        else:
            self._silence_run_ms += c.frame_ms

        too_long = len(self._utterance) * c.frame_ms >= c.max_utterance_ms
        if self._silence_run_ms >= c.end_silence_ms or too_long:
            self.in_speech = False
            if self._speech_ms >= c.min_utterance_ms:
                self._ready = self._utterance
                events.append("speech_end")
            self._utterance = []
            self._silence_run_ms = 0
        return events

    def pop_utterance(self) -> bytes:
        frames, self._ready = self._ready or [], None
        return b"".join(f.astype("<i2").tobytes() for f in frames)
