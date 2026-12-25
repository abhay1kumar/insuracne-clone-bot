"""Voice activity detection (VAD) and endpointing.

Two different questions:
1. VAD: "is this 20 ms frame speech?" -> energy above an adaptive noise floor.
2. Endpointing: "has the caller finished their turn?" -> `end_silence_ms` of silence after real speech.

The noise floor is the quietest frame in the last 1.5 s ("minimum statistics"), so the
detector keeps working when someone calls from a car or a noisy room.

Barge-in needs a stricter test than endpointing, because a false alarm cuts the bot off
mid-sentence. Loudness alone can't tell a voice from a breath, a sigh or a fan: all are
"energy above the floor". A voice has a pitch (the vocal cords vibrate 80-400 times a second),
so its frames repeat themselves; breath and noise are hiss and don't. `pitched_run_ms` counts
only frames that are loud enough *and* have a pitch, and the call session uses it for barge-in.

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
    # barge-in only (see module docstring)
    barge_margin_db: float = 18.0   # louder than endpointing needs: the bot's own echo and breaths stay below
    pitch_min_hz: int = 80
    pitch_max_hz: int = 400
    periodicity: float = 0.5        # see periodicity(): hiss scores ~0.1-0.4, a voice 0.6-1.0


def periodicity(samples: np.ndarray, min_hz: int = 80, max_hz: int = 400, rate: int = 16_000,
                cut_hz: int = 75) -> float:
    """How strongly audio repeats at a voice pitch: about 0.1-0.4 for hiss, 0.6-1.0 for a voice.

    Autocorrelation over the lags of an 80-400 Hz pitch, computed with an FFT. Frequencies
    under `cut_hz` are removed first, so rumble (breath "wind" on the mic, hum) doesn't look
    periodic. The best lag must be a real peak, not the shortest lag, which is where smooth
    non-voice sounds score highest. Use about 40 ms of audio: one 20 ms frame is too noisy.
    """
    x = samples.astype(np.float64)
    x -= x.mean()
    n = x.size
    lo, hi = rate // max_hz, min(rate // min_hz, n * 2 // 3)
    if hi <= lo + 1:
        return 0.0
    m = 2 * n
    power = np.abs(np.fft.rfft(x, m)) ** 2
    power[: int(cut_hz * m / rate) + 1] = 0.0
    ac = np.fft.irfft(power, m)[:n]
    if ac[0] <= 0:
        return 0.0
    lags = np.arange(lo, hi + 1)
    r = ac[lags] / ac[0] * n / (n - lags)        # unbiased: longer lags overlap fewer samples
    k = int(np.argmax(r))
    return 0.0 if k == 0 else float(min(r[k], 1.0))


class Endpointer:
    """Feed 20 ms PCM16 frames; get "speech_start" / "speech_end" events.
    After "speech_end", `pop_utterance()` returns the caller's audio for STT."""

    def __init__(self, cfg: VADConfig | None = None):
        self.cfg = cfg or VADConfig()
        self.noise_db = -70.0
        self._recent_db: deque[float] = deque(maxlen=max(1, self.cfg.noise_window_ms // self.cfg.frame_ms))
        self.in_speech = False
        self.voiced_run_ms = 0
        self.pitched_run_ms = 0         # loud, pitched speech in this burst (barge-in uses it)
        self.last_db = -100.0
        self._prev = np.zeros(0, dtype=np.int16)   # last frame, so the pitch check sees 40 ms
        self._silence_run_ms = 0
        self._speech_ms = 0
        self._utterance: list[np.ndarray] = []
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.cfg.pre_roll_ms // self.cfg.frame_ms))
        self._ready: list[np.ndarray] | None = None

    def is_voiced(self, frame: np.ndarray) -> bool:
        db = rms_dbfs(frame)
        self.last_db = db
        self._recent_db.append(db)
        self.noise_db = min(self._recent_db)
        return db > max(self.noise_db + self.cfg.margin_db, self.cfg.min_speech_db)

    def process(self, frame: np.ndarray) -> list[str]:
        c = self.cfg
        voiced = self.is_voiced(frame)
        self.voiced_run_ms = self.voiced_run_ms + c.frame_ms if voiced else 0
        window = np.concatenate((self._prev, frame))
        self._prev = frame
        if not voiced:
            self.pitched_run_ms = 0            # a gap ends the burst
        elif (self.last_db > self.noise_db + c.barge_margin_db
              and periodicity(window, c.pitch_min_hz, c.pitch_max_hz) >= c.periodicity):
            self.pitched_run_ms += c.frame_ms
        else:
            # loud but no pitch: a breath, or an "s"/"f" inside a word. Count it down, so a long
            # breath with a few lucky frames never adds up, while real speech (mostly vowels) still does.
            self.pitched_run_ms = max(0, self.pitched_run_ms - c.frame_ms)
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

    def current_audio(self) -> bytes:
        """The caller's audio so far in the burst that is still going (for a barge-in check)."""
        frames = self._utterance if self.in_speech else list(self._pre_roll)
        return b"".join(f.astype("<i2").tobytes() for f in frames)

    def pop_utterance(self) -> bytes:
        frames, self._ready = self._ready or [], None
        return b"".join(f.astype("<i2").tobytes() for f in frames)
