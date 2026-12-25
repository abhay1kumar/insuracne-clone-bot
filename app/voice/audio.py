"""Audio basics.

- PCM16: each sample is a signed 16-bit integer, little-endian, mono.
- The whole pipeline runs at 16 kHz, the rate most speech-to-text models expect.
- Frame: 20 ms of audio = 320 samples = 640 bytes. The browser sends one frame per message.
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
FRAME_MS = 20
BYTES_PER_SAMPLE = 2


def frame_bytes(rate: int = SAMPLE_RATE, ms: int = FRAME_MS) -> int:
    return rate * ms // 1000 * BYTES_PER_SAMPLE


def duration_s(pcm16: bytes, rate: int = SAMPLE_RATE) -> float:
    return len(pcm16) / BYTES_PER_SAMPLE / rate


def to_array(pcm16: bytes) -> np.ndarray:
    return np.frombuffer(pcm16, dtype="<i2")


def rms_dbfs(samples: np.ndarray) -> float:
    """Loudness of a frame in dB relative to full scale (0 = loudest, silence is about -90)."""
    if samples.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return 20 * np.log10(max(rms, 1e-9) / 32768.0)
