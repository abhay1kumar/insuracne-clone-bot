"""Per-turn latency.

The number the caller feels is `voice_to_voice_ms`: from when they stop talking to when
the bot's voice starts. It is the sum of stages:

    caller stops -> endpoint wait -> STT -> bot (dialog engine + LLM) -> TTS first byte -> audio out

Report p50 and p95, never only the average: one slow LLM call ruins a call.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass
class TurnMetrics:
    turn: int
    endpoint_wait_ms: int = 0
    stt_ms: int = 0
    agent_ms: int = 0
    tts_first_byte_ms: int = 0
    voice_to_voice_ms: int = 0
    audio_in_s: float = 0.0
    tts_chars: int = 0
    dialog: str = ""                # which dialog answered (Authentication, Policy, ...)
    interrupted: bool = False       # caller talked over the reply
    carried_over: bool = False      # caller kept talking mid-processing; both parts were merged

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class CallMeter:
    turns: list[TurnMetrics] = field(default_factory=list)

    def latency_summary(self) -> dict:
        v = sorted(t.voice_to_voice_ms for t in self.turns if t.voice_to_voice_ms)
        if not v:
            return {"turns": 0}
        return {"turns": len(v), "p50_ms": percentile(v, 50), "p95_ms": percentile(v, 95), "max_ms": v[-1]}


def percentile(sorted_values: list[int], p: float) -> int:
    """Nearest-rank percentile."""
    if not sorted_values:
        return 0
    k = max(0, min(len(sorted_values) - 1, math.ceil(p / 100 * len(sorted_values)) - 1))
    return sorted_values[k]
