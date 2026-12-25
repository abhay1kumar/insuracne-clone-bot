"""Voice settings. Only the Deepgram key comes from the environment; the rest are tuned constants."""
from __future__ import annotations

import os
from dataclasses import dataclass

from app import config as _base  # noqa: F401  (loads .env)


@dataclass(frozen=True)
class VoiceSettings:
    deepgram_key: str = os.getenv("DEEPGRAM_API_KEY", "").strip()
    stt_model: str = "nova-3"
    stt_language: str = "en-US"
    tts_model: str = "aura-2-thalia-en"

    end_silence_ms: int = 700   # silence that ends the caller's turn (IVR callers pause while reading numbers)
    barge_in: bool = True       # caller may talk over the bot
    barge_in_ms: int = 500      # pitched speech before the bot checks for words; breaths and "mm-hmm" stay below
    max_call_s: float = 900.0
