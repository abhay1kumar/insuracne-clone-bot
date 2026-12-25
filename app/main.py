"""FastAPI entry point:  python -m uvicorn app.main:app

    /                 test phone: Voice call tab (mic) and Chat tab (text)
    WS /voice/call    voice calls: mic audio in, events and audio out
    /api/call/...     text chat with the same bot
    /mock-api/...     fake insurance backend (stands in for the real APIs)
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.backend.api import router as mock_api_router
from app.bot import VoiceBot
from app.channels.web import router as chat_router
from app.config import get_settings
from app.voice.api import build_runtime
from app.voice.api import router as voice_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).resolve().parents[1] / "static"

app = FastAPI(title="Insurance Voice Bot", version="1.0.0")
app.include_router(mock_api_router)
app.include_router(chat_router)
app.include_router(voice_router)


@app.on_event("startup")
def _startup() -> None:
    if not hasattr(app.state, "bot"):
        app.state.bot = VoiceBot()
    if not hasattr(app.state, "voice"):
        app.state.voice = build_runtime()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    bot = getattr(app.state, "bot", None)
    voice = getattr(app.state, "voice", None)
    s = get_settings()
    return {"status": "ok", "mode": bot.mode if bot else None, "brain": bot.brain.name if bot else None,
            "backend": s.backend_mode,
            "stt": voice.stt.name if voice else None, "tts": (voice.tts.name if voice.tts else "browser") if voice else None,
            "lines": [{"code": l.code, "name": l.name} for l in s.lobs]}
