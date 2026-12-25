"""Voice route.

WS /voice/call?lob=nwl&office=open
    browser -> server: binary PCM16 16 kHz frames (mic)
                       {"type": "text", "text": "..."}   (browser speech recognition or typing)
                       {"type": "interim", "text": "..."}  (first words while the caller talks: barge-in)
                       {"type": "dtmf", "digits": "60601"}  (keypad)
                       {"type": "hangup"}
    server -> browser: JSON events (hello, state, say, reply, transcript, clear, listen, ...)
                       binary PCM16 audio when server TTS (Deepgram) is on
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.voice.config import VoiceSettings
from app.voice.providers import STT, TTS, DeepgramSTT, DeepgramTTS, NoSTT
from app.voice.session import CallSession, SessionConfig
from app.voice.vad import VADConfig

log = logging.getLogger(__name__)
router = APIRouter(tags=["voice"])


@dataclass
class VoiceRuntime:
    """Swappable at runtime (tests replace stt/tts with fakes)."""
    stt: STT
    tts: TTS | None
    session_cfg: SessionConfig


def build_runtime(vs: VoiceSettings | None = None) -> VoiceRuntime:
    vs = vs or VoiceSettings()
    stt: STT = DeepgramSTT(vs.deepgram_key, vs.stt_model, vs.stt_language) if vs.deepgram_key else NoSTT()
    tts: TTS | None = DeepgramTTS(vs.deepgram_key, vs.tts_model) if vs.deepgram_key else None
    cfg = SessionConfig(allow_barge_in=vs.barge_in, barge_in_ms=vs.barge_in_ms, max_call_s=vs.max_call_s,
                        vad=VADConfig(end_silence_ms=vs.end_silence_ms))
    return VoiceRuntime(stt, tts, cfg)


@router.websocket("/voice/call")
async def voice_call(ws: WebSocket, lob: str | None = None, office: str | None = None):
    await ws.accept()
    rt: VoiceRuntime = ws.app.state.voice

    async def send_event(e: dict) -> None:
        await ws.send_json(e)
        if e["type"] == "hangup":
            asyncio.create_task(_close(ws))

    session = CallSession(bot=ws.app.state.bot, stt=rt.stt, tts=rt.tts, send_event=send_event,
                          send_audio=ws.send_bytes, cfg=rt.session_cfg, lob=lob, office_mode=office)
    await session.start()
    try:
        while not session.ended:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.feed_audio(msg["bytes"])
            elif msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "text":
                    await session.feed_text(str(data.get("text", ""))[:500])
                elif data.get("type") == "interim":
                    await session.feed_interim(str(data.get("text", ""))[:200])
                elif data.get("type") == "dtmf":
                    await session.feed_text("".join(ch for ch in str(data.get("digits", "")) if ch.isdigit())[:16])
                elif data.get("type") == "hangup":
                    break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await session.end("caller_hangup")


async def _close(ws: WebSocket) -> None:
    await asyncio.sleep(0.05)       # let the last events flush first
    try:
        await ws.close()
    except RuntimeError:
        pass
