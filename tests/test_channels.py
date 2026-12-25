"""HTTP channels: chat REST API, mock backend API, health and page."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(backend):
    from app.bot import VoiceBot
    from app.config import get_settings
    from app.main import app
    get_settings.cache_clear()
    app.state.bot = VoiceBot(backend=backend)
    with TestClient(app) as c:
        yield c


def test_web_api_round_trip(client, backend):
    r = client.post("/api/call/start", json={"lob": "nwl", "office_mode": "closed"}).json()
    sid = r["session_id"]
    assert r["action"] == "listen" and "Northwind Life" in r["text"]
    r = client.post(f"/api/call/{sid}/say", json={"text": "agent"}).json()
    assert r["action"] == "hangup" and "customer portal" in r["text"]  # forced closed
    r = client.post(f"/api/call/{sid}/end").json()
    assert r["summary"]
    assert len(backend.summaries) == 1
    d = client.get(f"/api/call/{sid}").json()
    assert d["path"][0] == "Welcome"


def test_mock_api_requires_token(client):
    assert client.get("/mock-api/operations/hours").status_code == 401
    r = client.get("/mock-api/operations/hours", headers={"Authorization": "Bearer dev-token-change-me"})
    assert r.status_code == 200 and "queryResult" in r.json()
    r = client.post("/mock-api/members/lookup", headers={"Authorization": "Bearer dev-token-change-me"},
                    json={"dob": "19620314", "zip": "60601", "ssn4": "1234"})
    assert {m["nameID"] for m in r.json()["queryResult"]} >= {"P1001"}


def test_health_and_index(client):
    h = client.get("/health").json()
    assert h["brain"] == "offline" and h["stt"] == "none" and h["tts"] == "browser"
    assert "Insurance voice assistant" in client.get("/").text
