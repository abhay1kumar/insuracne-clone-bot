"""ClaudeBrain request shape and fallback behaviour, using a fake client (no network)."""
from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx

from app.llm.claude import ClaudeBrain


class FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        stop, text = reply
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(stop_reason=stop, content=content)


def brain_with(*replies):
    msgs = FakeMessages(replies)
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return ClaudeBrain(client=client), msgs


def test_request_shape_and_route():
    brain, msgs = brain_with(("end_turn", '```json\n{"fulfillment_type":"dialog","intents":["claim_status"]}\n```'))
    r = brain.route("what's up with my claim", "", "Northwind Life")
    assert r.intents == ["claim_status"]
    call = msgs.calls[0]
    assert call["model"] == "claude-opus-5-6"
    assert call["betas"] == ["server-side-fallback-2026-07-01"] and call["fallbacks"] == "default"
    assert call["output_config"] == {"effort": "low"}
    assert "thinking" not in call
    assert "Northwind Life" in call["system"] and "{brand}" not in call["system"]


def test_refusal_falls_back_to_offline():
    brain, _ = brain_with(("refusal", ""))
    assert brain.route("I want to cancel my policy").intents == ["cancel_policy"]


def test_api_error_falls_back_to_offline():
    req = httpx.Request("POST", "https://api.example/v1/messages")
    brain, _ = brain_with(anthropic.APIConnectionError(request=req))
    assert brain.route("claim status please").intents == ["claim_status"]


def test_bad_json_falls_back():
    brain, _ = brain_with(("end_turn", "sorry, not json"))
    assert brain.match_name("maria delgado", "Maria", "Delgado")["is_match"] is True


def test_invalid_intent_names_are_dropped():
    brain, _ = brain_with(("end_turn", '{"fulfillment_type":"dialog","intents":["rm_rf"]}'))
    assert brain.route("hello there").intents == []


def test_dob_offline_first_then_claude():
    brain, msgs = brain_with(("end_turn", '{"dob":"19620314","status":"valid","reasoning":"ok"}'))
    assert brain.parse_dob("march 14 1962")["dob"] == "19620314" and not msgs.calls  # offline parse was enough
    assert brain.parse_dob("the ides of march, sixty two")["dob"] == "19620314" and len(msgs.calls) == 1


def test_agent_prompt_braces_survive():
    brain, msgs = brain_with(("end_turn", '{"bot":"Your premium is Eighty Dollars.","conv_status":"ongoing",'
                                          '"user_sentiment":"neutral","strike_count":0,"transfer_reason":"","next_intent":""}'))
    turn = brain.policy_agent({"status": "Active", "premium_Amount": "Eighty Dollars"},
                              [{"role": "user", "content": "premium?"}], {}, False, "Northwind Life")
    assert turn.bot.startswith("Your premium") and '"bot"' in msgs.calls[0]["system"]
