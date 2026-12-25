"""LangGraph agent tests with a scripted fake chat model: the real graph, tools and rules, no API calls."""
from __future__ import annotations

import json

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

MARIA = {"date_of_birth": "1962-03-14", "zip_code": "60601", "ssn_last4": "1234", "full_name": "Maria Delgado"}
LINDA = {"date_of_birth": "1970-01-01", "zip_code": "30301", "ssn_last4": "3456", "full_name": "Linda Okafor"}
WRONG = {"date_of_birth": "1950-06-05", "zip_code": "12345", "ssn_last4": "9999", "full_name": "Bob Smith"}


class ScriptedChat(BaseChatModel):
    """Returns the next scripted reply each time the graph calls the model."""
    script: list = []
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        reply = self.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


_ids = iter(range(10_000))


def call(name: str, say: str = "", **args) -> AIMessage:
    return AIMessage(content=say, tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}"}])


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


@pytest.fixture
def make_bot(backend):
    from app.bot import VoiceBot
    from app.config import get_settings
    get_settings.cache_clear()

    def _make(*script):
        llm = ScriptedChat(script=list(script), seen=[])
        return VoiceBot(backend=backend, llm=llm), llm

    return _make


def start(bot, lob=None, office=None):
    return bot.start_call(caller="+12025550199", channel="test", lob=lob, office_mode=office)


def tool_results(session) -> list[dict]:
    return [json.loads(m.content) for m in session.agent["messages"] if isinstance(m, ToolMessage)]


def test_agent_mode_is_used_when_a_model_is_given(make_bot):
    bot, _ = make_bot()
    assert bot.mode == "agent"
    session, turn = start(bot)
    assert "Northwind Life" in turn.text and turn.action == "listen"


def test_offline_without_credentials(backend):
    from app.bot import VoiceBot
    assert VoiceBot(backend=backend).mode == "dialogs"       # tests run with LLM_MODE=offline


def test_no_account_data_before_verification(make_bot):
    bot, llm = make_bot(call("get_policy"), say("First I need to verify you. What's your date of birth?"))
    session, _ = start(bot)
    turn = bot.reply(session, "what's my premium")
    assert tool_results(session)[0]["status"] == "not_verified"
    assert "date of birth" in turn.text and session.vars.get("userAuth") is not True
    assert turn.listen.max_digits == 8                       # keypad knows a date of birth is 8 digits


def test_verify_then_answer_from_the_policy(make_bot):
    bot, llm = make_bot(call("verify_caller", **MARIA), call("get_policy"),
                        say("Thanks Maria, you're verified. Your premium is eighty four dollars and fifty cents a month."))
    session, _ = start(bot)
    turn = bot.reply(session, "Maria Delgado, March 14 1962, 60601, 1234")
    results = tool_results(session)
    assert results[0] == {"status": "verified", "first_name": "Maria"}
    assert results[1]["policy"]["premium_Amount"] == "Eighty Four Dollars and Fifty Cents"
    assert session.vars["userAuth"] is True and "eighty four dollars" in turn.text
    assert {"Authentication", "Policy"} <= set(session.path)
    system = llm.seen[0][0].content
    assert "Northwind Life" in system and "Never give any account information" in system


def test_bad_format_does_not_use_an_attempt(make_bot):
    bot, _ = make_bot(call("verify_caller", **{**MARIA, "zip_code": "606"}), say("Could you repeat your ZIP code?"))
    session, _ = start(bot)
    bot.reply(session, "my zip is six oh six")
    assert tool_results(session)[0] == {"status": "invalid_format", "fields": ["zip_code"]}
    assert session.vars.get("agent_auth_attempts", 0) == 0


def test_three_failed_verifications_lock_and_route_to_unauthenticated(make_bot):
    bot, _ = make_bot(*[x for _ in range(3) for x in (call("verify_caller", **WRONG), say("Let's try again."))],
                      call("verify_caller", **MARIA), say("I can transfer you."),
                      call("transfer_to_agent", reason="verification failed", department="customer_service"))
    session, _ = start(bot)
    for _ in range(3):
        bot.reply(session, "details")
    statuses = [r["status"] for r in tool_results(session)]
    assert statuses == ["not_found", "not_found", "locked"]
    assert tool_results(session)[0]["heard"]["date_of_birth"] == "June 5th 1950"
    bot.reply(session, "it's Maria Delgado, the right details this time")
    assert tool_results(session)[-1]["status"] == "locked"   # even correct details are refused now
    turn = bot.reply(session, "ok transfer me")
    assert turn.action == "transfer" and turn.transfer_to == "+12025550154"   # unauthenticated queue


def test_multi_policy_must_transfer(make_bot):
    bot, _ = make_bot(call("verify_caller", **LINDA), call("get_policy"),
                      say("I see more than one policy. Would you like a representative?"))
    session, _ = start(bot)
    bot.reply(session, "Linda Okafor, January 1 1970, 30301, 3456")
    assert tool_results(session)[1]["status"] == "must_transfer"
    assert "policy" not in tool_results(session)[1]


def test_claims_are_speech_ready(make_bot):
    bot, _ = make_bot(call("verify_caller", **MARIA), call("get_claims"), say("You have two claims."))
    session, _ = start(bot)
    bot.reply(session, "claims please")
    claims = tool_results(session)[1]
    assert claims["count"] == 2 and claims["claims"][0]["servicE_DATE_START"].startswith("January")
    assert all(not k.startswith("_") for c in claims["claims"] for k in c)


def test_faq_lookup(make_bot):
    bot, _ = make_bot(call("search_faq", question="how do I change my beneficiary"), say("You can do that online."))
    session, _ = start(bot)
    bot.reply(session, "how do I change my beneficiary")
    r = tool_results(session)[0]
    assert r["status"] == "ok" and "beneficiary" in r["answer"].lower() and session.vars["faqTrigger"]


def test_transfer_stops_the_loop_and_uses_the_right_queue(make_bot, backend):
    bot, llm = make_bot(call("transfer_to_agent", say="Of course.", reason="cancel request", department="cancellations"))
    session, _ = start(bot)
    turn = bot.reply(session, "I want to cancel my policy")
    assert turn.action == "transfer" and turn.transfer_to == "+12025550153"
    assert turn.text == "Of course. Please hold while I transfer you."
    assert len(llm.seen) == 1                                  # no extra model call after the transfer
    assert backend.summaries and backend.summaries[0]["callWasTransferred"] is True


def test_transfer_when_closed_ends_with_portal_message(make_bot):
    bot, _ = make_bot(call("transfer_to_agent", reason="caller asked", department="customer_service"))
    session, _ = start(bot, office="closed")
    turn = bot.reply(session, "representative")
    assert turn.action == "hangup" and "customer portal" in turn.text


def test_end_call_records_rating(make_bot, backend):
    bot, _ = make_bot(call("end_call", rating=5, feedback="very helpful"))
    session, _ = start(bot)
    turn = bot.reply(session, "five, very helpful, bye")
    assert turn.action == "hangup" and "Thank you for calling Northwind Life" in turn.text
    assert session.vars["feedBack"]["rating"] == 5 and backend.summaries


def test_llm_failure_falls_back_to_dialog_engine(make_bot):
    bot, _ = make_bot(RuntimeError("API down"))
    session, _ = start(bot)
    turn = bot.reply(session, "claim status")
    assert session.agent["disabled"] and "date of birth" in turn.text      # offline Authentication took over
    turn = bot.reply(session, "march 14 1962")
    assert "zip code" in turn.text


def test_silence_reprompts_then_hangs_up(make_bot):
    bot, _ = make_bot()
    session, _ = start(bot)
    t1 = bot.reply(session, None, event="timeout")
    assert t1.text.startswith("Sorry, I didn't hear anything.") and "How can I help" in t1.text
    bot.reply(session, None, event="timeout")
    t3 = bot.reply(session, None, event="timeout")
    assert t3.action == "hangup"


def test_build_llm_request(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    from langchain_core.messages import HumanMessage
    from app.agent.engine import build_llm
    from app.agent.tools import TOOLS
    from app.config import get_settings
    get_settings.cache_clear()
    llm = build_llm(get_settings())
    payload = llm._get_request_payload([HumanMessage("hi")], tools=llm.bind_tools(TOOLS).kwargs["tools"])
    assert payload["model"] == "claude-opus-5-6" and payload["output_config"] == {"effort": "low"}
    assert payload["fallbacks"] == "default" and payload["betas"] == ["server-side-fallback-2026-07-01"]
    assert "tool_choice" not in payload and {t["name"] for t in payload["tools"]} == {t.name for t in TOOLS}


def test_voice_call_runs_on_the_agent(make_bot):
    import asyncio
    from app.voice.providers import NoSTT
    from app.voice.session import CallSession, SessionConfig

    bot, _ = make_bot(say("Sure. What's your date of birth?"))
    events = []

    async def go():
        async def send(e):
            events.append(e)

        async def audio(b):
            pass

        s = CallSession(bot=bot, stt=NoSTT(), tts=None, send_event=send, send_audio=audio,
                        cfg=SessionConfig(tick_s=0.02, browser_ms_per_char=0.2))
        await s.start()
        await s.feed_text("what's my premium")
        for _ in range(300):
            if sum(e["type"] == "reply" for e in events) >= 2:
                break
            await asyncio.sleep(0.01)
        await s.end("caller_hangup")

    asyncio.run(go())
    hello = next(e for e in events if e["type"] == "hello")
    replies = [e["text"] for e in events if e["type"] == "reply"]
    assert hello["mode"] == "agent" and replies[-1] == "Sure. What's your date of birth?"
    assert [e for e in events if e["type"] == "listen"][-1]["max_digits"] == 8
