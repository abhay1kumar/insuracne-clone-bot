"""End-to-end call scenarios against the offline brain and fake data."""
from __future__ import annotations

MARIA = ("march fourteenth nineteen sixty two", "six oh six oh one", "one two three four", "Maria Delgado")
JAMES = ("July 6th 1955", "73301", "2345", "James Whitaker")
LINDA = ("January first nineteen seventy", "30301", "3456", "Linda Okafor")
ROBERT = ("September 22 1948", "94105", "4567", "Robert Chen")
PATRICIA = ("May 30th 1959", "10001", "5678", "Patricia Novak")
THOMAS = ("November 11 1966", "02108", "6789", "Thomas Brennan")
ANGELA = ("February 18 1975", "85001", "7890", "Angela Rossi")
SAMUEL = ("December 3rd 1968", "33101", "4321", "Samuel Ortiz")


def test_greeting_uses_line_brand(make_call):
    assert "Northwind Life Virtual Assistant" in make_call().turn.text
    assert "Bluepeak Insurance Virtual Assistant" in make_call(lob="bpi").turn.text


def test_active_policy_flow(make_call, backend):
    c = make_call()
    out = c.say("what's the status of my policy")
    assert "verify your information" in out and "date of birth" in out
    out = c.authenticate(*MARIA)
    assert "I found your account" in out and "active" in out.lower(), c.dump()
    out = c.say("how much is my premium")
    assert "Eighty Four Dollars and Fifty Cents" in out, c.dump()
    out = c.say("no that's all")
    assert "anything else" in out.lower(), c.dump()
    c.say("no")
    assert c.session.path[-1] == "Feedback"
    out = c.say("five, it was great")
    assert c.turn.action == "hangup" and "Thank you for calling Northwind Life" in out
    assert c.session.vars["feedBack"]["rating"] == 5
    assert backend.summaries and backend.summaries[0]["normalizedCallData"]["authenticated"] is True


def test_terminated_policy_with_nsf_reason(make_call):
    c = make_call()
    c.say("I need my policy details")
    out = c.authenticate(*JAMES)
    assert "terminated" in out.lower(), c.dump()
    policy = c.session.vars["UpdatedpolicyData"]
    assert policy["not_sufficient_funds_reason"] == "Payment Failed: Insufficient Funds"


def test_multi_policy_transfers_without_question(make_call):
    c = make_call()
    c.say("policy information please")
    c.authenticate(*LINDA)
    assert c.turn.action == "transfer", c.dump()
    assert "more than one policy" in c.turn.text
    assert c.turn.transfer_to == "+12025550151"


def test_group_policy_transfers(make_call):
    c = make_call()
    c.say("tell me about my policy")
    c.authenticate(*ROBERT)
    assert c.turn.action == "transfer" and "group policy" in c.turn.text, c.dump()


def test_suspended_policy_offers_rebuttal(make_call):
    c = make_call()
    c.say("policy details")
    out = c.authenticate(*THOMAS)
    assert "Would you like me to transfer you?" in out, c.dump()
    out = c.say("no thanks")
    assert "anything else" in out.lower(), c.dump()


def test_claim_status_multiple_claims(make_call):
    c = make_call()
    c.say("I want to check my claim status")
    out = c.authenticate(*MARIA)
    assert "2 claims" in out or "two claims" in out.lower(), c.dump()
    out = c.say("the one from january")
    assert "claim" in out.lower(), c.dump()


def test_claims_on_life_policy_transfer(make_call):
    c = make_call()
    c.say("claim status")
    out = c.authenticate(*PATRICIA)
    assert "Would you like me to transfer you?" in out, c.dump()
    c.say("yes")
    assert c.turn.action == "transfer"


def test_no_claims_message(make_call):
    c = make_call()
    c.say("where is my claim")
    out = c.authenticate(*ANGELA)
    assert "If you recently submitted a claim" in out, c.dump()
    assert "anything else" in out.lower()


def test_second_line_of_business_claims(make_call):
    c = make_call(lob="bpi")
    c.say("status of my claims")
    out = c.authenticate(*SAMUEL)
    assert "I found your account" in out and "claim" in out.lower(), c.dump()


def test_company_code_filters_other_line(make_call):
    """Samuel only exists on the Bluepeak line, so the Northwind line can't find him."""
    c = make_call()
    c.say("claim status")
    c.say(SAMUEL[0]); c.say(SAMUEL[1])
    out = c.say(SAMUEL[2])
    assert "having trouble finding you" in out, c.dump()


def test_account_not_found_then_retry_limit(make_call):
    c = make_call()
    c.say("my policy")
    c.say("June 5 1950")
    c.say("12345")
    out = c.say("9999")
    assert "having trouble finding you" in out and "June 5th 1950" in out
    out = c.say("no")
    assert "date of birth" in out, c.dump()
    c.say("June 5 1950"); c.say("12345"); c.say("9999")
    out = c.say("no")
    assert c.session.vars["lob"] == "unauth", c.dump()
    assert "Would you like me to transfer you?" in out
    c.say("yes")
    assert c.turn.action == "transfer" and c.turn.transfer_to == "+12025550154"


def test_dob_retry_limit(make_call):
    c = make_call()
    c.say("policy")
    out = c.say("banana")
    assert "try that again" in out
    c.say("i forgot the year")
    out = c.say("purple")
    assert c.session.vars["agentTransferReason"] == "Authentication - Multiple DOB Attempts", c.dump()
    assert "transfer" in out.lower()


def test_name_mismatch_confirm_and_restart(make_call):
    c = make_call()
    c.say("policy")
    out = c.authenticate(*MARIA[:3], "Bob Smith")
    assert "your name is spelled as" in out, c.dump()
    out = c.say("no")
    assert "spell your first and last name" in out
    out = c.say("M A R I A D E L G A D O")
    assert "I found your account" in out, c.dump()


def test_duplicate_profiles_transfer(make_call):
    c = make_call()
    c.say("policy")
    c.say("August 8 1980"); c.say("48201")
    out = c.say("1111")
    assert c.session.vars["TRANSFER_REASON_CODE"] == "MULTI_USER_PROFILE", c.dump()
    assert "Would you like me to transfer you?" in out


def test_faq_answered_then_follow_up(make_call):
    c = make_call()
    out = c.say("how do I change my beneficiary")
    assert "beneficiary" in out.lower() and "anything else" in out.lower(), c.dump()
    assert c.session.vars.get("faqTrigger") is True


def test_payment_faq_confirm(make_call):
    c = make_call()
    out = c.say("how can I make a payment")
    assert "Would you like me to do that?" in out, c.dump()
    c.say("yes")
    assert c.turn.action == "transfer"


def test_payment_generic(make_call):
    c = make_call()
    out = c.say("I want to pay my bill")
    assert "switch to payments" in out, c.dump()


def test_cancel_goes_to_conservation(make_call):
    c = make_call()
    c.say("I want to cancel my policy")
    assert c.turn.action == "transfer" and c.turn.transfer_to == "+12025550153", c.dump()
    assert "cancelling your policy" in c.turn.text


def test_provider_goes_to_provider_queue(make_call):
    c = make_call()
    c.say("I'm calling from a doctor's office about a patient")
    assert c.turn.action == "transfer" and c.turn.transfer_to == "+12025550150", c.dump()


def test_agent_request_anytime(make_call, backend):
    c = make_call()
    c.say("policy")
    out = c.say("let me talk to a live representative")
    assert c.turn.action == "transfer" and "live representative" in out, c.dump()
    assert backend.summaries[0]["callWasTransferred"] is True


def test_office_closed_hangs_up(make_call, monkeypatch):
    c = make_call()
    import dataclasses
    monkeypatch.setattr(c.bot.engine, "settings", dataclasses.replace(c.bot.settings, office_hours_mode="closed"))
    out = c.say("representative")
    assert c.turn.action == "hangup" and "customer portal" in out, c.dump()


def test_call_center_closed_status(make_call, backend):
    backend.status = {"status": "closed", "agents_available": False}
    c = make_call()
    c.say("agent please")
    assert c.turn.action == "hangup", c.dump()


def test_no_agents_callback(make_call, backend):
    backend.status = {"status": "open", "agents_available": False}
    c = make_call()
    c.say("representative")
    assert "call you back" in c.turn.text, c.dump()
    out = c.say("yes")
    assert "Press 1" in out
    out = c.say("1")
    assert c.turn.action == "hangup" and backend.callbacks == ["+12025550199"], c.dump()


def test_no_agents_sms_deflection(make_call, backend):
    backend.status = {"status": "open", "agents_available": False}
    c = make_call()
    c.say("representative")
    c.say("no")
    out = c.say("yes")
    assert "mobile phone number" in out
    out = c.say("two zero two five five five zero one nine eight")
    assert "press 1 to confirm" in out.lower(), c.dump()
    c.say("1")
    assert c.turn.action == "hangup" and backend.sms and backend.sms[0][0] == "2025550198"


def test_repeat_and_hold(make_call):
    c = make_call()
    c.say("policy")
    asked = c.turn.text
    out = c.say("can you repeat that")
    assert "date of birth" in out
    out = c.say("hold on a second")
    assert "let me know once you are ready" in out
    out = c.say("okay I'm ready")
    assert "date of birth" in out, c.dump()
    assert asked


def test_timeouts_escalate(make_call):
    c = make_call()
    out = c.silence()
    assert "policy or claims" in out
    c.silence()
    out = c.silence()
    assert "transfer" in out.lower(), c.dump()


def test_unrecognized_three_times_failover(make_call):
    c = make_call()
    out = c.say("blah blah")
    assert "policy details, billing information, or claim status" in out
    c.say("hmm qwerty")
    out = c.say("zzz")
    assert c.session.vars["TRANSFER_REASON_CODE"] == "unidentified_intent", c.dump()
    assert "Would you like me to transfer you?" in out


def test_multi_intent_queue(make_call):
    c = make_call()
    c.say("I want my policy details and my claim status")
    out = c.authenticate(*MARIA)
    assert "active" in out.lower(), c.dump()
    out = c.say("no that's all")
    assert "claim" in out.lower(), c.dump()


def test_goodbye_goes_to_feedback(make_call):
    c = make_call()
    out = c.say("no")
    assert "rate your experience" in out.lower()
    c.silence()
    assert c.turn.action == "hangup"


def test_transcript_is_redacted(make_call, backend):
    c = make_call()
    c.say("my email is jane@example.com and phone 202-555-0100")
    c.bot.end_call(c.session)
    t = backend.summaries[0]["transcript"]
    assert "jane@example.com" not in t and "[EMAIL]" in t
