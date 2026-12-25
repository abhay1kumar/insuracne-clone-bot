"""Tools the agent can call. The business rules live HERE, in code, not in the prompt:

- No account data before the caller is verified (every data tool checks it).
- Verification: at most 3 failed attempts, then only a transfer is possible.
- Policies the bot must not discuss (several policies, group/accident, suspended...) and life-policy
  claims come back as `must_transfer`, the same as in the dialog engine.
- A transfer checks call-center status, the Wednesday closure and business hours. When closed,
  the call ends with the portal message instead.

Each tool gets the call it belongs to through LangChain's injected `config` (never from the model).
Results are JSON strings, already formatted for speech (dates and amounts in words).
"""
from __future__ import annotations

import json
import re
from datetime import date
from types import SimpleNamespace
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.dialogs.common import (VALID_POLICY_STATUSES, clean_claims, clean_policy, ensure_member_data,
                                is_special_risk)
from app.dialogs.policy_claims import NO_CLAIM_MSG
from app.dialogs.transfers import transfer_queue
from app.nlu import faq as faq_kb
from app.utils import hours, speech
from app.utils.names import match_name

MAX_AUTH_ATTEMPTS = 3


class CallContext:
    """What the tools need for one call: the session plus the bot's backend and settings."""

    def __init__(self, session, backend, settings):
        self.session, self.backend, self.settings = session, backend, settings

    @property
    def vars(self) -> dict:
        return self.session.vars

    @property
    def state(self) -> dict:
        return self.session.agent

    @property
    def lob(self):
        return self.settings.lob(self.session.lob)

    @property
    def brand(self) -> str:
        return self.lob.name if self.lob else "our company"

    @property
    def website(self) -> str:
        return self.lob.website_spoken if self.lob else self.settings.lob_a.website_spoken

    @property
    def verified(self) -> bool:
        return self.vars.get("userAuth") is True

    def end(self, action: str, closing: str = "", transfer_to: str | None = None) -> None:
        self.state.update(action=action, closing=closing, transfer_to=transfer_to)


def _ctx(config: RunnableConfig) -> CallContext:
    return config["configurable"]["call"]


def _out(**data) -> str:
    return json.dumps(data)


def _not_verified() -> str:
    return _out(status="not_verified", instruction="Verify the caller with verify_caller first.")


def _parse_dob(text: str) -> str | None:
    m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*", text or "")
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])).strftime("%Y%m%d")
        except ValueError:
            return None
    result = speech.parse_dob(text or "")
    return result["dob"] if result.get("status") == "valid" else None


# ---- verification -----------------------------------------------------------------------
@tool
def verify_caller(date_of_birth: str, zip_code: str, ssn_last4: str, full_name: str, config: RunnableConfig) -> str:
    """Verify the caller's identity. Call it once you have all four details from the caller.

    Args:
        date_of_birth: the caller's date of birth as YYYY-MM-DD.
        zip_code: the five-digit ZIP code, digits only.
        ssn_last4: the last four digits of the Social Security number, digits only.
        full_name: the first and last name exactly as the caller said or spelled it.
    """
    ctx = _ctx(config)
    v = ctx.vars
    if ctx.verified:
        return _out(status="verified", first_name=v["auth_profile"]["firstName"])
    attempts = v.get("agent_auth_attempts", 0)
    if attempts >= MAX_AUTH_ATTEMPTS:
        return _out(status="locked", must_transfer=True, instruction="Too many attempts. Offer a transfer.")

    ctx.session.visit("Authentication")
    dob = _parse_dob(date_of_birth)
    zip5, ssn4 = speech.extract_digits(zip_code), speech.extract_digits(ssn_last4)
    problems = [f for f, ok in (("date_of_birth", dob), ("zip_code", len(zip5) == 5), ("ssn_last4", len(ssn4) == 4))
                if not ok]
    if problems:  # format problems don't use up an attempt: ask again for just those fields
        return _out(status="invalid_format", fields=problems)

    company = ctx.lob.company_code if ctx.lob else ctx.settings.lob_a.company_code
    users = [u for u in ctx.backend.lookup_members(dob, zip5, ssn4) if str(u.get("companY_CODE", "")).strip() == company]
    if len(users) > 1:
        v.update(auth_profile="multi", TRANSFER_REASON_CODE="MULTI_USER_PROFILE",
                 agentTransferReason="Authentication - Multi User Profile")
        ctx.session.tag("AuthStep", "Multiple Profiles")
        return _out(status="multiple_profiles", must_transfer=True)

    if len(users) == 1:
        user = users[0]
        match = match_name(full_name, user["firstName"], user["lastName"])
        if match["is_match"]:
            v.update(userAuth=True, auth_profile=user, userCompanyCode=user.get("companY_CODE", ""), match=match)
            ctx.session.tag("AuthStep", "Authenticated")
            return _out(status="verified", first_name=user["firstName"])
        reason = "name_mismatch"
    else:
        reason = "not_found"

    attempts += 1
    v["agent_auth_attempts"] = attempts
    ctx.session.tag("AuthStep", reason)
    if attempts >= MAX_AUTH_ATTEMPTS:
        v["lob_before_unauth"], v["lob"] = ctx.session.lob, "unauth"   # route to the unauthenticated queue
        v["agentTransferReason"] = "Authentication - Retry Limit Reached"
        return _out(status="locked", must_transfer=True)
    heard = {"date_of_birth": speech.date_readable(dob), "zip_code": speech.spell_digits(zip5),
             "ssn_last4": speech.spell_digits(ssn4), "name_spelled": speech.triplet_dots(full_name)}
    return _out(status=reason, attempts_left=MAX_AUTH_ATTEMPTS - attempts, heard=heard)


# ---- account data -------------------------------------------------------------------------
def _must_transfer(ctx: CallContext, reason: str, explain: str) -> str:
    ctx.vars["agentTransferReason"] = reason
    ctx.session.tag("AgentTransferReason", reason)
    return _out(status="must_transfer", reason=explain)


@tool
def get_policy(config: RunnableConfig) -> str:
    """Get the verified caller's policy: plan, status, dates, premium, billing and payment details."""
    ctx = _ctx(config)
    if not ctx.verified:
        return _not_verified()
    ctx.session.visit("Policy")
    v = ensure_member_data(ctx)
    policies = v.get("policyData") or []
    if v.get("policyStatus") == "not_found" or not policies:
        return _must_transfer(ctx, "Policy - Not Found", "No policy was found for this caller.")
    if v.get("isMultiPolicy"):
        return _must_transfer(ctx, "Policy - Multi Policy", "The caller has more than one policy.")
    policy = policies[0]
    if is_special_risk(policy):
        return _must_transfer(ctx, "Policy - Group Policy", "It is a group policy.")
    if policy.get("status") not in VALID_POLICY_STATUSES:
        return _must_transfer(ctx, f"Policy - Status is {policy.get('status')}",
                              f"The policy status is {policy.get('status')}; a representative must help.")
    cleaned = clean_policy(policy, v.get("nsfPayment") or [])
    v["UpdatedpolicyData"] = cleaned
    return _out(status="ok", policy=cleaned)


@tool
def get_claims(config: RunnableConfig) -> str:
    """Get the verified caller's claims: status, service dates, received and processed dates, paid amounts."""
    ctx = _ctx(config)
    if not ctx.verified:
        return _not_verified()
    ctx.session.visit("Claim")
    v = ensure_member_data(ctx)
    if v.get("policyStatus") == "not_found":
        return _must_transfer(ctx, "Claim - Policy Not Found", "No policy was found for this caller.")
    if v.get("claimsStatus") == "not_found":
        return _out(status="no_claims", say=NO_CLAIM_MSG)
    policy = (v.get("policyData") or [{}])[0]
    if v.get("isMultiPolicy"):
        return _must_transfer(ctx, "Claim - Multi policy", "The caller has more than one policy.")
    if is_special_risk(policy):
        return _must_transfer(ctx, "Claim - Group policy", "It is a group policy.")
    if policy.get("line_Of_Business") == "L":
        return _must_transfer(ctx, "Life Policy Claim Request", "Life insurance claims are handled by a representative.")
    if policy.get("status") in ("Pending", "Suspended"):
        return _must_transfer(ctx, f"Claim - Policy {policy.get('status')}",
                              f"The policy is {policy.get('status')}; a representative must help.")
    claims = clean_claims(v.get("claimsData") or [], ctx.website)
    if not claims:
        return _out(status="no_claims", say=NO_CLAIM_MSG)
    v["UpdatedClaimsData"] = claims
    public = [{("policy_number" if k == "policY_NUMBER_spoken" else k): val for k, val in c.items()
               if not k.startswith("_")} for c in claims]
    return _out(status="ok", count=len(public), today=speech.date_for_voice(date.today()), claims=public)


# ---- knowledge -----------------------------------------------------------------------------
@tool
def search_faq(question: str, config: RunnableConfig) -> str:
    """Look up general questions (forms, address or email changes, beneficiaries, ID cards, claims mailing
    address, business hours, website login, how to pay...). Use it before answering any general question."""
    ctx = _ctx(config)
    if faq_kb.is_payment_faq(question):
        ctx.session.visit("FAQ")
        return _out(status="ok", answer=faq_kb.PAYMENT_FAQ_ANSWER.format(website=ctx.website))
    faq, score = faq_kb.match_faq(question, threshold=0.5)
    if not faq:
        return _out(status="no_match")
    ctx.vars["faqTrigger"] = True
    ctx.session.visit("FAQ")
    ctx.session.tag("FAQ", faq.question)
    return _out(status="ok", topic=faq.question, answer=faq_kb.render(faq, ctx.brand, ctx.website))


# ---- ending the call --------------------------------------------------------------------------
QUEUE_INTENT = {"customer_service": None, "cancellations": "cancel", "provider_support": "provider"}


@tool
def transfer_to_agent(reason: str, department: Literal["customer_service", "cancellations", "provider_support"],
                      config: RunnableConfig) -> str:
    """Transfer the call to a person. Use it when the caller asks for one, when a tool says must_transfer
    and the caller agrees, for cancellations (department="cancellations") and for healthcare providers
    (department="provider_support").

    Args:
        reason: a short reason, e.g. "caller asked for a representative".
        department: which team gets the call.
    """
    ctx = _ctx(config)
    v = ctx.vars
    v["agentTransferReason"] = v.get("agentTransferReason") or reason
    if QUEUE_INTENT[department]:
        v["intent"] = QUEUE_INTENT[department]
    ctx.session.visit("Agent Transfer")
    ctx.session.tag("AgentTransferReason", reason)
    portal = (f"Please visit our customer portal at {ctx.website} to handle your request. "
              f"Thank you for calling {ctx.brand}.")
    mode = v.get("_office_mode") or ctx.settings.office_hours_mode
    if ctx.backend.call_center_status().get("status") == "closed":
        ctx.end("hangup", "Sorry, our representatives aren't available right now. " + portal)
        return _out(status="closed")
    if mode == "auto" and hours.in_closure_window(tz_name=ctx.settings.business_timezone):
        ctx.end("hangup", "Our customer service team is closed on Wednesdays from 12 to 1 PM Central Time. " + portal)
        return _out(status="closed")
    is_open = True if mode == "open" else False if mode == "closed" else hours.check_office_open(
        ctx.backend.hours_of_operation())[0]
    if not is_open:
        ctx.end("hangup", "Our representatives are outside of business hours right now. " + portal)
        return _out(status="closed")
    number = transfer_queue(SimpleNamespace(settings=ctx.settings, vars=v, session=ctx.session))
    v.update(callWasTransferred=True, transferQueue=number)
    ctx.end("transfer", "Please hold while I transfer you.", number)
    return _out(status="transferring")


@tool
def end_call(rating: int | None, feedback: str, config: RunnableConfig) -> str:
    """End the call when the caller has nothing else. Ask for a 1 to 5 rating first.

    Args:
        rating: the caller's rating from 1 to 5, or null if they didn't give one.
        feedback: any comments the caller gave, or an empty string.
    """
    ctx = _ctx(config)
    rating = rating if isinstance(rating, int) and 1 <= rating <= 5 else 0
    ctx.vars["feedBack"] = {"rating": rating, "has_rating": bool(rating), "feedback": feedback,
                            "rating_source": "agent" if rating else "none"}
    ctx.session.visit("Feedback")
    ctx.end("hangup", f"Thank you for calling {ctx.brand}. Have a great day!")
    return _out(status="ended")


TOOLS = [verify_caller, get_policy, get_claims, search_faq, transfer_to_agent, end_call]
