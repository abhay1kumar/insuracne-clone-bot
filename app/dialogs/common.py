"""Helpers shared by dialogs: intent routing, member data, data cleaning."""
from __future__ import annotations

from datetime import date

from app.engine.core import Ctx
from app.nlu import faq as faq_kb
from app.nlu import patterns as P
from app.utils import speech

INTENT_DIALOGS = {
    "policy_details": "policy_details",
    "claim_status": "claim_status",
    "make_payment": "make_payment",
    "cancel_policy": "cancel_policy",
    "healthcare_provider": "healthcare_provider",
    "agent_transfer": "direct_agent",
}
VALID_POLICY_STATUSES = ("Active", "Terminated")
VALID_CLAIM_STATUSES = ("Processed", "Received", "In Process")
SPECIAL_RISK_PRODUCTS = {"SPECIAL RISK", "ACCIDENT", "MBA", "AMGAP"}
NSF_REASONS = {"NSFN": "Payment Failed: Insufficient Funds", "NSFB": "Payment Failed: Invalid Bank Info",
               "NSFS": "Payment Failed: Payment Stopped", "NSFC": "Payment Failed: Account Closed"}


def route_utterance(ctx: Ctx, text: str):
    """Intent routing. Starts a dialog / answers an FAQ when it can.

    Returns (handled: bool, route). When not handled the caller decides what
    to do with ``route.conversation_intent`` (repeat, hold_on, goodbye, ...).
    """
    yn = P.yes_no(text)
    if yn and len(P.norm(text).split()) <= 3:
        from app.llm.offline import Route
        return False, Route(conversation_intent="affirm" if yn == "yes" else "goodbye")

    route = ctx.brain.route(text, ctx.session.last_turn_text, ctx.brand)
    if route.faq_id:
        answer_faq(ctx, route.faq_id)
        ctx.finish()
        return True, route
    if route.intents:
        dialogs = [INTENT_DIALOGS[i] for i in route.intents if i in INTENT_DIALOGS]
        if dialogs:
            if len(dialogs) > 1:
                ctx.session.tag("Flow", "MultiIntent")
            ctx.session.pending_intents = [(d, text) for d in dialogs[1:]] + ctx.session.pending_intents
            ctx.start_root(dialogs[0], utterance=text)
            return True, route
    return False, route


def answer_faq(ctx: Ctx, faq_id: str) -> None:
    faq = faq_kb.FAQ_BY_ID[faq_id]
    ctx.vars["faqTrigger"] = True
    ctx.session.visit("FAQ")
    ctx.session.tag("FAQ", faq.question)
    ctx.say(faq_kb.render(faq, ctx.brand, ctx.website))


def set_first_input(ctx: Ctx, data: dict, flow: str) -> str:
    utterance = data.get("utterance") or ctx.vars.get("lastUtterance") or ""
    ctx.vars["firstUserInput"] = utterance
    ctx.vars["JourneyFlow"] = flow
    return utterance


def ensure_member_data(ctx: Ctx) -> dict:
    """Load the member's policies and claims from the backend once per call."""
    v = ctx.vars
    if "policyData" not in v:
        data = ctx.backend.get_member_data(v["auth_profile"]["nameID"])
        v.update(data)
    return v


# ---------------------------------------------------------------------------
# data cleaning (ports of src_policy_data / src_claim_data)
# ---------------------------------------------------------------------------
def clean_policy(p: dict, nsf: list[dict]) -> dict:
    market = p.get("market_Name")
    plan_name = p.get("plan") if market in (None, "", "Unknown") else market
    out = {
        "policy_number": speech.spell_alnum(p.get("policy")),
        "plan_name": plan_name,
        "status": p.get("status"),
        "issue_Date": speech.date_for_voice(p.get("issue_Date")),
        "paid_To_Date": speech.date_for_voice(p.get("paid_To_Date")),
    }
    if p.get("status") == "Active":
        out["premium_Amount"] = speech.money_to_words(p.get("premium_Amount") or 0)
        out["billing_frequency"] = p.get("premium_Mode")
        out["bill_Day"] = p.get("bill_Day")
        out["method_Of_Payment"] = p.get("method_Of_Payment")
    if p.get("status") == "Terminated" and nsf:
        code = str(nsf[0].get("return_Reason_CD", ""))[:4]
        out["not_sufficient_funds_reason"] = NSF_REASONS.get(code, "Payment Failed: Invalid Bank Info")
    return out


def is_special_risk(p: dict) -> bool:
    return str(p.get("product_ID") or "").strip().upper() in SPECIAL_RISK_PRODUCTS


def clean_claims(claims: list[dict], website: str) -> list[dict]:
    pending_msg = ("The claim review process can take up to 20 days. If we need additional information, we will notify "
                   "you in writing or via email. If no further information is needed and your claim is approved, you can "
                   "expect your claim check to be mailed within 20 business days from the approval date. You can also "
                   f"check the status of your claim by logging into our customer portal at {website}.")
    out = []
    for c in claims:
        if c.get("status") not in VALID_CLAIM_STATUSES:
            continue
        claim_num = str(c.get("claiM_NUMBER") or "").split("-")[0]
        obj = {
            "claimNumber": speech.spell_digits(claim_num, sep=" "),
            "status": c["status"],
            "policY_NUMBER_spoken": speech.spell_alnum(c.get("policY_NUMBER")),
            "claimant": c.get("claimant"),
            "payee": c.get("payee"),
            "servicE_DATE_START": speech.date_for_voice(c.get("servicE_DATE_START")),
            "servicE_DATE_END": speech.date_for_voice(c.get("servicE_DATE_END")),
            "_start": str(c.get("servicE_DATE_START") or ""),
        }
        if c["status"] != "Processed":
            obj["receivedDate"] = speech.date_for_voice(c.get("datE_RECEIVED"))
            obj["message"] = pending_msg
        else:
            obj["processedDate"] = speech.date_for_voice(c.get("paymenT_DATE"))
            obj["message"] = "Your explanation of benefits has been mailed and is available on the customer portal."
            if (c.get("paymenT_AMT") or 0) > 0:
                obj["paidAmount"] = speech.money_to_words(c["paymenT_AMT"])
                obj["paymentDate"] = speech.date_for_voice(c.get("paymenT_DATE"))
        out.append({k: v for k, v in obj.items() if v not in (None, "")})
    return out


def today_spoken() -> str:
    return speech.date_for_voice(date.today()) or ""
