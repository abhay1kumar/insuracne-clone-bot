"""Offline 'brain': deterministic implementations of every LLM task.

Used when no Claude credentials are configured, in tests, and as the
automatic fallback whenever a Claude call fails or returns malformed JSON.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.nlu import faq as faq_kb
from app.nlu import patterns as P
from app.utils import names, speech


@dataclass
class Route:
    intents: list[str] = field(default_factory=list)
    faq_id: str | None = None
    conversation_intent: str | None = None   # repeat | hold_on | refuse | goodbye | affirm


@dataclass
class AgentTurn:
    bot: str
    conv_status: str = "ongoing"
    user_sentiment: str = "neutral"
    strike_count: int = 0
    transfer_reason: str = ""
    next_intent: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "AgentTurn":
        return cls(bot=str(d.get("bot") or ""), conv_status=str(d.get("conv_status") or "ongoing"),
                   user_sentiment=str(d.get("user_sentiment") or "neutral"),
                   strike_count=int(d.get("strike_count") or 0),
                   transfer_reason=str(d.get("transfer_reason") or ""),
                   next_intent=str(d.get("next_intent") or ""))


# ---------------------------------------------------------------------------
# field vocabularies
# ---------------------------------------------------------------------------
POLICY_FIELDS: list[tuple[str, list[str]]] = [
    ("not_sufficient_funds_reason", [r"why .*(terminat|cancel|lapse)", r"\b(nsf|insufficient|payment (fail|bounce|return))"]),
    ("policy_number", [r"policy (number|no|#)", r"\bnumber\b"]),
    ("issue_Date", [r"\bissue", r"\b(start|effective) date", r"when did (my )?(policy|coverage) (start|begin)"]),
    ("paid_To_Date", [r"paid (to|through|thru|until|up)", r"paid-to", r"through what date"]),
    ("premium_Amount", [r"\bpremium\b(?! (frequency|mode))", r"how much (do|is|am) (i|my)", r"\b(amount|cost)\b"]),
    ("billing_frequency", [r"frequen", r"how often", r"billing mode", r"\bmode\b", r"billed (monthly|quarterly|annual)"]),
    ("bill_Day", [r"bill (day|date)", r"draft (date|day)", r"\bdraft\b", r"next (bill|payment|draft)", r"due date",
                  r"when (is|do) (my|i) (bill|payment|pay)"]),
    ("method_Of_Payment", [r"(payment|pay) method", r"method of payment", r"how (am i|do i|i'?m) pay", r"pay(ing)? with"]),
    ("status", [r"\bstatus\b", r"\bactive\b", r"in force", r"is my policy (still )?(good|valid|ok)"]),
    ("plan_name", [r"plan name", r"(what|which) plan", r"type of (policy|plan|coverage)", r"\bmy plan\b"]),
]
POLICY_LABELS = {
    "policy_number": "policy number", "plan_name": "plan name", "status": "policy status",
    "issue_Date": "issue date", "premium_Amount": "premium amount", "billing_frequency": "billing frequency",
    "paid_To_Date": "paid to date", "bill_Day": "bill day", "method_Of_Payment": "payment method",
    "not_sufficient_funds_reason": "termination reason",
}
SUGGEST_ORDER = ["premium_Amount", "billing_frequency", "method_Of_Payment", "bill_Day", "paid_To_Date",
                 "policy_number", "issue_Date", "plan_name", "status"]
BILLING_FIELDS = {"premium_Amount", "billing_frequency", "bill_Day", "method_Of_Payment"}

CLAIM_FIELDS: list[tuple[str, list[str]]] = [
    ("policY_NUMBER", [r"policy (number|no|#)"]),
    ("claimNumber", [r"claim (number|no|#)", r"reference number"]),
    ("paidAmount", [r"how much", r"\bamount\b", r"paid amount", r"payment amount"]),
    ("paymentDate", [r"payment date", r"when (was|did|will) .*(paid|pay)", r"paid on", r"date .*paid", r"when .*payment"]),
    ("receivedDate", [r"receiv"]),
    ("processedDate", [r"processed (date|on)", r"when .*processed"]),
    ("service", [r"service date", r"date of service", r"dates? of (my )?(visit|treatment|stay)"]),
    ("claimant", [r"claimant", r"who (is|was) the (patient|claimant)"]),
    ("payee", [r"payee", r"who (was|got|received|is) (paid|the payment|the check)", r"paid to whom", r"who .* check"]),
    ("message", [r"how long", r"when will (i|it|my)", r"next step", r"what happens next", r"explanation of benefits", r"\beob\b"]),
    ("status", [r"\bstatus\b", r"approved", r"what happened", r"where is", r"been (processed|paid)", r"is it paid", r"has (it|my claim)"]),
]
CLAIM_LABELS = {"policY_NUMBER": "The policy number", "claimNumber": "The claim number", "paidAmount": "The paid amount",
                "paymentDate": "The payment date", "receivedDate": "The received date", "processedDate": "The processed date",
                "service": "The service date", "claimant": "The claimant", "payee": "The payee",
                "message": "That information", "status": "The status"}

VAGUE = [r"^(yes|yeah|yep|sure|ok|okay|go on|go ahead|continue|more|please)\b", r"\b(more|tell me more|details?|summary|everything|what else|anything else)\b",
         r"^(policy|claim) (details|info|information)$"]
ORDINAL_WORDS = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2, "3rd": 2, "three": 2,
                 "fourth": 3, "4th": 3, "last": -1, "latest": -1, "recent": -1, "most recent": -1, "oldest": 0}


def _find_fields(text: str, table: list[tuple[str, list[str]]]) -> list[str]:
    t = P.norm(text)
    hits = []
    for name, pats in table:
        if any(re.search(p, t) for p in pats):
            hits.append(name)
    return hits


def _is_vague(text: str) -> bool:
    t = P.norm(text)
    return any(re.search(p, t) for p in VAGUE)


def _is_done(text: str) -> bool:
    t = P.norm(text)
    if re.match(r"^(no|nope|nah)\b", t) and not re.search(r"\b(but|what|when|how|why)\b", t):
        return True
    return bool(re.search(r"^(that'?s (all|it)|i'?m (good|done|all set)|done|nothing( else)?|all set|thank(s| you)( so much| very much)?( bye)?|bye|goodbye)\b", t))


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " or " + items[-1]


class OfflineBrain:
    name = "offline"

    # ---- intent routing --------------------------------------------------
    def route(self, text: str, last_bot: str = "", brand: str = "") -> Route:
        t = P.norm(text)
        r = Route()
        if not t:
            return r
        intents = P.offline_intents(text)
        strong = [i for i in intents if i in ("healthcare_provider", "agent_transfer", "cancel_policy", "make_payment")]
        if strong:
            r.intents = strong[:1]
            return r
        faq, score = faq_kb.match_faq(text)
        own_data = re.search(r"\b(where|what|when|how much)( s| is| are| was)? my\b|\bstatus\b|\bmy (claim|policy|premium)s?$", t)
        if intents and intents[0] in ("policy_details", "claim_status") and own_data:
            faq = None  # "where is my claim" asks for the caller's own record, not general info
        if faq and (not intents or score >= 0.8 or re.search(r"\b(how (do|can|long)|where|what is|what are|when are|i need to (change|update|file))\b", t)):
            r.faq_id = faq.id
            return r
        if intents and intents[0] in ("hold_on", "repeat"):
            r.conversation_intent = intents[0]
            return r
        if intents:
            r.intents = intents
            return r
        if P.has(text, "REFUSE"):
            r.conversation_intent = "refuse"
        elif P.has(text, "GOODBYE") or P.yes_no(text) == "no":
            r.conversation_intent = "goodbye"
        elif P.yes_no(text) == "yes":
            r.conversation_intent = "affirm"
        return r

    # ---- authentication helpers ----------------------------------------
    def parse_dob(self, text: str) -> dict:
        return speech.parse_dob(text)

    def match_name(self, spoken: str, first: str, last: str) -> dict:
        return names.match_name(spoken, first, last)

    def reassure(self, question: str = "") -> str:
        return ("I completely understand. This information is only used to securely verify your identity "
                "and protect your account.")

    # ---- policy ---------------------------------------------------------
    def policy_snapshot(self, policy: dict, first_query: str, brand: str = "") -> str:
        fields = [f for f in _find_fields(first_query, POLICY_FIELDS) if f != "not_sufficient_funds_reason"]
        if fields and not re.search(r"\b(details|summary|information|info)\b", P.norm(first_query)):
            return " ".join(_policy_field_sentence(policy, f) for f in fields)
        return (f"Your policy is currently {policy.get('status', '').lower()}. The plan name is {policy.get('plan_name')}, "
                f"and it is paid through {policy.get('paid_To_Date')}. Would you like to know about your premium, "
                "billing frequency, or payment method?")

    def terminated_snapshot(self, policy: dict, first_query: str, brand: str = "") -> dict:
        fields = _find_fields(first_query, POLICY_FIELDS)
        if any(f in BILLING_FIELDS for f in fields):
            return {"bot": "For billing-related questions on a terminated policy, I'll connect you with a specialist. Please hold.",
                    "is_transfer": True, "transfer_reason": "billing_inquiry_transfer"}
        fields = [f for f in fields if f != "not_sufficient_funds_reason"]
        if fields and not re.search(r"\b(details|summary|information|info)\b", P.norm(first_query)):
            return {"bot": " ".join(_policy_field_sentence(policy, f) for f in fields), "is_transfer": False, "transfer_reason": ""}
        return {"bot": (f"Your policy is {policy.get('status', '').lower()}. The plan name is {policy.get('plan_name')}, "
                        f"and it was paid through {policy.get('paid_To_Date')}. Would you like more details about your policy?"),
                "is_transfer": False, "transfer_reason": ""}

    def policy_agent(self, policy: dict, history: list[dict], state: dict, terminated: bool = False,
                     brand: str = "") -> AgentTurn:
        text = history[-1]["content"] if history else ""
        t = P.norm(text)
        discussed: list[str] = state.setdefault("discussed", ["status", "plan_name", "paid_To_Date"])
        common = _common_exits(text, state, topic="policy")
        if common:
            return common

        fields = _find_fields(text, POLICY_FIELDS)
        if fields:
            state["oos"] = 0
            if terminated and any(f in BILLING_FIELDS for f in fields):
                return AgentTurn("For billing-related questions on a terminated policy, I'll connect you with a specialist. Please hold.",
                                 "ended", transfer_reason="billing_inquiry_transfer")
            parts = []
            for f in fields:
                if f == "not_sufficient_funds_reason":
                    reason = policy.get("not_sufficient_funds_reason")
                    if reason:
                        state["nsf_offered"] = True
                        parts.append(f"Our records show the policy ended after a returned payment: {reason.split(': ', 1)[-1].lower()}. "
                                     "A specialist can review your options. Would you like me to connect you?")
                    else:
                        parts.append("I don't have that detail on your file.")
                    continue
                parts.append(_policy_field_sentence(policy, f))
                if f not in discussed:
                    discussed.append(f)
            if not state.get("nsf_offered") or "not_sufficient_funds_reason" not in fields:
                parts.append(_policy_suggestion(policy, discussed, terminated))
            return AgentTurn(" ".join(parts))

        if state.get("nsf_offered") and P.yes_no(text) == "yes":
            return AgentTurn("Sure, let me connect you with a specialist.", "ended", transfer_reason="not_sufficient_funds_reason")

        if _is_vague(text):
            state["oos"] = 0
            level = state.get("vague_level", 1) + 1
            state["vague_level"] = level
            if terminated:
                if level == 2:
                    discussed += ["policy_number", "issue_Date"]
                    return AgentTurn(f"Your policy number is {policy.get('policy_number')}, and it was issued on "
                                     f"{policy.get('issue_Date')}. Is there anything else regarding your policy I can help you with?")
                return AgentTurn("Would you like to know anything specific about your policy, or would you like to connect with a live agent?")
            if level == 2:
                discussed += ["premium_Amount", "billing_frequency", "method_Of_Payment"]
                return AgentTurn(f"Your premium is {policy.get('premium_Amount')}, billed {str(policy.get('billing_frequency', '')).lower()}, "
                                 f"and paid by {str(policy.get('method_Of_Payment', '')).lower()}. Would you like to hear more details?")
            if level == 3:
                discussed += ["policy_number", "issue_Date"]
                return AgentTurn(f"Your policy number is {policy.get('policy_number')}, and it was issued on "
                                 f"{policy.get('issue_Date')}. Is there a specific part of the policy you are looking for?")
            if level == 4:
                return AgentTurn("I have a few more details on file. Is there a specific part of the policy you are looking for?")
            return AgentTurn("Would you like to know anything specific about your policy, or would you like to connect with a live agent?")

        return _out_of_scope(state, "I'm focusing on your policy details right now. Do you have other questions about this policy?")

    # ---- claims ---------------------------------------------------------
    def claim_snapshot(self, claims: list[dict], first_query: str, today: str = "", brand: str = "") -> str:
        if len(claims) == 1:
            c = claims[0]
            fields = [f for f in _find_fields(first_query, CLAIM_FIELDS) if f not in ("status",)]
            if fields and not re.search(r"\b(details|summary|status|info)\b", P.norm(first_query)):
                return " ".join(_claim_field_sentence(c, f) for f in fields) + " " + CLOSE_SINGLE
            return claim_full_snapshot(c, lead=True) + " " + CLOSE_SINGLE
        return claims_overview(claims) + " " + CLOSE_MULTI

    def claim_agent(self, claims: list[dict], history: list[dict], state: dict, brand: str = "") -> AgentTurn:
        text = history[-1]["content"] if history else ""
        t = P.norm(text)
        if len(claims) == 1:
            state.setdefault("active", 0)
        common = _common_exits(text, state, topic="claim")
        if common:
            return common

        # select a claim
        picked = _select_claim(text, claims, state.get("active"))
        if picked is not None and (len(claims) > 1):
            state["active"] = picked
            state.setdefault("levels", {})[str(picked)] = 1
            state["oos"] = 0
            fields = [f for f in _find_fields(text, CLAIM_FIELDS) if f not in ("service", "status")]
            if fields:
                body = " ".join(_claim_field_sentence(claims[picked], f) for f in fields)
            else:
                body = claim_full_snapshot(claims[picked], lead=True)
            return AgentTurn(body + " " + CLOSE_SINGLE)

        if re.search(r"\ball (my |of my |the )?claims\b|\bother claims?\b", t) and len(claims) > 1:
            state["active"] = None
            return AgentTurn(claims_overview(claims) + " " + CLOSE_MULTI)

        active = state.get("active")
        fields = _find_fields(text, CLAIM_FIELDS)
        if fields:
            state["oos"] = 0
            if active is None:
                return AgentTurn("I can help with that. " + CLOSE_MULTI)
            c = claims[active]
            return AgentTurn(" ".join(_claim_field_sentence(c, f) for f in fields) + " " + CLOSE_SINGLE)

        if _is_vague(text):
            state["oos"] = 0
            if active is None:
                return AgentTurn(claims_overview(claims) + " " + CLOSE_MULTI)
            levels = state.setdefault("levels", {})
            level = levels.get(str(active), 1) + 1
            if level >= 4:
                level = 1
            levels[str(active)] = level
            c = claims[active]
            if level == 2:
                body = f"The claimant on this claim is {c['claimant']}." if c.get("claimant") else claim_full_snapshot(c)
            elif level == 3:
                bits = [f"The policy number is {c['policY_NUMBER_spoken']}." if c.get("policY_NUMBER_spoken") else ""]
                if c.get("paymentDate"):
                    bits.append(f"The payment date was {c['paymentDate']}.")
                body = " ".join(b for b in bits if b) or claim_full_snapshot(c)
            else:
                body = claim_full_snapshot(c, lead=True)
            return AgentTurn(body + " " + CLOSE_SINGLE)

        n = state.get("oos", 0) + 1
        state["oos"] = n
        msgs = {1: "I'm unable to provide the requested details.",
                2: "I can help with claim status, service dates, or payment details.",
                3: "Would you like me to connect you with a live agent?"}
        if n >= 4 or (n >= 3 and P.yes_no(text) == "yes" and state.get("oos_offered")):
            return AgentTurn("Let me connect you with someone who can help. Please hold.", "ended",
                             transfer_reason="out_of_scope_transfer")
        if n == 3:
            state["oos_offered"] = True
            return AgentTurn(msgs[3])
        close = CLOSE_SINGLE if active is not None else CLOSE_MULTI
        return AgentTurn(msgs[n] + " " + close)

    # ---- feedback / summary --------------------------------------------
    def extract_feedback(self, text: str) -> dict:
        return extract_feedback(text)

    def call_summary(self, data: dict, transcript: str) -> str:
        return render_summary(data)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
CLOSE_SINGLE = "Is there anything else you would like to know about this claim?"
CLOSE_MULTI = "Please tell me the service date of the claim you would like details about."


def _common_exits(text: str, state: dict, topic: str) -> AgentTurn | None:
    t = P.norm(text)
    if P.has(text, "PROFANITY"):
        strikes = state.get("strikes", 0) + 1
        state["strikes"] = strikes
        if strikes >= 2:
            return AgentTurn("I want to ensure you get the right help. Let me transfer you to a specialist. Please hold.",
                             "ended", "frustration", 2)
        return AgentTurn("I understand you're frustrated, but please let's keep this professional so I can assist you. "
                         f"What would you like to know about your {topic}?", "ongoing", "rude", 1)
    if P.has(text, "AGENT"):
        return AgentTurn("Sure, let me connect you with a representative.", "ended", transfer_reason="live_agent_transfer")
    if state.get("oos_offered") and P.yes_no(text) == "yes":
        return AgentTurn("Let me connect you with someone who can help. Please hold.", "ended",
                         transfer_reason="live_agent_transfer")
    if _is_done(text):
        return AgentTurn("", "ended", "satisfied")
    other = P.offline_intents(text)
    if topic == "policy" and "claim_status" in other and not _find_fields(text, POLICY_FIELDS):
        return AgentTurn("", "ended", next_intent="claim_status")
    if topic == "claim" and "policy_details" in other and not _find_fields(text, CLAIM_FIELDS):
        return AgentTurn("", "ended", next_intent="policy_details")
    for intent in ("make_payment", "cancel_policy"):
        if intent in other:
            return AgentTurn("", "ended", next_intent=intent)
    if P.has(text, "FRUSTRATION") and re.search(r"\b(this|you)\b", t):
        return AgentTurn("I'm sorry for the trouble. Let me connect you with a specialist who can help. Please hold.",
                         "ended", "frustration")
    return None


def _out_of_scope(state: dict, message: str) -> AgentTurn:
    n = state.get("oos", 0) + 1
    state["oos"] = n
    if n >= 4:
        return AgentTurn("Let me connect you with someone who can help. Please hold.", "ended",
                         transfer_reason="out_of_scope_transfer")
    if n == 3:
        state["oos_offered"] = True
        return AgentTurn("Would you like me to connect you with a live agent?")
    return AgentTurn(message)


def _policy_field_sentence(p: dict, f: str) -> str:
    v = p.get(f)
    if v in (None, "", "None"):
        return f"The {POLICY_LABELS.get(f, f)} is not available for this policy."
    return {
        "policy_number": f"Your policy number is {v}.",
        "plan_name": f"Your plan name is {v}.",
        "status": f"Your policy is currently {str(v).lower()}.",
        "issue_Date": f"Your policy was issued on {v}.",
        "paid_To_Date": f"Your policy is paid through {v}.",
        "premium_Amount": f"Your premium amount is {v}.",
        "billing_frequency": f"You are billed {str(v).lower()}.",
        "bill_Day": f"Your bill day, or draft date, is the {speech.ORDINAL_WORDS[int(v)] if str(v).isdigit() and 0 < int(v) < 32 else v} of each billing month.",
        "method_Of_Payment": f"Your payment method is {str(v).lower()}.",
    }.get(f, f"Your {POLICY_LABELS.get(f, f)} is {v}.")


def _policy_suggestion(p: dict, discussed: list[str], terminated: bool) -> str:
    pool = [f for f in SUGGEST_ORDER if f not in discussed and p.get(f) not in (None, "")]
    if terminated:
        pool = [f for f in pool if f not in BILLING_FIELDS]
    if len(pool) >= 3:
        return f"I can also tell you about your {POLICY_LABELS[pool[0]]} or {POLICY_LABELS[pool[1]]}."
    if pool:
        return f"I can also give you your {_join([POLICY_LABELS[f] for f in pool]).replace(' or ', ' and ')}."
    return "Is there anything else regarding your policy information I can help you with?"


def claim_full_snapshot(c: dict, lead: bool = False) -> str:
    parts = []
    start, end = c.get("servicE_DATE_START"), c.get("servicE_DATE_END")
    if lead and start:
        if end and end != start:
            parts.append(f"I found a claim with a service date from {start} through {end}.")
        else:
            parts.append(f"I found a claim with a service date of {start}.")
    status = c.get("status", "")
    parts.append({"Processed": "This claim has been processed.",
                  "In Process": "This claim is currently in process.",
                  "Received": "This claim has been received."}.get(status, f"The claim status is {status}."))
    if c.get("receivedDate"):
        parts.append(f"It was received on {c['receivedDate']}.")
    if c.get("processedDate"):
        parts.append(f"It was processed on {c['processedDate']}.")
    if c.get("paidAmount"):
        parts.append(f"The paid amount was {c['paidAmount']}.")
    if c.get("paymentDate"):
        parts.append(f"Payment was made on {c['paymentDate']}.")
    if c.get("message"):
        parts.append(c["message"])
    return " ".join(parts)


def claims_overview(claims: list[dict]) -> str:
    bits = []
    for c in claims:
        start, end = c.get("servicE_DATE_START"), c.get("servicE_DATE_END")
        span = f"from {start} to {end}" if end and end != start else f"on {start}"
        bits.append(f"one {span} that is {c.get('status', '').lower()}")
    return f"You have {len(claims)} claims: " + "; ".join(bits) + "."


def _claim_field_sentence(c: dict, f: str) -> str:
    if f == "service":
        start, end = c.get("servicE_DATE_START"), c.get("servicE_DATE_END")
        if not start:
            return "The service date is not available for this claim."
        return f"The service date was {start}" + (f" through {end}." if end and end != start else ".")
    if f == "status":
        return claim_full_snapshot({"status": c.get("status")})
    if f == "message":
        return c.get("message") or "I don't have any additional information for this claim."
    key = {"policY_NUMBER": "policY_NUMBER_spoken"}.get(f, f)
    v = c.get(key)
    if not v:
        return f"{CLAIM_LABELS[f]} is not available for this claim."
    return {"claimNumber": f"The claim number is {v}.", "policY_NUMBER": f"The policy number is {v}.",
            "paidAmount": f"The paid amount was {v}.", "paymentDate": f"The payment date was {v}.",
            "receivedDate": f"It was received on {v}.", "processedDate": f"It was processed on {v}.",
            "claimant": f"The claimant is {v}.", "payee": f"The payment was made to {v}."}.get(f, f"{CLAIM_LABELS[f]} is {v}.")


def _select_claim(text: str, claims: list[dict], active: int | None = None) -> int | None:
    t = P.norm(text)
    # "the other one" after a claim was discussed: with two claims, switch to the remaining one
    if active is not None and len(claims) == 2 and re.search(r"\b(the )?other (one|claim)\b|\bsecond one\b", t):
        return 1 - active
    # month / day / year mentioned
    month = next((i + 1 for i, m in enumerate(speech.MONTHS) if re.search(rf"\b{m.lower()}\b", t)), None)
    nums = speech.words_to_numbers(t)
    year = next((n for n in nums if 1990 <= n <= 2100), None)
    day = next((n for n in nums if 1 <= n <= 31), None)
    if month:
        cands = [i for i, c in enumerate(claims) if c.get("_start") and int(c["_start"][4:6]) == month]
        if year:
            cands = [i for i in cands if int(claims[i]["_start"][:4]) == year] or cands
        if day and len(cands) > 1:
            cands = [i for i in cands if int(claims[i]["_start"][6:8]) == day] or cands
        if cands:
            return cands[0]
    if year and not month:
        cands = [i for i, c in enumerate(claims) if c.get("_start", "").startswith(str(year))]
        if len(cands) == 1:
            return cands[0]
    for word, idx in ORDINAL_WORDS.items():
        if re.search(rf"\b(the )?{word}( one| claim)?\b", t) and (word not in ("one", "two", "three") or "claim" in t):
            if idx < len(claims):
                return idx if idx >= 0 else len(claims) - 1
    by_status = [i for i, c in enumerate(claims)
                 if c.get("status") and re.search(rf"\b(the )?{c['status'].lower()}( one| claim)\b", t)]
    if len(by_status) == 1:  # only unambiguous: two processed claims still need a service date
        return by_status[0]
    return None


def extract_feedback(text: str) -> dict:
    t = (text or "").lower()
    fixed = re.sub(r"\bfor\b", "four", t)
    fixed = re.sub(r"\b(too)\b", "two", fixed)
    fixed = re.sub(r"\bwon\b", "one", fixed)
    fixed = re.sub(r"\btree\b", "three", fixed)
    fixed = re.sub(r"\bfife\b", "five", fixed)
    rating, source = 0, "none"
    m = re.search(r"\b([1-5])\b(?:\s*(?:out of|/)\s*5|\s*stars?)?", fixed)
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    mw = re.search(r"\b(one|two|three|four|five)\b(?:\s*(?:out of five|stars?))?", fixed)
    if m:
        rating, source = int(m.group(1)), "explicit"
    elif mw and re.search(r"\b(rate|rating|give|out of|stars?|score)\b|^\s*(one|two|three|four|five)\b", fixed):
        rating, source = words[mw.group(1)], "explicit"
    else:
        scale = [(1, r"terrible|horrible|awful|worst|useless|hate"), (2, r"\bbad\b|poor|disappointing|frustrating|not great"),
                 (5, r"excellent|outstanding|amazing|perfect|fantastic|loved"), (4, r"\bgood\b|great|helpful|satisfied|nice|pleased|happy"),
                 (3, r"\bokay\b|\bfine\b|average|alright|decent|\bfair\b")]
        if not re.search(r"\b(kind of|kinda|sort of|i guess)\b", t):
            for val, pat in scale:
                if re.search(pat, t):
                    rating, source = val, "inferred"
                    break
    feedback = re.sub(r"\b(my rating is|i give it|i'd give it|i would give it|i rate it|um+|uh+|like)\b", " ", text or "", flags=re.I)
    feedback = re.sub(r"\b[1-5]\b(\s*(out of|/)\s*5)?|\b(one|two|three|four|five)( out of five| stars?)\b", " ", feedback, flags=re.I)
    feedback = re.sub(r"\s+", " ", feedback).strip(" ,.")
    flags = []
    if re.search(r"\b(kill|hurt|harm|attack)\b", t):
        flags.append("threat")
    if re.search(r"\bfuck|\bcunt\b", t):
        flags.append("profanity")
    return {"rating": rating, "has_rating": rating > 0, "rating_source": source, "feedback": feedback,
            "has_feedback": bool(feedback), "content_flags": flags}


def render_summary(d: dict) -> str:
    def v(key):
        val = d.get(key)
        return "N/A" if val in (None, "", "N/A") else val

    intent_bits = []
    first = d.get("firstUserInput")
    if first and first != "N/A":
        intent_bits.append(f'The caller started by saying "{first}".')
    flows = d.get("flows") or []
    if flows:
        intent_bits.append("The conversation covered: " + ", ".join(flows) + ".")
    intent_bits.append("The caller was authenticated." if d.get("authenticated") else "The caller was not authenticated.")
    if d.get("faqTrigger"):
        intent_bits.append("An FAQ answer was provided.")
    if d.get("isMultiPolicy") or d.get("isMultiClaims"):
        intent_bits.append("The caller has multiple policies or claims on file.")
    summary = " ".join(intent_bits[:5])
    transfer = d.get("transferReason") if d.get("callWasTransferred") else "Call was not transferred."
    return (f"Name: {v('name')}\nDOB: {v('dob')}\nSSN: {v('last4SSN')}\nZip: {v('zip')}\n"
            f"Authenticated: {'True' if d.get('authenticated') else 'False'}\nCall Duration: {v('Call Duration')}\n\n"
            f"Summary:\n{summary}\n\nUser Sentiment: {d.get('finalSentiment') or 'Neutral'}\n"
            f"{d.get('sentimentReason') or 'No strong emotional signals detected.'}\n\nTransfer Reason:\n{transfer or 'N/A'}")
