"""Keyword/regex understanding used everywhere (and as the offline intent engine).

Includes yes/no synonym lists for confirmations.
"""
from __future__ import annotations

import re

YES = {
    "yes", "yeah", "yep", "yup", "ya", "yea", "correct", "right", "that's right", "that is right",
    "that is correct", "that's correct", "sure", "of course", "absolutely", "definitely", "okay",
    "ok", "alright", "all right", "sounds good", "please do", "go ahead", "that's fine",
    "that is fine", "works for me", "i agree", "confirm", "confirmed", "you can proceed",
    "proceed", "do it", "let's do it", "why not", "that's okay", "fine by me", "uh huh",
    "uh-huh", "mhm", "yes please", "please", "transfer me", "i would", "i do", "affirmative", "1",
}
NO = {
    "no", "nope", "nah", "not really", "that's not correct", "that is not correct", "incorrect",
    "wrong", "i don't think so", "don't proceed", "do not continue", "cancel", "not now",
    "no thanks", "no thank you", "i disagree", "that's wrong", "this is not right",
    "not this one", "that's not what i said", "that's not my information", "please don't",
    "i said no", "try again", "let me re-enter", "i want to change it", "this is incorrect",
    "that doesn't match", "don't transfer", "do not transfer", "negative", "2", "i'm good",
    "i am good", "nothing", "nothing else", "that's all", "that is all", "no i'm good",
}

_FILLERS = re.compile(r"\b(um+|uh+|hmm+|well|so|oh)\b", re.I)


def norm(text: str) -> str:
    text = (text or "").lower().strip()
    text = text.replace("’", "'")
    text = _FILLERS.sub(" ", text)
    text = re.sub(r"[^\w\s'#*-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def yes_no(text: str) -> str | None:
    """Returns 'yes', 'no' or None (dialog act detection)."""
    t = norm(text)
    if not t:
        return None
    if t in YES:
        return "yes"
    if t in NO:
        return "no"
    no_hit = any(re.search(rf"\b{re.escape(p)}\b", t) for p in NO if len(p) > 2)
    yes_hit = any(re.search(rf"\b{re.escape(p)}\b", t) for p in YES if len(p) > 2 and p not in ("please",))
    if re.match(r"^(no|nope|nah)\b", t):
        return "no"
    if re.match(r"^(yes|yeah|yep|yup|sure|correct|ok|okay)\b", t) and not no_hit:
        return "yes"
    if no_hit and not yes_hit:
        return "no"
    if yes_hit and not no_hit:
        return "yes"
    return None


def _any(t: str, patterns: list[str]) -> bool:
    return any(re.search(p, t) for p in patterns)


AGENT = [r"\b(representative|agent|operator|human|real person|live person|someone real)\b",
         r"\bcustomer (service|support|care)\b", r"\b(talk|speak) (to|with) (somebody|someone|a person|anyone)\b",
         r"\blyve representative\b", r"\blive rep", r"\bconnect me\b"]
REPEAT = [r"^(repeat|say (that|it) again|again|come again|pardon|what did you say|sorry what)\b",
          r"\b(repeat (that|it|please|yourself|the|this)|can you repeat|could you repeat|say that again|say again)\b"]
HOLD = [r"\b(hold on|hang on|one (sec|second|moment|minute)|give me a (sec|second|moment|minute)|just a (sec|second|moment|minute)|wait a (sec|second|moment|minute)|let me (find|get|grab|look)|need (a|some) (moment|time|minute))\b",
        r"^(wait|hold)$"]
READY = [r"^(ok(ay)?|i'?m ready|ready|i am ready|go ahead|alright|i'?m back|i got it|got it|yes)$"]
REFUSE = [r"\b(why do you need|i (don'?t|do not) (want|feel comfortable) (to )?(give|share|provide)|not comfortable|i'?d rather not|is this (safe|secure)|none of your business|i won'?t (give|share))\b"]
DONT_KNOW = [r"\b(i )?(don'?t|do not) (know|have|remember|recall)\b", r"\bcan'?t (find|remember|recall)\b", r"\bno idea\b"]
GOODBYE = [r"^(bye|goodbye|good bye|that'?s (all|it)|nothing else|i'?m (done|good)|no that'?s (all|it)|thank you,? bye|thanks,? bye)\b"]
PROFANITY = [r"\b(damn|hell|crap|shit|fuck\w*|bitch|bastard|asshole|stupid bot|idiot|useless)\b"]
FRUSTRATION = [r"\b(ridiculous|frustrat\w*|annoy\w*|angry|this is (bad|terrible)|waste of time|fed up|sick of)\b"]

PROVIDER = [r"\b(provider|clinic|hospital|doctor'?s office|billing (office|department)|mortuary|funeral home|calling from .*(office|hospital|clinic))\b",
            r"\b(i'?m|i am|we are|this is) (a|the) (provider|nurse|physician)\b"]
THIRD_PARTY = [r"\b(my|our) (mom|mother|dad|father|husband|wife|spouse|son|daughter|brother|sister|parent|grand\w+)'?s? (policy|claim|account)\b",
               r"\bon behalf of\b", r"\bcalling for my\b"]
CANCEL = [r"\b(cancel|terminate|stop|end|drop|discontinue)\b.*\b(policy|coverage|plan|insurance)\b",
          r"\bcancel(l?ation)?\b(?!.*\bclaim\b)"]
PAYMENT = [r"\b(make|submit|process) (a )?(payment|premium payment)\b", r"\bpay (my|the|a|for)? ?(bill|premium|policy)\b",
           r"\b(pay now|pay online|payment methods?|how (do|can) i pay|where (can|do) i (pay|send|submit) (a |my )?payment)\b",
           r"\bway to pay\b", r"\bmake a payment\b"]
CLAIM = [r"\bclaims?\b.*\b(status|paid|pay|payment|processed|approved|approve|denied|received|update|progress|decision|check|happened|where|when|how much)\b",
         r"\b(status|paid|pay|payment|processed|approved|received|update|happened|where|when|how much)\b.*\bclaims?\b",
         r"\bmy claims?\b", r"\bclaim status\b"]
POLICY = [r"\bpolicy\b.*\b(details?|status|number|info\w*|summary|active|paid|premium|issue)\b",
          r"\b(premium|paid (to|through|thru)|draft date|bill (day|date)|billing (frequency|date|mode)|payment (frequency|method|date)|next bill|issue date|policy number|plan name|my coverage|my plan|my policy|policy details)\b",
          r"\b(how much (do|is) (i|my) (pay|premium))\b", r"\bwhen is my (next )?(bill|payment|draft)\b"]


def has(text: str, name: str) -> bool:
    return _any(norm(text), globals()[name])


def offline_intents(text: str) -> list[str]:
    """Ordered list of intents found in the utterance (may be several)."""
    t = norm(text)
    if not t:
        return []
    found: list[str] = []
    if _any(t, PROVIDER):
        return ["healthcare_provider"]
    if _any(t, AGENT) or _any(t, THIRD_PARTY):
        return ["agent_transfer"]
    if _any(t, CANCEL) and "claim" not in t:
        return ["cancel_policy"]
    if _any(t, PAYMENT) and "claim" not in t:
        return ["make_payment"]
    positions = []
    for intent, pats in (("policy_details", POLICY), ("claim_status", CLAIM)):
        for p in pats:
            m = re.search(p, t)
            if m:
                positions.append((m.start(), intent))
                break
    for _, intent in sorted(positions):
        if intent not in found:
            found.append(intent)
    if not found:
        if re.search(r"\bclaim", t):
            found.append("claim_status")
        elif re.search(r"\b(policy|coverage)\b", t):
            found.append("policy_details")
        elif re.search(r"\b(billing|bill)\b", t):
            found.append("policy_details")
    if not found and _any(t, HOLD):
        return ["hold_on"]
    if not found and _any(t, REPEAT):
        return ["repeat"]
    return found
