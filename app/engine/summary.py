"""End-of-call summary (runs when the call ends).

Builds normalizedCallData, asks the brain for a structured summary (retrying
once when empty) and posts it to the backend.
"""
from __future__ import annotations

import logging
import time

from app.engine.core import Session
from app.nlu import patterns as P

log = logging.getLogger(__name__)


def normalized_call_data(session: Session, settings) -> dict:
    v = session.vars
    auth = v.get("auth_profile") if isinstance(v.get("auth_profile"), dict) else {}
    fb = v.get("feedBack") or {}
    dob = str(auth.get("dateOfBirth") or "")
    seconds = int(time.time() - session.started_at)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    lob = settings.lob(v.get("lob_before_unauth") or session.lob)
    caller_turns = [t["text"] for t in session.transcript if t["role"] == "caller"]
    negative = sum(1 for t in caller_turns if P.has(t, "PROFANITY") or P.has(t, "FRUSTRATION"))
    if negative >= 2:
        sentiment, reason = "Negative", "Caller expressed strong frustration or used hostile language."
    elif negative == 1:
        sentiment, reason = "Neutral", "Caller showed mild frustration but not strong negativity."
    elif fb.get("rating", 0) >= 4:
        sentiment, reason = "Positive", "Caller gave a positive rating at the end of the call."
    else:
        sentiment, reason = "Neutral", "No strong emotional signals detected."
    return {
        "name": f"{auth.get('firstName', '')} {auth.get('lastName', '')}".strip() or "N/A",
        "dob": f"{dob[4:6]}-{dob[6:8]}-{dob[:4]}" if len(dob) == 8 else "N/A",
        "last4SSN": auth.get("last4SSN") or "N/A",
        "zip": auth.get("zip") or "N/A",
        "authenticated": v.get("userAuth") is True,
        "Call Duration": f"{h:02d}:{m:02d}:{s:02d}",
        "isMultiPolicy": v.get("isMultiPolicy") is True,
        "isMultiClaims": v.get("isMultiClaims") is True,
        "isReturningUser": False,
        "rating": fb.get("rating") or "N/A",
        "ratingSource": fb.get("rating_source") or "N/A",
        "firstUserInput": v.get("firstUserInput") or "N/A",
        "finalSentiment": sentiment,
        "sentimentReason": reason,
        "faqTrigger": bool(v.get("faqTrigger")),
        "callWasTransferred": bool(v.get("callWasTransferred")),
        "transferReason": v.get("agentTransferReason") or "",
        "companyCode": (v.get("userCompanyCode") or (lob.company_code if lob else "")).strip(),
        "flows": [p for p in session.path if p not in ("Welcome",)],
    }


def finalize(session: Session, brain, backend, settings) -> str:
    """Generate + post the call summary once per session."""
    if session.summary is not None:
        return session.summary
    session.status = "ended"
    data = normalized_call_data(session, settings)
    transcript = session.redacted_transcript()
    summary = ""
    for _ in range(2):  # src_validate_and_retry_call_summary: retry once if empty
        summary = (brain.call_summary(data, transcript) or "").strip()
        if summary:
            break
    summary = summary or "NA"
    session.summary = summary
    policy = (session.vars.get("policyData") or [{}])[0].get("policy") if session.vars.get("policyData") else None
    payload = {
        "summary": summary[:3000],
        "externalId": session.id,
        "phoneNumber": session.caller or "NA",
        "policyNumber": policy or "NA",
        "callWasTransferred": data["callWasTransferred"],
        "companyCode": data["companyCode"],
        "endReason": session.end_reason,
        "conversationPath": " --> ".join(session.path),
        "tags": session.tags,
        "transcript": transcript,
        "normalizedCallData": data,
    }
    try:
        backend.save_call_summary(payload)
    except Exception as exc:  # never let reporting break the call flow
        log.error("posting call summary failed: %s", exc)
    return summary
