"""Welcome, follow-up ("anything else?") and feedback dialogs."""
from __future__ import annotations

from datetime import datetime

from app.dialogs.common import route_utterance
from app.engine.core import Ctx, Dialog
from app.nlu import patterns as P

NOMATCH = ("I am sorry, I didn't quite catch that. If you need help, you can ask for policy details, "
           "billing information, or claim status.")


def _handle_conversation_intent(ctx: Ctx, d: dict, route, step: str, nomatch_prompt: str) -> None:
    ci = route.conversation_intent
    if ci == "goodbye":
        ctx.start_root("feedback")
    elif ci == "repeat":
        ctx.ask(step, ctx.session.last_prompt, interrupts=())
    elif ci == "hold_on":
        ctx.ask(step, None, interrupts=())
        ctx.frame["ask"]["on_hold"] = True
        ctx.frame["ask"]["prompt"] = ctx.session.last_prompt
        ctx.say("Sure, take your time. Please let me know once you are ready.")
    else:
        d["nomatch"] = d.get("nomatch", 0) + 1
        if d["nomatch"] >= 3:
            ctx.vars["TRANSFER_REASON_CODE"] = "unidentified_intent"
            ctx.vars["agentTransferReason"] = "Unidentified Intent"
            ctx.session.visit("Fallback Task")
            ctx.call("failover", then="after_failover")
        else:
            ctx.ask(step, nomatch_prompt, interrupts=())


class Welcome(Dialog):
    name = "welcome"

    def s_start(self, ctx: Ctx, d: dict, text):
        v = ctx.vars
        v.update(rertyCounter=0, authRetryCounter=0, dob_counter=0, name_counter=0, primaryAuth_counter=0)
        v["currentDate"] = datetime.now().isoformat(timespec="seconds")
        v["lob"] = ctx.session.lob
        ctx.session.visit("Welcome")
        ctx.session.tag("Lob", ctx.session.lob)
        greeting = (f"Hello! I am a {ctx.brand} Virtual Assistant. I am able to help with policy and claims information "
                    "as well as answer other common questions. If at any time you need to speak to a real person and "
                    "you've called during our normal business hours, just say, Live Representative, and I will transfer "
                    "you to our customer service team. Now, please tell me in your own words, how can I help you today?")
        ctx.ask("input", greeting, interrupts=(),
                timeout_prompt="I am sorry, I did not quite catch that. Are you calling about your policy or claims?",
                hints=["policy details", "claim status", "make a payment", "representative"])

    def s_input(self, ctx: Ctx, d: dict, text: str):
        ctx.vars.setdefault("firstUserInput", text)
        ctx.vars["lastUtterance"] = text
        handled, route = route_utterance(ctx, text)
        if not handled:
            _handle_conversation_intent(ctx, d, route, "input", NOMATCH)

    def s_after_failover(self, ctx: Ctx, d: dict, text):
        ctx.finish()


class FollowUp(Dialog):
    """'Is there anything else I can help you with today?'"""
    name = "follow_up"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.ask("input", "Is there anything else I can help you with today?", interrupts=())

    def s_input(self, ctx: Ctx, d: dict, text: str):
        ctx.vars["lastUtterance"] = text
        handled, route = route_utterance(ctx, text)
        if handled:
            return
        if route.conversation_intent == "affirm":
            ctx.ask("open", "How can I help you?", interrupts=())
            return
        _handle_conversation_intent(ctx, d, route, "input", NOMATCH)

    def s_open(self, ctx: Ctx, d: dict, text: str):
        ctx.vars["lastUtterance"] = text
        handled, route = route_utterance(ctx, text)
        if not handled:
            if route.conversation_intent == "affirm":
                route.conversation_intent = None
            _handle_conversation_intent(ctx, d, route, "open", NOMATCH)

    def s_after_failover(self, ctx: Ctx, d: dict, text):
        ctx.start_root("feedback")


class Feedback(Dialog):
    name = "feedback"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Feedback")
        ctx.ask("rating", "Please rate your experience from 1 to 5, and do you have any feedback for us?",
                mode="any", max_digits=1, interrupts=("repeat",), timeout_step="rating")

    def s_rating(self, ctx: Ctx, d: dict, text: str | None):
        if text:
            fb = ctx.brain.extract_feedback(text)
            ctx.vars["feedBack"] = fb
            ctx.session.tag("FeedbackRating", str(fb.get("rating")))
        ctx.hangup(f"Thank you for calling {ctx.brand}. Have a great day!")


__all__ = ["Welcome", "FollowUp", "Feedback", "P"]
