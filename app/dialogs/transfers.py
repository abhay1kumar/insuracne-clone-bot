"""Transfer-related dialogs.

make_payment / cancel_policy / healthcare_provider / direct_agent all end in the
failover handler, which checks call-center status, the Wednesday closure window
and hours of operation before transferring (or ends the call when closed).
"""
from __future__ import annotations

from app.dialogs.common import set_first_input
from app.engine.core import Ctx, Dialog
from app.nlu import faq as faq_kb
from app.nlu import patterns as P
from app.utils import hours, speech


class _ToFailover(Dialog):
    def s_done(self, ctx: Ctx, d: dict, text):
        ctx.finish()


class MakePayment(_ToFailover):
    name = "make_payment"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Make Payment")
        utterance = set_first_input(ctx, d, "MakePayment")
        ctx.vars["agentTransferReason"] = "Make Payment"
        if faq_kb.is_payment_faq(utterance):
            ctx.vars["TRANSFER_REASON_CODE"] = "EXPLICIT_AGENT_TRANSFER"
            ctx.vars["faqTrigger"] = True
            ctx.ask("faq_confirm", faq_kb.PAYMENT_FAQ_ANSWER.format(website=ctx.website))
            return
        ctx.say("No problem. Let us switch to payments.")
        ctx.vars["intent"] = "payment"
        ctx.vars["agentTransferReason"] = "MakePayment - User Requested"
        ctx.call("failover", then="done")

    def s_faq_confirm(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            ctx.vars["agentTransferReason"] = "MakePayment - FAQ Confirmed"
            ctx.call("failover", then="done")
        elif yn == "no":
            ctx.vars.pop("TRANSFER_REASON_CODE", None)
            ctx.finish()
        else:
            ctx.ask("faq_confirm", "Would you like me to transfer you to a representative to make a payment? Please say yes or no.")


class CancelPolicy(_ToFailover):
    name = "cancel_policy"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Cancel Policy")
        set_first_input(ctx, d, "CancelPolicy")
        ctx.say("I understand you would like to discuss cancelling your policy. To make sure this is handled correctly, "
                "I need to connect you with one of our specialists who can assist you with that process.")
        ctx.vars["intent"] = "cancel"
        ctx.vars["agentTransferReason"] = "Cancel Policy"
        ctx.call("failover", then="done")


class HealthcareProvider(_ToFailover):
    name = "healthcare_provider"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Healthcare Provider")
        set_first_input(ctx, d, "Provider")
        ctx.say("It sounds like you are calling as a healthcare provider. This specific line is for policy holders, "
                "but I can certainly get you to the right place. I am transferring you to our Provider Support team now.")
        ctx.vars["intent"] = "provider"
        ctx.vars["agentTransferReason"] = "Provider"
        ctx.call("failover", then="done")


class DirectAgent(_ToFailover):
    name = "direct_agent"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Direct Agent Assistance")
        ctx.vars["TRANSFER_REASON_CODE"] = "EXPLICIT_AGENT_TRANSFER"
        ctx.vars["agentTransferReason"] = "User Initiated Agent Transfer"
        ctx.call("failover", then="done")


# ---------------------------------------------------------------------------
REBUTTAL = {
    "unidentified_intent": ("I am sorry I can't help with your request here. Please let me transfer you to one of our "
                            "representatives to help assist with what you need. Would you like me to transfer you?"),
    "multi_user_profile": ("I am sorry I can't help with your request here. Please let me transfer you to one of our "
                           "representatives to help assist with what you need. Would you like me to transfer you?"),
    "auth_failed": ("I am sorry I can't help with your request here. Please let me transfer you to one of our "
                    "representatives to help assist with what you need. Would you like me to transfer you?"),
    "explicit_agent_transfer": "Sure. I can transfer you to a live representative. Would you like me to transfer you?",
}
REBUTTAL_DEFAULT = ("I can connect you to our customer service specialist who can help you with this. There may be a "
                    "wait time before they are available. Would you like me to transfer you?")


class Failover(Dialog):
    """Handles every transfer: call-center status, closures, business hours, then the queue."""
    name = "failover"

    def s_start(self, ctx: Ctx, d: dict, text):
        s, v = ctx.session, ctx.vars
        s.visit("Failover Handler")
        s.tag("AgentTransferReason", v.get("agentTransferReason") or "No Reason Defined")
        v["authRetryCounter"] = 0
        v["dob_counter"] = 0
        mode = ctx.vars.get("_office_mode") or ctx.settings.office_hours_mode

        status = ctx.backend.call_center_status()
        if status.get("status") == "closed":
            s.tag("FailoverStep", "Call Center Closed")
            ctx.say(self._portal_msg(ctx))
            self._goodbye(ctx)
            return
        if mode == "auto" and hours.in_closure_window(tz_name=ctx.settings.business_timezone):
            s.tag("FailoverStep", "Scheduled Wednesday Closure")
            ctx.say(f"Thank you for calling {ctx.brand}. Our customer service department is closed on Wednesday from "
                    "12 P M to 1 P M Central Time. You can also access policy information and claim status through "
                    f"our customer portal at {ctx.website} by clicking the Policy Login button in the top right corner.")
            self._goodbye(ctx)
            return
        if mode == "open":
            is_open, msg = True, "We are open."
        elif mode == "closed":
            is_open, msg = False, "We are currently outside of our service hours."
        else:
            is_open, msg = hours.check_office_open(ctx.backend.hours_of_operation())
        v["isOfficeOpen"] = is_open
        v["formattedHoopMessage"] = msg
        s.tag("OfficeStatus", "Open" if is_open else "Closed")

        if not is_open:
            ctx.say(self._portal_msg(ctx))
            self._goodbye(ctx)
            return
        code = str(v.get("TRANSFER_REASON_CODE") or "").lower()
        if v.get("intent") in ("cancel", "provider") or v.get("skipAgentQuestion"):
            ctx.goto("transfer")
        elif code == "explicit_agent_transfer":
            ctx.say("Sure. Please wait while I transfer you to a live representative.")
            ctx.goto("transfer")
        else:
            ctx.ask("rebuttal", REBUTTAL.get(code, REBUTTAL_DEFAULT), interrupts=("repeat", "hold"))

    def s_rebuttal(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes" or P.has(text, "AGENT"):
            ctx.say("Okay, please hold while I transfer your call.")
            ctx.goto("transfer")
        elif yn == "no":
            ctx.session.tag("FailoverStep", "Transfer Declined")
            ctx.vars.pop("TRANSFER_REASON_CODE", None)
            ctx.vars.pop("skipAgentQuestion", None)
            ctx.say("Okay, no problem.")
            ctx.finish(transferred=False)
        else:
            ctx.ask("rebuttal", "Sorry, would you like me to transfer you to a representative? Please say yes or no.",
                    interrupts=("repeat", "hold"))

    def s_transfer(self, ctx: Ctx, d: dict, text):
        v = ctx.vars
        v["callWasTransferred"] = True
        ctx.session.visit("Agent Transfer")
        number = transfer_queue(ctx)
        v["transferQueue"] = number
        if not ctx.backend.call_center_status().get("agents_available", True):
            ctx.call("no_agents", then="after_no_agents", queue=number)
            return
        ctx.transfer(number)

    def s_after_no_agents(self, ctx: Ctx, d: dict, text):
        ctx.finish(transferred=False)

    def _portal_msg(self, ctx: Ctx) -> str:
        return ("Sorry, it looks like I'm having trouble getting you what you need. Please visit our customer portal to "
                f"handle your request. It can be accessed by visiting {ctx.website} or clicking policy login in the top "
                "navigation. Thank you and have a great day!")

    def _goodbye(self, ctx: Ctx) -> None:
        ctx.hangup(f"Thank you for calling {ctx.brand}.", reason="office_closed")


def transfer_queue(ctx: Ctx) -> str:
    """Pick the transfer queue from the intent and the line."""
    s, v = ctx.settings, ctx.vars
    lob = v.get("lob") or ctx.session.lob
    if v.get("intent") == "cancel":
        return s.queue_conservation
    if v.get("intent") == "provider":
        return s.queue_provider
    line = s.lob(lob)
    if line:
        return line.service_queue
    return s.queue_unauthenticated


# ---------------------------------------------------------------------------
class NoAgents(Dialog):
    """'No agents available' experience: offer a callback, then an SMS chat link, else queue."""
    name = "no_agents"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("No Agents Available")
        ctx.ask("offer_callback", "All of our representatives are currently assisting other callers. Would you like "
                "us to call you back when an agent is available, instead of waiting on hold?")

    def s_offer_callback(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            ctx.call("callback", then="end")
        elif yn == "no":
            ctx.ask("offer_chat", "Would you like to switch to chat? We can text you a link to chat with an agent.")
        else:
            ctx.ask("offer_callback", "Would you like a call back? Please say yes or no.")

    def s_offer_chat(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            ctx.call("deflection", then="end")
        elif yn == "no":
            ctx.transfer(d["queue"], "Okay, please stay on the line and the next available representative will be with you.")
        else:
            ctx.ask("offer_chat", "Would you like us to text you a chat link? Please say yes or no.")

    def s_end(self, ctx: Ctx, d: dict, text):
        ctx.finish()


class CallbackConfirmation(Dialog):
    """Confirm the number to call the caller back on."""
    name = "callback"
    MAX_RETRIES = 2

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Callback Number Confirmation")
        caller = ctx.session.caller
        if caller and len(speech.extract_digits(caller)) >= 10:
            ctx.ask("verify", f"We will call you back at the number you're calling from, {speech.spell_phone(caller)}. "
                    "Press 1 if this number is correct, or press 2 to enter a different number.", mode="any", max_digits=1)
        else:
            ctx.goto("manual")

    def s_verify(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            ctx.goto("confirm", ctx.session.caller)
        elif yn == "no":
            ctx.goto("reject")
        else:
            ctx.goto("start")

    def s_reject(self, ctx: Ctx, d: dict, text):
        d["retries"] = d.get("retries", 0) + 1
        if d["retries"] > self.MAX_RETRIES:
            d["fallback"] = True
            ctx.goto("confirm", ctx.session.caller)
        else:
            ctx.goto("manual")

    def s_manual(self, ctx: Ctx, d: dict, text):
        ctx.ask("entered", "Please say or enter your complete mobile number including the area code.",
                mode="any", max_digits=11)

    def s_entered(self, ctx: Ctx, d: dict, text: str):
        digits = speech.extract_digits(text)
        if len(digits) < 10:
            ctx.ask("entered", "Sorry, that doesn't look like a valid phone number. Please say or enter your complete "
                    "mobile number including the area code.", mode="any", max_digits=11)
            return
        d["entered"] = digits
        ctx.ask("confirm_entered", f"You entered {speech.spell_phone(digits)}. Press 1 if correct, or press 2 to "
                "re-enter the number.", mode="any", max_digits=1)

    def s_confirm_entered(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            ctx.goto("confirm", d["entered"])
        else:
            ctx.goto("reject")

    def s_confirm(self, ctx: Ctx, d: dict, number: str | None):
        if not number:
            ctx.hangup("Sorry, we're unable to capture a callback number. Please call us again later. Goodbye.")
            return
        ctx.backend.schedule_callback(number, ctx.session.id, ctx.vars.get("agentTransferReason") or "")
        ctx.vars["callbackNumber"] = number
        if d.get("fallback"):
            ctx.hangup("Sorry, we're unable to capture the number you entered. We will call you back on the current "
                       "number. Goodbye.", reason="callback_scheduled")
        else:
            ctx.hangup(f"Thank you. We will call you back at {speech.spell_phone(number)} as soon as an agent becomes "
                       "available. You may now disconnect.", reason="callback_scheduled")


class Deflection(Dialog):
    """Deflection: text the caller a chat link."""
    name = "deflection"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Deflection")
        ctx.ask("number", "Please provide your mobile phone number and we'll send you a link to chat with our agent.",
                mode="any", max_digits=11)

    def s_number(self, ctx: Ctx, d: dict, text: str):
        digits = speech.extract_digits(text)
        if len(digits) < 10:
            ctx.ask("number", "Sorry, that phone number seems invalid. Please say or enter your ten digit mobile number.",
                    mode="any", max_digits=11)
            return
        d["number"] = digits
        ctx.ask("confirm", f"You have entered {speech.spell_phone(digits)}. Please press 1 to confirm or 2 to modify.",
                mode="any", max_digits=1)

    def s_confirm(self, ctx: Ctx, d: dict, text: str):
        if P.yes_no(text) != "yes":
            ctx.ask("number", "Okay. Please say or enter your mobile number again.", mode="any", max_digits=11)
            return
        result = ctx.backend.send_sms(d["number"], f"{ctx.brand}: continue your conversation with an agent here: "
                                                    f"https://chat.example/{ctx.session.id}")
        if result.get("status") == "SUCCESS":
            ctx.hangup("Thank you for providing your phone number. You will receive a message with a link to continue "
                       "the conversation. Your call will now be disconnected. Thank you for calling.", reason="deflected")
        else:
            ctx.ask("number", "Sorry, we couldn't send the message. Please say or enter your mobile number again.",
                    mode="any", max_digits=11)
