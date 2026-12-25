"""Authentication: DOB -> ZIP -> last-4 SSN -> member lookup -> spoken-name match.

Retry limits: 3 date-of-birth attempts, 2 primary-detail attempts, 2 name attempts,
3 verification rounds; each failure path has its own transfer reason.
"""
from __future__ import annotations

from app.engine.core import Ctx, Dialog
from app.nlu import patterns as P
from app.utils import speech

AUTH_INTERRUPTS = ("repeat", "hold", "agent")


class Authentication(Dialog):
    name = "authentication"

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit("Authentication")
        if ctx.vars.get("userAuth"):
            ctx.finish(auth=True)
            return
        ctx.say("Sure, I can help you with that. To access your account I will need to verify your information first.")
        ctx.goto("ask_dob")

    # ---- guard for "I don't know" / refusals -----------------------------
    def _guard(self, ctx: Ctx, d: dict, text: str, step: str, question: str) -> bool:
        if P.has(text, "DONT_KNOW") and not any(ch.isdigit() for ch in text):
            ctx.vars["agentTransferReason"] = "Authentication - Missing Information"
            ctx.goto("unauth_transfer")
            return True
        if P.has(text, "REFUSE"):
            d["refusals"] = d.get("refusals", 0) + 1
            ctx.session.tag("Interaction", "Refuse_to_answer")
            if d["refusals"] >= 2:
                ctx.vars["agentTransferReason"] = "Authentication - Caller Declined Verification"
                ctx.goto("unauth_transfer")
            else:
                ctx.say(ctx.brain.reassure(question))
                ctx.goto(step)
            return True
        return False

    # ---- date of birth ---------------------------------------------------
    def s_ask_dob(self, ctx: Ctx, d: dict, text):
        if ctx.vars.get("dob_counter", 0) == 0:
            prompt = "Please say your date of birth including the month, day, and year."
        else:
            prompt = ("Hmm, it looks like we may need to try that again. Please provide your date of birth. "
                      "For example: January first, nineteen ninety.")
        ctx.ask("dob", prompt, mode="any", max_digits=8, interrupts=AUTH_INTERRUPTS,
                timeout_prompt="Sorry, I did not hear you. Please say or enter your date of birth as month, day, and year.")

    def s_dob(self, ctx: Ctx, d: dict, text: str):
        if self._guard(ctx, d, text, "ask_dob", "date of birth"):
            return
        result = ctx.brain.parse_dob(text)
        if result.get("status") == "valid" and result.get("dob"):
            d["dob"] = result["dob"]
            ctx.session.tag("AuthStep", "DOB Parsed")
            ctx.goto("ask_zip")
            return
        ctx.vars["dob_counter"] = ctx.vars.get("dob_counter", 0) + 1
        ctx.session.tag("AuthStep", "DOB Invalid")
        if ctx.vars["dob_counter"] >= 3:
            ctx.vars["agentTransferReason"] = "Authentication - Multiple DOB Attempts"
            ctx.goto("unauth_transfer")
        else:
            ctx.goto("ask_dob")

    # ---- zip ---------------------------------------------------------------
    def s_ask_zip(self, ctx: Ctx, d: dict, text):
        prompt = ("Thank you. Now, please say or enter your five-digit zip code." if not d.get("zip_err")
                  else "Hmm, it looks like we may need to try that again. Please provide exactly five numbers for your ZIP code.")
        ctx.ask("zip", prompt, mode="any", max_digits=5, interrupts=AUTH_INTERRUPTS,
                timeout_prompt="I'm sorry, I couldn't quite catch that. I need a five-digit zip code to look up your account.")

    def s_zip(self, ctx: Ctx, d: dict, text: str):
        if self._guard(ctx, d, text, "ask_zip", "zip code"):
            return
        digits = speech.extract_digits(text)
        if len(digits) == 5:
            d["zip"] = digits
            d.pop("zip_err", None)
            ctx.goto("ask_ssn")
            return
        d["zip_err"] = d.get("zip_err", 0) + 1
        if d["zip_err"] >= 3:
            ctx.vars["agentTransferReason"] = "Authentication - Invalid ZIP"
            ctx.goto("unauth_transfer")
        else:
            ctx.goto("ask_zip")

    # ---- ssn -------------------------------------------------------------
    def s_ask_ssn(self, ctx: Ctx, d: dict, text):
        prompt = ("Please say or enter the last four digits of your Social Security number." if not d.get("ssn_err")
                  else "Hmm, it looks like we may need to try that again. Please provide exactly four numbers for the "
                       "last four digits of your Social Security number.")
        ctx.ask("ssn", prompt, mode="any", max_digits=4, interrupts=AUTH_INTERRUPTS,
                timeout_prompt="I didn't quite catch that. Please say just the last four digits of your social.")

    def s_ssn(self, ctx: Ctx, d: dict, text: str):
        if self._guard(ctx, d, text, "ask_ssn", "last four digits of your social security number"):
            return
        digits = speech.extract_digits(text)
        if len(digits) != 4:
            d["ssn_err"] = d.get("ssn_err", 0) + 1
            if d["ssn_err"] >= 3:
                ctx.vars["agentTransferReason"] = "Authentication - Invalid SSN"
                ctx.goto("unauth_transfer")
            else:
                ctx.goto("ask_ssn")
            return
        d["ssn"] = digits
        d.pop("ssn_err", None)
        ctx.goto("lookup")

    # ---- member lookup ----------------------------------------------------
    def s_lookup(self, ctx: Ctx, d: dict, text):
        lob = ctx.settings.lob(ctx.session.lob)
        company = lob.company_code if lob else ctx.settings.lob_a.company_code
        users = [u for u in ctx.backend.lookup_members(d["dob"], d["zip"], d["ssn"])
                 if str(u.get("companY_CODE", "")).strip() == company]
        if len(users) == 1:
            u = users[0]
            ctx.vars["auth_profile"] = u
            ctx.vars["userCompanyCode"] = u.get("companY_CODE", "")
            d["firstName"], d["lastName"] = u["firstName"], u["lastName"]
            ctx.session.tag("AuthStep", "Primary Auth Passed")
            ctx.goto("ask_name")
        elif not users:
            ctx.vars["auth_profile"] = "NA"
            ctx.vars["primaryAuthfail"] = True
            ctx.session.tag("AuthStep", "UnableToFindAccount")
            ctx.ask("confirm_primary",
                    "I am having trouble finding you in the system. Just to confirm, I have your date of birth as "
                    f"{speech.date_readable(d['dob'])}, zip as {speech.spell_digits(d['zip'])}, and the last four "
                    f"digits of your social as {speech.spell_digits(d['ssn'])}. Please say yes to confirm or no to try again.",
                    interrupts=AUTH_INTERRUPTS)
        else:
            ctx.vars["auth_profile"] = "multi"
            ctx.vars["TRANSFER_REASON_CODE"] = "MULTI_USER_PROFILE"
            ctx.session.tag("AuthStep", "Multiple Profiles")
            ctx.goto("unauth_transfer")

    def s_confirm_primary(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            ctx.vars["agentTransferReason"] = "Authentication - Account Not Found"
            ctx.goto("unauth_transfer")
        elif yn == "no":
            ctx.vars["primaryAuth_counter"] = ctx.vars.get("primaryAuth_counter", 0) + 1
            if ctx.vars["primaryAuth_counter"] >= 2:
                ctx.goto("unauth_transfer")
            else:
                for k in ("dob", "zip", "ssn"):
                    d.pop(k, None)
                ctx.vars["dob_counter"] = 0
                ctx.goto("ask_dob")
        else:
            ctx.ask("confirm_primary", "Sorry, please say yes if that information is correct, or no to try again.",
                    interrupts=AUTH_INTERRUPTS)

    # ---- name match --------------------------------------------------------
    def s_ask_name(self, ctx: Ctx, d: dict, text):
        if ctx.vars.get("name_counter", 0) > 0:
            prompt = "Let's try that again. Please spell your first and last name slowly, one letter at a time."
        else:
            prompt = "Lastly, please say your first and last name as it appears on your policy."
        ctx.ask("name", prompt, interrupts=AUTH_INTERRUPTS,
                timeout_prompt="I'm sorry, I didn't hear you. Please say your first and last name.")

    def s_name(self, ctx: Ctx, d: dict, text: str):
        if self._guard(ctx, d, text, "ask_name", "your name"):
            return
        result = ctx.brain.match_name(text, d["firstName"], d["lastName"])
        ctx.vars["match"] = result
        if result.get("is_match"):
            ctx.vars["userAuth"] = True
            ctx.session.tag("AuthStep", "Authenticated")
            ctx.say("Thank you, I found your account.")
            ctx.finish(auth=True)
            return
        ctx.vars["userAuth"] = False
        spelled = speech.triplet_dots(result.get("user_name") or text)
        ctx.session.tag("AuthStep", "AccountNotFoundNameSpellingRequested")
        ctx.ask("confirm_name", f"Sorry, just to confirm, your name is spelled as {spelled}?",
                interrupts=AUTH_INTERRUPTS)

    def s_confirm_name(self, ctx: Ctx, d: dict, text: str):
        yn = P.yes_no(text)
        if yn == "yes":
            # Name was heard correctly but does not match -> start over (src_error_counter)
            for k in ("dob", "zip", "ssn", "firstName", "lastName"):
                d.pop(k, None)
            ctx.vars["dob_counter"] = 0
            ctx.vars["authRetryCounter"] = ctx.vars.get("authRetryCounter", 0) + 1
            if ctx.vars["authRetryCounter"] >= 3:
                ctx.goto("unauth_transfer")
            else:
                ctx.say("I'm sorry, I wasn't able to verify those details. Let's start again.")
                ctx.goto("ask_dob")
        elif yn == "no":
            ctx.vars["name_counter"] = ctx.vars.get("name_counter", 0) + 1
            if ctx.vars["name_counter"] >= 2:
                ctx.goto("unauth_transfer")
            else:
                ctx.goto("ask_name")
        else:
            ctx.ask("confirm_name", "Please say yes or no.", interrupts=AUTH_INTERRUPTS)

    # ---- failure -----------------------------------------------------------
    def s_unauth_transfer(self, ctx: Ctx, d: dict, text):
        v = ctx.vars
        # Failed verification routes the call to the unauthenticated queue.
        v["lob_before_unauth"] = ctx.session.lob
        v["lob"] = "unauth"
        if v.get("auth_profile") == "multi":
            v["TRANSFER_REASON_CODE"] = "MULTI_USER_PROFILE"
            v["agentTransferReason"] = "Authentication - Multi User Profile"
        elif v.get("authRetryCounter", 0) >= 3:
            v["agentTransferReason"] = "Authentication - Retry Limit Reached"
        elif v.get("name_counter", 0) >= 2:
            v["agentTransferReason"] = "Authentication - Name Retry Limit Reached"
        elif v.get("primaryAuth_counter", 0) >= 2:
            v["agentTransferReason"] = "Authentication - Account Not Found Retry Limit Reached"
        else:
            v.setdefault("TRANSFER_REASON_CODE", "AUTH_FAILED")
        v["agentTransferReason"] = v.get("agentTransferReason") or "Authentication"
        v["dob_counter"] = 0
        ctx.session.tag("AuthStep", v["agentTransferReason"])
        ctx.call("failover", then="failed")

    def s_failed(self, ctx: Ctx, d: dict, text):
        ctx.finish(auth=False)
