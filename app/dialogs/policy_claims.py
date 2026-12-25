"""Policy details and claim status dialogs.

Flow (both): tags -> auth check -> (authentication) -> fetch member data ->
business-rule gates -> snapshot -> conversational agent loop -> sentiment /
transfer check -> end (follow-up) or failover (transfer).
"""
from __future__ import annotations

from app.dialogs.common import (VALID_POLICY_STATUSES, clean_claims, clean_policy, ensure_member_data,
                                is_special_risk, set_first_input, today_spoken)
from app.engine.core import Ctx, Dialog
from app.llm.offline import AgentTurn

AGENT_INTERRUPTS = ("repeat", "hold")
TRANSFER_REASONS = {"not_sufficient_funds_reason", "live_agent_transfer", "out_of_scope_transfer",
                    "billing_inquiry_transfer"}
TRANSFER_MSG = ("I'm sorry, I can't help with your request here. Please let me transfer you to one of our "
                "representatives to help assist with what you need. Thank you!")
MULTI_MSG = ("It seems like you have more than one policy with us. Please let me transfer you to one of our "
             "representatives to help assist with what you need. Thank you!")
GROUP_MSG = ("It looks like you have a group policy with us. Please let me transfer you to one of our "
             "representatives to help assist with what you need. Thank you!")
NO_CLAIM_MSG = ("If you recently submitted a claim, please allow some additional time for it to display in the "
                "portal. Your documents go through a careful verification and scanning process to keep your "
                "information accurate and secure. Claims sent by mail will take longer due to postal delivery and "
                "processing. Thank you for your patience.")


class _AgentLoopDialog(Dialog):
    """Common pieces: auth gate, transfer helper and the agent loop."""
    flow = ""
    default_utterance = ""

    def s_start(self, ctx: Ctx, d: dict, text):
        ctx.session.visit(self.flow)
        d["utterance"] = set_first_input(ctx, d, self.flow.replace(" ", "")) or self.default_utterance
        if ctx.vars.get("userAuth"):
            ctx.goto("load")
        else:
            ctx.call("authentication", then="after_auth")

    def s_after_auth(self, ctx: Ctx, d: dict, text):
        if d.get("_result", {}).get("auth"):
            ctx.goto("load")
        else:
            ctx.finish()

    def transfer(self, ctx: Ctx, reason: str, message: str | None = None, skip_question: bool = False) -> None:
        ctx.vars["agentTransferReason"] = reason
        ctx.session.tag(self.flow, reason)
        if skip_question:
            ctx.vars["skipAgentQuestion"] = True
        ctx.say(message)
        ctx.call("failover", then="done")

    def s_done(self, ctx: Ctx, d: dict, text):
        ctx.finish()

    def start_loop(self, ctx: Ctx, d: dict, snapshot: str) -> None:
        d["history"] = [{"role": "user", "content": d["utterance"]}, {"role": "assistant", "content": snapshot}]
        d["state"] = {"today": today_spoken()}
        ctx.ask("agent_turn", snapshot, interrupts=AGENT_INTERRUPTS)

    def agent(self, ctx: Ctx, d: dict) -> AgentTurn:
        raise NotImplementedError

    def s_agent_turn(self, ctx: Ctx, d: dict, text: str):
        d["history"].append({"role": "user", "content": text or "(no response)"})
        turn = self.agent(ctx, d)
        d["history"].append({"role": "assistant", "content": turn.bot or "Okay."})
        if turn.conv_status != "ended":
            ctx.ask("agent_turn", turn.bot or "What else would you like to know?", interrupts=AGENT_INTERRUPTS)
            return
        # sentiment / transfer check (src_sentiment_check)
        if turn.user_sentiment == "frustration":
            ctx.vars["agentTransferReason"] = f"{self.flow} - User Frustrated"
            self.transfer(ctx, ctx.vars["agentTransferReason"], turn.bot, skip_question=True)
        elif turn.transfer_reason in TRANSFER_REASONS:
            reason = f"{self.flow} - {turn.transfer_reason}"
            if turn.transfer_reason == "live_agent_transfer":
                ctx.vars["TRANSFER_REASON_CODE"] = "EXPLICIT_AGENT_TRANSFER"
                self.transfer(ctx, reason)
            else:
                self.transfer(ctx, reason, turn.bot, skip_question=True)
        else:
            ctx.say(turn.bot)
            ctx.finish(next_intent=turn.next_intent, utterance=text)


class PolicyDetails(_AgentLoopDialog):
    name = "policy_details"
    flow = "Policy"
    default_utterance = "I would like my policy details."

    def s_load(self, ctx: Ctx, d: dict, text):
        v = ensure_member_data(ctx)
        policies = v.get("policyData") or []
        if v.get("policyStatus") == "not_found" or not policies:
            self.transfer(ctx, "Policy - Not Found")
            return
        if v.get("isMultiPolicy"):
            self.transfer(ctx, "Policy - Multi Policy", MULTI_MSG, skip_question=True)
            return
        policy = policies[0]
        if is_special_risk(policy):
            self.transfer(ctx, "Policy - Group Policy", GROUP_MSG, skip_question=True)
            return
        if policy.get("status") not in VALID_POLICY_STATUSES:
            # Cancelled / Draft / Pending / Suspended / Expired -> straight to failover
            self.transfer(ctx, f"Policy - Status is {policy.get('status')}")
            return
        cleaned = clean_policy(policy, v.get("nsfPayment") or [])
        d["policy"] = cleaned
        d["terminated"] = policy["status"] == "Terminated"
        v["UpdatedpolicyData"] = cleaned
        if d["terminated"]:
            snap = ctx.brain.terminated_snapshot(cleaned, d["utterance"], ctx.brand)
            if snap.get("is_transfer"):
                self.transfer(ctx, "Policy - Terminated Policy Missing Fields", snap.get("bot") or TRANSFER_MSG,
                              skip_question=True)
                return
            self.start_loop(ctx, d, snap.get("bot") or "")
        else:
            self.start_loop(ctx, d, ctx.brain.policy_snapshot(cleaned, d["utterance"], ctx.brand))

    def agent(self, ctx: Ctx, d: dict) -> AgentTurn:
        return ctx.brain.policy_agent(d["policy"], d["history"], d["state"], d.get("terminated", False), ctx.brand)


class ClaimStatus(_AgentLoopDialog):
    name = "claim_status"
    flow = "Claim"
    default_utterance = "I would like to know the status of my claim."

    def s_load(self, ctx: Ctx, d: dict, text):
        v = ensure_member_data(ctx)
        if v.get("policyStatus") == "not_found":
            self.transfer(ctx, "Claim - Policy Not Found")
            return
        if v.get("claimsStatus") == "not_found":
            ctx.say(NO_CLAIM_MSG)
            ctx.finish()
            return
        policies = v.get("policyData") or []
        policy = policies[0] if policies else {}
        if v.get("isMultiPolicy") or v.get("policyStatus") == "empty":
            self.transfer(ctx, "Claim - Multi policy" if v.get("isMultiPolicy") else "Claim",
                          MULTI_MSG if v.get("isMultiPolicy") else TRANSFER_MSG, skip_question=True)
            return
        if is_special_risk(policy):
            self.transfer(ctx, "Claim - Group policy", GROUP_MSG, skip_question=True)
            return
        if policy.get("line_Of_Business") == "L":
            self.transfer(ctx, "Life Policy Claim Request")
            return
        claims = clean_claims(v.get("claimsData") or [], ctx.website)
        if not claims:
            ctx.vars["agentTransferReason"] = "Claim-No Claim Data"
            ctx.say(NO_CLAIM_MSG)
            ctx.finish()
            return
        if policy.get("status") in ("Pending", "Suspended"):
            self.transfer(ctx, f"Claim - Policy {policy.get('status')}")
            return
        d["claims"] = claims
        v["UpdatedClaimsData"] = claims
        v["TotalClaimsCount"] = len(claims)
        self.start_loop(ctx, d, ctx.brain.claim_snapshot(claims, d["utterance"], today_spoken(), ctx.brand))

    def agent(self, ctx: Ctx, d: dict) -> AgentTurn:
        return ctx.brain.claim_agent(d["claims"], d["history"], d["state"], ctx.brand)
