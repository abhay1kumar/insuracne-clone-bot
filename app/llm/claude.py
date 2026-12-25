"""Claude-backed brain. Every method falls back to the offline engine on failure,
so a phone call never stalls because of an LLM error."""
from __future__ import annotations

import json
import logging
import re

import anthropic

from app.config import get_settings
from app.llm import prompts
from app.llm.offline import AgentTurn, OfflineBrain, Route
from app.nlu import faq as faq_kb

log = logging.getLogger(__name__)

VALID_INTENTS = {"policy_details", "claim_status", "make_payment", "cancel_policy", "healthcare_provider", "agent_transfer"}


class LLMError(RuntimeError):
    pass


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise LLMError(f"no JSON in response: {text[:200]!r}")
        return json.loads(m.group(0))


def _public_claims(claims: list[dict]) -> list[dict]:
    """Drop internal keys; expose the spoken policy number."""
    out = []
    for c in claims:
        d = {k: v for k, v in c.items() if not k.startswith("_") and k not in ("policY_NUMBER", "policY_NUMBER_spoken")}
        d["policY_NUMBER"] = c.get("policY_NUMBER_spoken")
        out.append({k: v for k, v in d.items() if v not in (None, "")})
    return out


class ClaudeBrain(OfflineBrain):
    name = "claude"

    def __init__(self, client: anthropic.Anthropic | None = None):
        s = get_settings()
        self.model = s.claude_model
        self.effort = s.claude_effort
        self.client = client or anthropic.Anthropic(timeout=s.claude_timeout, max_retries=1)

    # ---- transport -----------------------------------------------------
    def _ask(self, system: str, messages: list[dict] | str, max_tokens: int = 4000) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise LLMError("model declined the request")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise LLMError(f"empty response (stop_reason={resp.stop_reason})")
        return text

    def _ask_json(self, system: str, messages: list[dict] | str, max_tokens: int = 4000) -> dict:
        return _extract_json(self._ask(system, messages, max_tokens))

    def _safe(self, label: str, fn, fallback):
        try:
            return fn()
        except (anthropic.APIError, LLMError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            log.warning("Claude %s failed (%s); using offline engine", label, exc)
            return fallback()

    # ---- tasks ---------------------------------------------------------
    def route(self, text: str, last_bot: str = "", brand: str = "") -> Route:
        faq_list = "\n".join(f"- {f.id}: {f.question}" for f in faq_kb.FAQS)

        def call() -> Route:
            d = self._ask_json(prompts.fill(prompts.ROUTER_SYSTEM, brand=brand or "the company", faq_list=faq_list,
                                                            last_bot=last_bot.replace('"', "'")[:400]),
                               text, max_tokens=2000)
            intents = [i for i in (d.get("intents") or []) if i in VALID_INTENTS]
            faq_id = d.get("faq_id") if d.get("faq_id") in faq_kb.FAQ_BY_ID else None
            conv = d.get("conversation_intent")
            conv = conv if conv in ("repeat", "hold_on", "refuse", "goodbye", "affirm") else None
            if d.get("fulfillment_type") == "faq" and faq_id:
                return Route(faq_id=faq_id)
            if intents:
                return Route(intents=intents)
            if faq_id:
                return Route(faq_id=faq_id)
            return Route(conversation_intent=conv)

        return self._safe("route", call, lambda: super(ClaudeBrain, self).route(text, last_bot, brand))

    def parse_dob(self, text: str) -> dict:
        offline = super().parse_dob(text)
        if offline["status"] == "valid":
            return offline  # deterministic parse wins: faster and exact

        def call() -> dict:
            d = self._ask_json(prompts.DOB_SYSTEM, f"User input to parse: {text}", max_tokens=1500)
            dob = d.get("dob")
            if d.get("status") == "valid" and isinstance(dob, str) and re.fullmatch(r"\d{8}", dob):
                check = super(ClaudeBrain, self).parse_dob(dob[4:6] + "/" + dob[6:] + "/" + dob[:4])
                if check["status"] == "valid":
                    return d
            return {"dob": None, "status": "invalid", "reasoning": d.get("reasoning", "")}

        return self._safe("parse_dob", call, lambda: offline)

    def match_name(self, spoken: str, first: str, last: str) -> dict:
        def call() -> dict:
            d = self._ask_json(prompts.NAME_MATCH_SYSTEM,
                               f'RAW_SPOKEN_INPUT = "{spoken}"\nREFERENCE_NAME = "{first} {last}"', max_tokens=2000)
            d["is_match"] = bool(d.get("is_match")) and float(d.get("overall_similarity_score", 0)) >= 0.8
            d.setdefault("user_name", spoken)
            return d

        return self._safe("match_name", call, lambda: super(ClaudeBrain, self).match_name(spoken, first, last))

    def reassure(self, question: str = "") -> str:
        return self._safe("reassure", lambda: self._ask(prompts.REASSURE_SYSTEM, f"We asked for: {question}", 1000),
                          lambda: super(ClaudeBrain, self).reassure(question))

    def policy_snapshot(self, policy: dict, first_query: str, brand: str = "") -> str:
        system = prompts.fill(prompts.POLICY_SNAPSHOT_SYSTEM, brand=brand, policy=json.dumps(policy), first_query=first_query)
        return self._safe("policy_snapshot", lambda: self._ask(system, "Give the response now.", 2000),
                          lambda: super(ClaudeBrain, self).policy_snapshot(policy, first_query, brand))

    def terminated_snapshot(self, policy: dict, first_query: str, brand: str = "") -> dict:
        system = prompts.fill(prompts.TERMINATED_SNAPSHOT_SYSTEM, brand=brand, policy=json.dumps(policy), first_query=first_query)

        def call() -> dict:
            d = self._ask_json(system, "Give the response now.", 2000)
            return {"bot": str(d.get("bot", "")), "is_transfer": bool(d.get("is_transfer")),
                    "transfer_reason": str(d.get("transfer_reason") or "")}

        return self._safe("terminated_snapshot", call,
                          lambda: super(ClaudeBrain, self).terminated_snapshot(policy, first_query, brand))

    def policy_agent(self, policy: dict, history: list[dict], state: dict, terminated: bool = False,
                     brand: str = "") -> AgentTurn:
        system = prompts.fill(prompts.POLICY_AGENT_SYSTEM, 
            brand=brand, policy=json.dumps(policy), status=policy.get("status"),
            terminated_rules=prompts.TERMINATED_EXTRA_RULES if terminated else "")
        state_note = f"\n\n(Conversation state: strikes so far = {state.get('strikes', 0)}.)"

        def call() -> AgentTurn:
            turn = AgentTurn.from_dict(self._ask_json(system + state_note, history, 3000))
            state["strikes"] = max(state.get("strikes", 0), turn.strike_count)
            return turn

        return self._safe("policy_agent", call,
                          lambda: super(ClaudeBrain, self).policy_agent(policy, history, state, terminated, brand))

    def claim_snapshot(self, claims: list[dict], first_query: str, today: str = "", brand: str = "") -> str:
        system = prompts.fill(prompts.CLAIM_SNAPSHOT_SYSTEM, brand=brand, claims=json.dumps(_public_claims(claims)),
                                                      count=len(claims), today=today, first_query=first_query)
        return self._safe("claim_snapshot", lambda: self._ask(system, "Give the response now.", 3000),
                          lambda: super(ClaudeBrain, self).claim_snapshot(claims, first_query, today, brand))

    def claim_agent(self, claims: list[dict], history: list[dict], state: dict, brand: str = "") -> AgentTurn:
        system = prompts.fill(prompts.CLAIM_AGENT_SYSTEM, brand=brand, claims=json.dumps(_public_claims(claims)),
                                                   count=len(claims), today=state.get("today", ""))
        state_note = f"\n\n(Conversation state: strikes so far = {state.get('strikes', 0)}.)"

        def call() -> AgentTurn:
            turn = AgentTurn.from_dict(self._ask_json(system + state_note, history, 3000))
            state["strikes"] = max(state.get("strikes", 0), turn.strike_count)
            return turn

        return self._safe("claim_agent", call, lambda: super(ClaudeBrain, self).claim_agent(claims, history, state, brand))

    def extract_feedback(self, text: str) -> dict:
        def call() -> dict:
            d = self._ask_json(prompts.FEEDBACK_SYSTEM, f"user input: {text}", 1500)
            rating = int(d.get("rating") or 0)
            d["rating"] = rating if 0 <= rating <= 5 else 0
            d["has_rating"] = d["rating"] > 0
            return d

        return self._safe("extract_feedback", call, lambda: super(ClaudeBrain, self).extract_feedback(text))

    def call_summary(self, data: dict, transcript: str) -> str:
        system = prompts.fill(prompts.SUMMARY_SYSTEM, data=json.dumps(data), transcript=transcript[-6000:])
        return self._safe("call_summary", lambda: self._ask(system, "Write the call summary now.", 3000),
                          lambda: super(ClaudeBrain, self).call_summary(data, transcript))


def _has_credentials() -> bool:
    """Credentials the SDK can resolve: API key, auth token, profile or `ant auth login`."""
    import os
    from pathlib import Path

    if any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                                       "ANTHROPIC_FEDERATION_RULE_ID")):
        return True
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return (config_home / "anthropic").exists()


def build_brain() -> OfflineBrain:
    """LLM_MODE: auto | claude | offline."""
    mode = get_settings().llm_mode
    if mode == "offline" or (mode == "auto" and not _has_credentials()):
        if mode == "auto":
            log.info("No Claude credentials found; using the offline engine")
        return OfflineBrain()
    try:
        return ClaudeBrain()
    except Exception as exc:  # no credentials configured, etc.
        if mode == "claude":
            log.error("Claude unavailable (%s); falling back to the offline engine", exc)
        else:
            log.info("No Claude credentials (%s); using the offline engine", exc)
        return OfflineBrain()
