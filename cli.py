"""Text simulator for the voice bot.

    python cli.py                      # call the default line (Northwind Life)
    python cli.py --lob bpi            # call the Bluepeak Insurance line
    python cli.py --offline            # force the deterministic offline brain

Type what the caller says. Special inputs:
    /silence   simulate a no-input timeout
    /hangup    hang up (posts the call summary)
    /debug     show session variables
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lob", default=None, help="line of business code (nwl | bpi)")
    ap.add_argument("--caller", default="+12025550199", help="caller ID (fake)")
    ap.add_argument("--offline", action="store_true", help="use the offline brain (no Claude calls)")
    ap.add_argument("--office", choices=["open", "closed", "auto"], help="override office-hours mode")
    args = ap.parse_args()
    if args.offline:
        os.environ["LLM_MODE"] = "offline"
    if args.office:
        os.environ["OFFICE_HOURS_MODE"] = args.office
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    from app.bot import VoiceBot

    bot = VoiceBot()
    print(f"[bot: {'LangGraph agent (Claude)' if bot.mode == 'agent' else 'dialog engine (offline)'} | backend: {bot.backend.mode}]")
    session, turn = bot.start_call(caller=args.caller, channel="cli", lob=args.lob)
    while True:
        print(f"\nBOT: {turn.text}")
        if turn.action == "transfer":
            print(f"\n[call transferred to {turn.transfer_to}]")
            break
        if turn.action == "hangup":
            print("\n[call ended by bot]")
            break
        try:
            text = input("YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/hangup"
        if text == "/hangup":
            bot.end_call(session)
            break
        if text == "/debug":
            print(json.dumps({k: v for k, v in session.vars.items() if k not in ("claimsData",)}, indent=2, default=str))
            print("path:", " --> ".join(session.path))
            continue
        turn = bot.reply(session, None, event="timeout") if text == "/silence" else bot.reply(session, text)
    print("\nconversation path:", " --> ".join(session.path))
    if session.summary:
        print("\ncall summary:\n" + session.summary)


if __name__ == "__main__":
    main()
