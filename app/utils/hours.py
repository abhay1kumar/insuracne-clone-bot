"""Hours-of-operation logic, including the weekly Wednesday closure check."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo


def _hhmm(value: object) -> int | None:
    s = str(value if value is not None else "").strip()
    if s in ("", "0"):
        return 0
    try:
        return int(s.zfill(4))
    except ValueError:
        return None


def _friendly(value: object) -> str:
    n = _hhmm(value) or 0
    h, m = divmod(n, 100)
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{m:02d} {suffix}"


def check_office_open(schedule: list[dict], now: datetime | None = None) -> tuple[bool, str]:
    """Returns (is_open, spoken message). Schedule rows: dayOfWeek(0=Sun), startHoop, endHoop, timezone."""
    if not schedule:
        return False, "We are currently closed."
    tz = ZoneInfo(schedule[0].get("timezone") or "America/New_York")
    local = (now or datetime.now(tz)).astimezone(tz)
    js_day = (local.weekday() + 1) % 7  # Python Monday=0 -> JS Sunday=0
    today = next((r for r in schedule if str(r.get("dayOfWeek")) == str(js_day)), None)
    if not today:
        return False, "We are currently closed."
    start, end = _hhmm(today.get("startHoop")), _hhmm(today.get("endHoop"))
    if start is None or end is None:
        return False, "We are currently outside of our service hours."
    if start == 0 and end == 0:
        return False, "We are closed today."
    now_int = local.hour * 100 + local.minute
    is_open = start <= now_int < end
    return is_open, f"Our hours for today are {_friendly(start)} to {_friendly(end)}."


def in_closure_window(now: datetime | None = None, tz_name: str = "America/Chicago",
                      weekday_js: int = 3, start_hour: int = 12, end_hour: int = 13) -> bool:
    """Weekly closure window: Wednesday 12-1 PM Central."""
    tz = ZoneInfo(tz_name)
    local = (now or datetime.now(tz)).astimezone(tz)
    js_day = (local.weekday() + 1) % 7
    minutes = local.hour * 60 + local.minute
    return js_day == weekday_js and start_hour * 60 <= minutes < end_hour * 60
