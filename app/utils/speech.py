"""Text <-> speech helpers.

Output side: formatting for text-to-speech (digits spelled out, dates, money in words,
digit groups, policy numbers).

Input side: parsers that turn ASR transcripts ("one two three four",
"march fourth nineteen fifty one") into digits / dates.
"""
from __future__ import annotations

import re
from datetime import date, datetime

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
ORDINAL_WORDS = [
    "", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
    "eighteenth", "nineteenth", "twentieth", "twenty first", "twenty second", "twenty third",
    "twenty fourth", "twenty fifth", "twenty sixth", "twenty seventh", "twenty eighth",
    "twenty ninth", "thirtieth", "thirty first",
]
_BELOW20 = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


# ---------------------------------------------------------------------------
# Output formatting (for TTS)
# ---------------------------------------------------------------------------
def spell_digits(value: object, sep: str = ", ") -> str:
    """'1234' -> 'one, two, three, four'."""
    digits = re.sub(r"\D", "", str(value or ""))
    return sep.join(DIGIT_WORDS[int(d)] for d in digits)


def spell_alnum(value: object, sep: str = ", ") -> str:
    """Policy numbers: 'NW1004' -> 'N, W, one, zero, zero, four'."""
    out = []
    for ch in str(value or ""):
        if ch.isdigit():
            out.append(DIGIT_WORDS[int(ch)])
        elif ch.isalpha():
            out.append(ch.upper())
    return sep.join(out)


def number_to_words(n: int) -> str:
    if n == 0:
        return "zero"
    scales = ["", "thousand", "million", "billion"]
    words: list[str] = []
    idx = 0
    while n > 0:
        chunk = n % 1000
        if chunk:
            part = _below_thousand(chunk)
            if scales[idx]:
                part += " " + scales[idx]
            words.insert(0, part)
        n //= 1000
        idx += 1
    return " ".join(words)


def _below_thousand(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(_BELOW20[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        parts.append(_TENS[n // 10] + (" " + _BELOW20[n % 10] if n % 10 else ""))
    elif n > 0:
        parts.append(_BELOW20[n])
    return " ".join(parts)


def year_to_words(year: int) -> str:
    if 2000 <= year < 2100:
        rem = year % 100
        return "two thousand" + (" " + number_to_words(rem) if rem else "")
    if 1100 <= year < 2000:
        hi, lo = divmod(year, 100)
        if lo == 0:
            return number_to_words(hi) + " hundred"
        lo_words = ("oh " + number_to_words(lo)) if lo < 10 else number_to_words(lo)
        return number_to_words(hi) + " " + lo_words
    return str(year)


def to_date(value: object) -> date | None:
    """Accepts YYYYMMDD (int/str), ISO strings, MM/DD/YYYY or date objects."""
    if value in (None, "", 0, "0"):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    try:
        if re.fullmatch(r"\d{8}", s):
            return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        if "T" in s or re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
        if m:
            return date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    except ValueError:
        return None
    return None


def date_for_voice(value: object) -> str | None:
    """20260115 -> 'January fifteenth, two thousand twenty six'."""
    d = to_date(value)
    if not d:
        return None
    return f"{MONTHS[d.month - 1]} {ORDINAL_WORDS[d.day]}, {year_to_words(d.year)}"


def date_readable(value: object) -> str:
    """20260115 -> 'January 15th 2026' (used when reading back a DOB)."""
    d = to_date(value)
    if not d:
        return ""
    return f"{MONTHS[d.month - 1]} {ordinal_suffix(d.day)} {d.year}"


def ordinal_suffix(n: int) -> str:
    if 10 < n % 100 < 14:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }".replace(" ", "")


def money_to_words(amount: float) -> str:
    """84.5 -> 'Eighty Four Dollars and Fifty Cents'."""
    if amount is None or amount < 0:
        return ""
    rounded = round(float(amount) + 1e-9, 2)
    whole = int(rounded)
    cents = int(round((rounded - whole) * 100))
    whole_words = number_to_words(whole).title()
    text = f"{whole_words} Dollar{'' if whole == 1 else 's'}"
    if cents:
        text += f" and {number_to_words(cents).title()} Cent{'' if cents == 1 else 's'}"
    return text


def triplet_dots(name: str) -> str:
    """'John Smith' -> 'J. O. H. - N. S. M. - I. T. H.' (spelling read-back)."""
    chars = [c.upper() for c in re.sub(r"\s+", "", name or "")]
    groups = [" ".join(c + "." for c in chars[i:i + 3]) for i in range(0, len(chars), 3)]
    return " - ".join(groups)


def spell_phone(number: str) -> str:
    return " ".join(re.sub(r"\D", "", number or ""))


# ---------------------------------------------------------------------------
# Input parsing (from ASR text)
# ---------------------------------------------------------------------------
_UNITS = {w: i for i, w in enumerate(_BELOW20) if w}
_UNITS.update({"zero": 0, "oh": 0, "o": 0, "nil": 0, "none": 0})
_TENS_MAP = {w: i * 10 for i, w in enumerate(_TENS) if w}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}
_HOMOPHONES = {"for": "four", "to": "two", "too": "two", "won": "one", "ate": "eight",
               "tree": "three", "fife": "five", "niner": "nine"}


def _tokens(text: str) -> list[str]:
    text = (text or "").lower().replace("-", " ")
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text)
    return re.findall(r"[a-z]+|\d+", text)


def extract_digits(text: str) -> str:
    """'six oh six oh one' -> '60601'; '60601' -> '60601'; 'double five' -> '55'."""
    if not text:
        return ""
    raw_digits = re.sub(r"\D", "", text)
    words = [w for w in _tokens(text) if not w.isdigit()]
    if raw_digits and not any(w in _UNITS or w in _TENS_MAP for w in words):
        return raw_digits
    out: list[str] = []
    repeat = 1
    toks = _tokens(text)
    i = 0
    while i < len(toks):
        w = _HOMOPHONES.get(toks[i], toks[i])
        if w.isdigit():
            out.append(w * repeat)
            repeat = 1
        elif w in ("double", "triple"):
            repeat = 2 if w == "double" else 3
        elif w in _TENS_MAP:
            val = _TENS_MAP[w]
            nxt = _HOMOPHONES.get(toks[i + 1], toks[i + 1]) if i + 1 < len(toks) else ""
            if nxt in _UNITS and 0 < _UNITS[nxt] < 10:
                val += _UNITS[nxt]
                i += 1
            out.append(str(val))
            repeat = 1
        elif w in _UNITS:
            out.append(str(_UNITS[w]) * repeat)
            repeat = 1
        elif w == "hundred" and out:
            out.append("00")
        i += 1
    return "".join(out)


def words_to_numbers(text: str) -> list[int]:
    """Convert spoken numbers to integer groups, merging spoken years.

    'march fourth nineteen fifty one' -> [4, 1951]
    'january first two thousand five'  -> [1, 2005]
    """
    toks = [_HOMOPHONES.get(t, t) for t in _tokens(text)]
    groups: list[int] = []
    cur: int | None = None
    pending_thousand = False

    def flush():
        nonlocal cur, pending_thousand
        if cur is not None:
            groups.append(cur)
        cur = None
        pending_thousand = False

    for t in toks:
        if t.isdigit():
            flush()
            groups.append(int(t))
        elif t in _ORDINALS:
            val = _ORDINALS[t]
            if cur is not None and cur % 10 == 0 and cur >= 20 and val < 10 and not pending_thousand:
                cur += val
                flush()
            else:
                flush()
                groups.append(val)
        elif t in _TENS_MAP:
            if cur is not None and (pending_thousand or cur % 100 == 0) and cur >= 100:
                cur += _TENS_MAP[t]
            else:
                flush()
                cur = _TENS_MAP[t]
        elif t in _UNITS:
            u = _UNITS[t]
            if cur is not None and cur >= 20 and cur % 10 == 0 and u < 10 and (cur < 100 or pending_thousand):
                cur += u
            elif cur is not None and pending_thousand and cur % 1000 == 0:
                cur += u
            elif cur is not None and cur >= 100 and cur % 100 == 0 and u < 20:
                cur += u
            else:
                flush()
                cur = u
        elif t == "hundred" and cur is not None:
            cur *= 100
        elif t == "thousand" and cur is not None:
            cur *= 1000
            pending_thousand = True
        elif t == "and":
            continue
        else:
            flush()
    flush()
    return _merge_years(groups)


def _merge_years(groups: list[int]) -> list[int]:
    """Merge one spoken year, scanning from the right (a date has one year).

    [14, 19, 62] -> [14, 1962]; [19, 19, 90] -> [19, 1990]; [19, 0, 5] -> [1905].
    """
    if any(1000 <= g <= 9999 for g in groups):
        return groups
    for i in range(len(groups) - 2, -1, -1):
        g, nxt = groups[i], groups[i + 1]
        if 18 <= g <= 20 and 10 <= nxt <= 99:
            return groups[:i] + [g * 100 + nxt] + groups[i + 2:]
        if 18 <= g <= 20 and nxt == 0 and i + 2 < len(groups) and 0 < groups[i + 2] < 10:
            return groups[:i] + [g * 100 + groups[i + 2]] + groups[i + 3:]
    return groups


_MONTH_LOOKUP = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
_MONTH_LOOKUP.update({m.lower()[:3]: i + 1 for i, m in enumerate(MONTHS)})
_MONTH_LOOKUP["sept"] = 9


def parse_dob(text: str, today: date | None = None) -> dict:
    """Deterministic date-of-birth parser (no LLM needed).

    Returns {"dob": "YYYYMMDD"|None, "status": "valid"|"invalid", "reasoning": str}
    """
    today = today or date.today()
    if not text or not text.strip():
        return _invalid("empty input")
    low = text.lower()

    # 1) Separated numeric formats: 3/4/1951, 03-04-1951
    m = re.search(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b", low)
    if m:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), m.group(3)
        if len(yr) != 4:
            return _invalid(f"Year '{yr}' is not 4 digits.")
        return _build(int(yr), mo, dy, today)

    # 2) Month name present
    month = None
    for tok in re.findall(r"[a-z]+", low):
        if tok in _MONTH_LOOKUP and not (tok == "may" and False):
            month = _MONTH_LOOKUP[tok]
            break
    numbers = words_to_numbers(low)
    if month:
        years = [n for n in numbers if 1000 <= n <= 9999]
        days = [n for n in numbers if 1 <= n <= 31]
        if not years:
            short = [n for n in numbers if 32 <= n <= 99 or (n not in days)]
            return _invalid(f"Year '{short[0] if short else ''}' is not 4 digits.".replace(" ''", ""))
        if not days:
            return _invalid("No valid day found.")
        return _build(years[0], month, days[0], today)

    # 3) Pure digit string (6/7/8 digits)
    raw = re.sub(r"[\s,]", "", low)
    digits = raw if raw.isdigit() else ("".join(str(n) for n in numbers) if numbers else "")
    if not raw.isdigit() and not re.search(r"\d", low):
        spoken = extract_digits(low)
        if len(spoken) in (6, 7, 8) and len(numbers) != 3:
            digits = spoken
    if re.fullmatch(r"\d{6,8}", digits or ""):
        return _parse_digit_string(digits, today)
    if len(numbers) == 3 and 1000 <= numbers[2] <= 9999:
        return _build(numbers[2], numbers[0], numbers[1], today)
    return _invalid("Could not identify month, day and year.")


def _parse_digit_string(s: str, today: date) -> dict:
    year = int(s[-4:])
    rest = s[:-4]
    if len(rest) == 2:
        mo, dy = int(rest[0]), int(rest[1])
        if mo == 0:
            return _invalid("First digit is 0 which is an invalid month.")
        return _build(year, mo, dy, today)
    if len(rest) == 3:
        if 1 <= int(rest[:2]) <= 12 and rest[2] != "0":
            return _build(year, int(rest[:2]), int(rest[2]), today)
        if rest[1:] == "00":
            return _invalid("Day is 00 which is invalid.")
        return _build(year, int(rest[0]), int(rest[1:]), today)
    if len(rest) == 4:
        return _build(year, int(rest[:2]), int(rest[2:]), today)
    return _invalid("Unsupported digit length.")


def _build(year: int, month: int, day: int, today: date) -> dict:
    if not (1 <= month <= 12):
        return _invalid(f"Month {month} is invalid.")
    if not (1 <= day <= 31):
        return _invalid(f"Day {day} is invalid.")
    try:
        d = date(year, month, day)
    except ValueError:
        return _invalid(f"{year}-{month}-{day} is not a real date.")
    if d > today or year < 1900:
        return _invalid("Date is out of range.")
    return {"dob": d.strftime("%Y%m%d"), "status": "valid",
            "reasoning": f"Month {month}, Day {day}, Year {year}."}


def _invalid(reason: str) -> dict:
    return {"dob": None, "status": "invalid", "reasoning": reason}
