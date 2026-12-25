"""Offline name matching: deterministic and LLM-free
(Jaro-Winkler + phonetic bias + partial-name rule)."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    "now", "can", "you", "finally", "tell", "me", "what", "is", "going", "on", "with", "my",
    "claim", "this", "getting", "ridiculous", "please", "sorry", "hi", "hello", "yeah", "yes",
    "name", "its", "it's", "it", "i", "am", "im", "i'm", "the", "and", "a", "uh", "um", "hmm",
    "first", "last", "full", "spelled", "spell", "as", "of", "policy", "okay", "ok", "so", "well",
    "this", "that", "be", "should", "would", "under", "mr", "mrs", "ms", "dr", "jr", "sr",
    "ii", "iii", "miss", "sir", "called", "call", "speaking",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z\s'-]", " ", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def extract_name(raw: str) -> str:
    """Strip conversational words; re-join spelled-out letters ('j o h n')."""
    tokens = [t.strip("'-") for t in normalize(raw).replace("-", " ").split()]
    tokens = [t for t in tokens if t]
    # Rebuild spelled letters: runs of single letters become one word
    rebuilt: list[str] = []
    run: list[str] = []
    for t in tokens:
        if len(t) == 1 and t.isalpha() and t not in ("i", "a") or (len(t) == 1 and run):
            run.append(t)
            continue
        if run:
            rebuilt.append("".join(run))
            run = []
        rebuilt.append(t)
    if run:
        rebuilt.append("".join(run))
    name = [t for t in rebuilt if t not in STOPWORDS]
    return " ".join(name[:4])


def jaro_winkler(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    match_dist = max(len(s1), len(s2)) // 2 - 1
    s1_matches = [False] * len(s1)
    s2_matches = [False] * len(s2)
    matches = 0
    for i, c in enumerate(s1):
        lo, hi = max(0, i - match_dist), min(i + match_dist + 1, len(s2))
        for j in range(lo, hi):
            if not s2_matches[j] and s2[j] == c:
                s1_matches[i] = s2_matches[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    t = 0
    k = 0
    for i in range(len(s1)):
        if s1_matches[i]:
            while not s2_matches[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
    t //= 2
    jaro = (matches / len(s1) + matches / len(s2) + (matches - t) / matches) / 3
    prefix = 0
    for a, b in zip(s1[:4], s2[:4]):
        if a != b:
            break
        prefix += 1
    return jaro + prefix * 0.1 * (1 - jaro)


def phonetic(word: str) -> str:
    """Apply phonetic-bias rules (sound-alike letters and endings)."""
    w = word.lower()
    w = re.sub(r"^h", "", w)            # filler leading H
    w = w.replace("ph", "f").replace("ck", "k")
    w = re.sub(r"c(?=[eiy])", "s", w)   # soft C
    w = re.sub(r"g(?=[eiy])", "j", w)   # soft G
    w = w.replace("v", "b").replace("z", "s").replace("y", "j")
    w = re.sub(r"(.)\1+", r"\1", w)     # double consonants
    w = re.sub(r"h$", "", w)
    return w


def token_score(a: str, b: str) -> float:
    return max(jaro_winkler(a, b), jaro_winkler(phonetic(a), phonetic(b)))


def match_name(spoken_raw: str, first: str, last: str) -> dict:
    spoken = extract_name(spoken_raw)
    ref_first, ref_last = normalize(first), normalize(last)
    tokens = spoken.split()
    result = {"overall_similarity_score": 0.0, "is_match": False, "user_name": spoken,
              "reason_code": "LOW_SIMILARITY",
              "signals": {"char_similarity_hint": 0.0, "token_similarity_hint": 0.0, "phonetic_match_hint": False}}
    if not tokens:
        return result

    ref_full = (ref_first + ref_last).replace(" ", "")
    if len(tokens) == 1:
        # A single token may be a fully spelled name ("mariadelgado")
        whole = jaro_winkler(tokens[0], ref_full)
        if len(tokens[0]) > len(ref_first) + 2 and whole >= 0.92:
            result.update(overall_similarity_score=round(whole, 2), is_match=True, reason_code="HIGH_CHAR_SIMILARITY")
            return result
        score = token_score(tokens[0], ref_first)
        result.update(overall_similarity_score=0.40, reason_code="PARTIAL_NAME_ONLY")
        result["signals"]["char_similarity_hint"] = round(score, 2)
        return result

    sp_first, sp_last = tokens[0], tokens[-1]
    f, l = token_score(sp_first, ref_first), token_score(sp_last, ref_last)
    swapped_f, swapped_l = token_score(sp_last, ref_first), token_score(sp_first, ref_last)
    reason = None
    if (swapped_f + swapped_l) > (f + l) + 0.1:
        f, l = swapped_f, swapped_l
        reason = "WORD_ORDER_VARIATION"
    overall = round((f + l) / 2, 2)
    is_match = overall >= 0.80 and f >= 0.75 and l >= 0.75
    exact = sp_first == ref_first and sp_last == ref_last
    phon = phonetic(sp_first) == phonetic(ref_first) and phonetic(sp_last) == phonetic(ref_last)
    if not reason:
        if exact:
            reason = "EXACT_MATCH"
        elif is_match and phon:
            reason = "PHONETIC_MATCH"
        elif is_match:
            reason = "HIGH_CHAR_SIMILARITY"
        elif l < 0.75:
            reason = "SURNAME_MISMATCH"
        else:
            reason = "LOW_SIMILARITY"
    result.update(overall_similarity_score=overall, is_match=is_match, reason_code=reason)
    result["signals"] = {"char_similarity_hint": overall, "token_similarity_hint": round(min(f, l), 2),
                         "phonetic_match_hint": phon}
    return result
