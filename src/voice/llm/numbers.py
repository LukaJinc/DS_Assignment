"""Numbers in both directions, with no dependencies.

`to_words(5000)` -> "five thousand"; `to_words(2.4)` -> "two point four".   Used by the verbaliser (fact -> spoken words).
`extract(text)` -> every number in a script, digits AND number words, as (value, unit, span): used by the grounding check. The same function reads the spoken facts to
build the whitelist, so what a script may say and what the checker looks for cannot drift apart."""
import re

UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SMALL = {w: i for i, w in enumerate(UNITS)}
TENV = {w: 10 * i for i, w in enumerate(TENS) if w}
BIG = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
DIGITS = "0123456789"
NUMWORD = set(SMALL) | set(TENV) | set(BIG)
UNIT_OF = {"lari": "lari", "gel": "lari", "point": "points", "points": "points", "minute": "minutes", "minutes": "minutes", "day": "days", "days": "days",
           "percent": "percent", "cent": "percent", "year": "years", "years": "years", "month": "months", "months": "months", "week": "weeks", "weeks": "weeks",
           "hour": "hours", "hours": "hours", "second": "seconds", "seconds": "seconds"}
# a bare "one" is mostly a pronoun or an article ("one moment", "no one"): it counts as a number only when a unit or a scale word follows
ONE_OK_NEXT = set(UNIT_OF) | set(BIG) | {"point", "per"}


def _int_words(n: int) -> str:
    if n < 20: return UNITS[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else "-" + UNITS[n % 10])
    if n < 1000: return UNITS[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _int_words(n % 100))
    if n < 1_000_000: return _int_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _int_words(n % 1000))
    raise ValueError(n)


def to_words(x) -> str:
    """5000 -> 'five thousand', 40 -> 'forty', 2.4 -> 'two point four', 0 -> 'zero'. Hyphens are written as spaces (a TTS engine reads both)."""
    s = f"{float(x):.10g}"
    whole, _, frac = s.partition(".")
    out = _int_words(int(whole)).replace("-", " ")
    if frac: out += " point " + " ".join(UNITS[int(d)] for d in frac)
    return out


def _parse_digit_token(tok: str) -> float:
    return float(tok.replace(",", ""))


TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+|%")


def _tokens(text: str):
    t = text.lower().replace("-", " ").replace("’", "'")
    return [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(t)]


def _parse_words(toks, i):
    """Read one spelled-out number starting at toks[i]; returns (value, next index) or None. A second unit word right after a unit word starts a new number
    ('twenty four seven' is 24 and 7), so grammar is tracked by the class of the previous word."""
    if toks[i][0] not in NUMWORD: return None
    total, cur, j, prev = 0, 0, i, None
    while j < len(toks):
        w = toks[j][0]
        if w in SMALL:
            if prev not in (None, "hundred", "scale", "and") and not (prev == "tens" and 0 < SMALL[w] < 10): break
            cur += SMALL[w]; prev = "small" if prev != "tens" else "units"
        elif w in TENV:
            if prev not in (None, "hundred", "scale", "and"): break
            cur += TENV[w]; prev = "tens"
        elif w == "hundred":
            if prev in ("hundred",): break
            cur = (cur or 1) * 100; prev = "hundred"
        elif w in ("thousand", "million"):
            total += (cur or 1) * BIG[w]; cur = 0; prev = "scale"
        elif w == "and" and j + 1 < len(toks) and toks[j + 1][0] in NUMWORD and prev in ("hundred", "scale") and j > i: prev = "and"
        else: break
        j += 1
    val = float(total + cur)
    if j < len(toks) and toks[j][0] == "point" and j + 1 < len(toks) and toks[j + 1][0] in SMALL and SMALL[toks[j + 1][0]] <= 9:   # decimals: 'two point four'
        k, frac = j + 1, ""
        while k < len(toks) and toks[k][0] in SMALL and SMALL[toks[k][0]] <= 9: frac += str(SMALL[toks[k][0]]); k += 1
        val += float("0." + frac); j = k
    return val, j


FILLER = {"bonus", "extra", "reward", "loyalty", "welcome"}      # '5,000 bonus points': the unit is the word after the filler


def extract(text: str) -> list:
    """[(value, unit or None, (start, end))] for every number in the text. A unit is the word right after the number (lari, points, minutes, days, percent, years..)."""
    toks = _tokens(text); out = []; i = 0
    while i < len(toks):
        w, s, e = toks[i]
        if w[0] in DIGITS:
            val, j = _parse_digit_token(w), i + 1
        else:
            r = _parse_words(toks, i)
            if r is None: i += 1; continue
            val, j = r
            nxt = toks[j][0] if j < len(toks) else ""
            if j == i + 1 and w == "one" and nxt not in ONE_OK_NEXT: i += 1; continue
        if j < len(toks) and toks[j][0] in FILLER: j += 1
        nxt = toks[j][0] if j < len(toks) else ""
        if nxt == "per" and j + 1 < len(toks) and toks[j + 1][0] == "cent": nxt, j = "percent", j + 2
        elif nxt in UNIT_OF or nxt == "%": j += 1
        unit = "percent" if nxt == "%" else UNIT_OF.get(nxt)
        out.append((val, unit, (s, toks[j - 1][2])))
        i = j
    return out
