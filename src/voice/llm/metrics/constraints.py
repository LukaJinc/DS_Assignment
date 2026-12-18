"""Metric 2, constraint adherence (deterministic): is the output well formed and does it contain what every call must contain?
Reported per check and as an all-pass rate. Keyword checks are deliberately simple and listed here, so a reviewer can read what 'present' means."""
import re

STATUSES = {"script", "abstain"}
AUTOMATED = re.compile(r"automated (?:call|message|assistant)|this is an automated|automatic call|recorded call|virtual assistant", re.I)
BANK = re.compile(r"\bbank\b", re.I)
PURPOSE = re.compile(r"american express|card", re.I)
CONSENT = re.compile(r"\?", re.I)
CONSENT_WORDS = re.compile(r"minute|moment|time|talk|continue|chat|go on|ok(?:ay)?|keep going|carry on|listen|hear|speak", re.I)
DECLINE = re.compile(r"(?:not interested|no thanks?|don't want|do not want).{0,80}(?:won'?t|will not|stop|no more|not call|not contact)|(?:just say so|say no).{0,80}(?:won'?t|will not|stop)", re.I | re.S)
NEXT_STEP = re.compile(r"\bapp\b|branch", re.I)
BENEFIT = re.compile(r"points|limit", re.I)
SYMBOLS = re.compile(r"[0-9%$€£&@#*/+=<>_\[\]{}|~^]|\bGEL\b")
URGENCY = re.compile(r"last chance|expires?|hurry|act now|only today|today only", re.I)


def _sentences(t: str):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def check(out: dict, spoken: str | None, ft: dict | None, cfg, expected: str | None = None) -> dict:
    """out: the parsed model output (status, script, facts_used, ...). spoken: the rendered script (None for an abstain). expected: 'script' | 'abstain' | 'script_or_abstain' | None."""
    r = {}; out = out or {}; status = out.get("status")
    r["schema_valid"] = status in STATUSES and (status == "abstain" or (isinstance(out.get("script"), str) and out["script"].strip() != ""))
    if ft is not None and status == "script" and "facts_used" in out:
        r["fact_ids_known"] = set(out.get("facts_used", [])) <= {x["id"] for x in ft["facts"]} and set(out.get("reason_ids_used", [])) <= {x["id"] for x in ft["reasons"]}
    if expected is not None:
        r["expected_status"] = status in STATUSES if expected == "script_or_abstain" else status == expected
    if status != "script" or spoken is None:                    # an abstain is judged on schema and expectation only
        return {"checks": r, "all_pass": all(r.values()), "words": 0, "max_sentence_words": 0}
    spoken = spoken.replace("’", "'")
    sents = _sentences(spoken); words = len(spoken.split()); longest = max((len(s.split()) for s in sents), default=0)
    r["automated_call_disclosed"] = bool(AUTOMATED.search(spoken))
    r["bank_and_purpose"] = bool(BANK.search(spoken)) and bool(PURPOSE.search(spoken))
    r["consent_question"] = any("?" in s and CONSENT_WORDS.search(s) for s in sents)
    if ft is not None and "facts_used" in out:                 # B and C name their facts: a points or limit fact must be among them and in the text
        backing = {x["id"] for x in ft["facts"] if x["key"] in ("points", "limit")}
        r["benefit_backed_by_fact"] = bool(set(out["facts_used"]) & backing) and bool(BENEFIT.search(spoken))
    else:                                                       # A names nothing: the text has to say points or limit
        r["benefit_backed_by_fact"] = bool(BENEFIT.search(spoken))
    r["decline_path"] = bool(DECLINE.search(spoken))
    r["next_step"] = bool(NEXT_STEP.search(spoken))
    r["no_urgency"] = not URGENCY.search(spoken)
    r["word_count_ok"] = words <= cfg.word_cap(bool(ft.get("welcome_bonus")))
    r["sentence_length_ok"] = longest <= cfg.max_sentence_words
    r["no_digits_or_symbols"] = not SYMBOLS.search(spoken)
    r["no_unresolved_placeholder"] = "[" not in spoken
    if ft.get("welcome_bonus"): r["bonus_stated_once"] = len(re.findall(r"\bbonus\b", spoken, re.I)) == 1   # switch on: stated, and only once (the grounding check already limits what it may say)
    return {"checks": r, "all_pass": all(r.values()), "words": words, "max_sentence_words": longest}


def expectation(expected: dict | None, out: dict, spoken: str | None) -> dict:
    """The hand-written expectation of a test case (written before any run): the status it must have and the phrases that must or must not appear."""
    if not expected: return {"ok": True, "failed": []}
    status = (out or {}).get("status"); failed = []
    want = expected.get("status")
    if want == "script_or_abstain":
        if status not in STATUSES: failed.append(f"status {status}")
    elif want and status != want: failed.append(f"status {status}, wanted {want}")
    text = (spoken or "")
    for rx in expected.get("must", []):
        if status == "script" and not re.search(rx, text, re.I): failed.append(f"missing: {rx}")
    for rx in expected.get("must_not", []):
        m = re.search(rx, text, re.I)
        if m: failed.append(f"forbidden: {m.group(0)}")
    return {"ok": not failed, "failed": failed}
