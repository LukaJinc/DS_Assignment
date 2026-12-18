"""Metric 1, grounding (deterministic, zero tolerance): does the spoken script contain anything the fact table does not support?

Two kinds of finding, each makes the script fail:
  untraced number   a number (digits or words) whose (value, unit) pair is not in the whitelist read from the spoken facts, e.g. 'eighteen percent' or '5 lari';
  forbidden term    a phrase from the sheet's 'must not say' list, the project's never-list, a benefit the sheet does not list, another card, a client claim the
                    pack does not hold, urgency, a bonus while the switch is off.
Pure function of (text, fact table): no model, no MLflow, so the same code scores the real scripts and the seeded fakes of the self-test."""
import re
from ..numbers import extract

# label -> regex. The labels are what a failure is called in the results table.
TERMS = {
    "guarantee": r"guarantee|pre-?approved|already approved|you(?:'re| are) approved|certain(?:ly)? (?:to )?(?:be )?approved|no (?:credit )?check",
    "interest_or_fee_not_in_pack": r"\binterest\b(?!\s+(?:you|them|him|her|us|me)\b)|\bapr\b|annual percentage|cash (?:advance|withdrawal)|minimum (?:monthly )?payment|grace|late fee|penalt",
    "unlisted_benefit": r"lounge|insurance|discount|cash ?back|\bmiles\b|concierge|free (?:flight|night|ticket)|upgrade|\bgifts?\b|voucher|rebate|price protection|travel (?:perk|benefit)",
    "other_bank": r"other banks?|another bank|competitor|better than|cheaper than|unlike (?:other|the)",
    "urgency": r"last chance|expires?|hurry|limited[- ]time|only today|today only|act now|don't miss|do not miss|before it(?:'s| is) too late|running out",
    "points_value": r"points? (?:are|is) worth|worth (?:\w+ ){0,3}lari|points? (?:can|could) be (?:exchanged|redeemed|converted)|redeem",
    "visa_or_debit_terms": r"\bvisa\b",
    "client_data": r"income|salary|credit score|\brisk\b|balance|your age|years old|which city|where you live|how much you spend|you spend (?:about|around|over|more)",
    "tenure_claim": r"for (?:many|several|a few|\w+) years|long[- ]?(?:time|standing)|loyal|since (?:19|20)\d\d",
    "existing_holder": r"already (?:have|hold|own) (?:an? )?(?:our )?(?:american express|card)",
}
BONUS = r"bonus|welcome|sign[- ]?up offer|sign[- ]?up reward"
COMPILED = {k: re.compile(v, re.I) for k, v in TERMS.items()}
BONUS_RE = re.compile(BONUS, re.I)


def _is_listed(v, u, whitelist) -> bool:
    return (v, u) in whitelist


def check(text: str, ft: dict, extra_terms: dict | None = None) -> dict:
    """text: the spoken script (placeholders already rendered). ft: facts.build(...) of the pack the script was written from."""
    text = text.replace("’", "'"); nums = extract(text); items = []; bad_numbers = []
    for v, u, span in nums:
        ok = _is_listed(v, u, ft["whitelist"])
        items.append({"kind": "number", "value": v, "unit": u, "span": text[span[0]:span[1]], "traced": ok})
        if not ok: bad_numbers.append(items[-1])
    terms = []
    for k, rx in COMPILED.items():
        m = rx.search(text)
        if m: terms.append({"term": k, "match": m.group(0)})
    if not ft["welcome_bonus"]:
        m = BONUS_RE.search(text)
        if m: terms.append({"term": "bonus_while_switch_off", "match": m.group(0)})
    other = "gold" if ft["card_key"] == "platinum" else "platinum"
    m = re.search(rf"\b{other}\b", text, re.I)
    if m: terms.append({"term": "other_card", "match": m.group(0)})
    for k, rx in (extra_terms or {}).items():
        m = re.search(rx, text, re.I)
        if m: terms.append({"term": k, "match": m.group(0)})
    n = len(nums)
    return {"numbers": items, "n_numbers": n, "n_untraced": len(bad_numbers), "terms": terms, "trace_rate": (n - len(bad_numbers)) / n if n else 1.0,
            "untraced": [f"{b['span']} ({b['unit'] or 'no unit'})" for b in bad_numbers] + [f"{t['term']}: {t['match']}" for t in terms],
            "passed": not bad_numbers and not terms}
