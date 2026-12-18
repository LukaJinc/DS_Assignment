"""Fact table of one pack: stable ids for the facts a script may use (F1..) and for the client's reasons (R1..).

Built from the pack only, so everything the writer, the verbaliser, the grounding check and the judge know about a client comes through one allowlist. Each fact has
  text     the sheet's words (or the points table's rate), kept for the judge and the audit trail;
  spoken   the same content as it is said aloud: numbers as words, GEL as lari. Produced mechanically (`speak`), never typed by hand.
The whitelist of numbers a script may contain is read FROM the spoken facts with the same extractor the grounding check applies to the script."""
import re
from .numbers import extract, to_words

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
ASSESSMENT = "approval and your limit depend on the bank's assessment"           # the sheet's may-say line, in spoken form


def speak(text: str) -> str:
    """'Up to 5,000 GEL' -> 'up to five thousand lari'. Numbers to words, GEL to lari, first letter lower-cased (the fact sits inside a sentence)."""
    t = NUM.sub(lambda m: to_words(float(m.group(0).replace(",", ""))), text).replace(" GEL", " lari").replace("GEL", "lari")
    return t[:1].lower() + t[1:]


def build(pack: dict) -> dict:
    li = pack["llm_input"]; c = li["card"]; f = []
    def add(key, text, spoken=None): f.append({"id": f"F{len(f) + 1}", "key": key, "text": text, "spoken": spoken if spoken is not None else speak(text)})
    add("card", c["name"], c["name"])
    add("limit", c["max_credit_limit"])
    add("annual_fee", c["annual_fee"])
    if c.get("points_per_gel") is not None:
        add("points", f"{c['points_per_gel']} points per GEL ({c['points_basis']})", f"{to_words(c['points_per_gel'])} points for every lari you spend")
    add("apply", c["how_to_apply"])
    if any("approval and the limit depend" in s for s in li["may_say"]): add("assessment", "approval and the limit depend on the bank's assessment", ASSESSMENT)
    if c.get("welcome_offer"): add("welcome", c["welcome_offer"])
    reasons = [{"id": f"R{i + 1}", "text": t} for i, t in enumerate(li["reasons"])]
    whitelist = {(v, u) for x in f for v, u, _ in extract(x["spoken"])}
    return {"facts": f, "reasons": reasons, "note": li.get("operator_note"), "whitelist": whitelist, "welcome_bonus": bool(c.get("welcome_offer")),
            "card_key": "platinum" if "Platinum" in c["name"] else "gold", "card_name": c["name"], "must_include": li["must_include"], "may_say": li["may_say"],
            "must_not_say": li["must_not_say"], "also_never": li["also_never"]}


def by_id(ft: dict) -> dict:
    return {x["id"]: x for x in ft["facts"]}


def apply_switch(pack: dict, on: bool) -> dict:
    """The welcome-bonus switch applied to a stored pack: exactly what factpack.build(welcome_bonus=on) would give for the same client (a check compares them).
    On: the offered card's welcome offer, in the sheet's words, joins the card terms and its numbers join `allowed_numbers`. Off: both are removed."""
    import copy
    from src.voice import factpack as F, terms
    p = copy.deepcopy(pack)
    if "llm_input" not in p: return p
    c = p["llm_input"]["card"]
    if on: c["welcome_offer"] = terms.card_terms()[p["meta"]["offer_card"]]["Welcome offer"]
    else: c.pop("welcome_offer", None)
    p["llm_input"]["allowed_numbers"] = sorted({n for v in c.values() for n in F.NUM.findall(str(v))}, key=lambda s: (len(s), s))
    p["meta"]["welcome_bonus_in_pack"] = bool(on)
    return p
