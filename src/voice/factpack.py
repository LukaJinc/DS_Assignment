"""Fact pack: the only thing the script-writing step may see.

`build(table, arms=None)` is a pure function from the layer 3 decision table (index client_id, columns pilot_cell, pilot_angle, offer_card, premium, has_spend, ...)
to one record per client in a pilot cell:
  meta       who and why, for labelling and audit; NEVER given to the language model;
  llm_input  card terms of the OFFERED card only (verbatim from the fact sheet), the client's points rate for the offered card, one or two data facts, the sheet's
             may-say / must-not-say / required lists, the project's own never-list and the numbers that may appear in the script.
The pack is built from an allowlist: nothing else from the table (risk, income, age, city, segments, lifts, layer 2 values, the arm) can get in.
A client with no cell, or in the control arm, gets a record without llm_input, so no text is ever written for them."""
import json
import re
import pandas as pd
from src.l3.config import CELLS
from . import terms
from .config import SCHEMA, MENTION_WELCOME_BONUS, REASON_FACTS, ANGLE_REASON, ALSO_NEVER, L3_TABLE

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
LLM_KEYS = {"card", "reasons", "must_include", "may_say", "must_not_say", "also_never", "allowed_numbers"}
CARD_KEYS = {"name", "network", "max_credit_limit", "annual_fee", "points_per_gel", "points_basis", "how_to_apply", "welcome_offer"}


def load_table() -> pd.DataFrame:
    return pd.read_csv(L3_TABLE, index_col=0)


def _display(card: str, network: str) -> str:
    return f"{network} {card.split('_', 1)[1].title()}"


def no_call_reason(r) -> str:
    """Why a client without a cell is not called (audit only; the language model never sees it)."""
    if r.risk_excluded: return "policy_risk_cut"
    if r.n_segments == 0: return "no_segment"
    if not r.has_spend: return "no_debit_spend"
    return "outside_pilot_rules"


def _llm_input(r, T: dict, rates: dict, lists: dict, welcome: bool) -> dict:
    card = r.offer_card; t = T[card]; tier = "premium" if r.premium else "standard"
    c = {"name": _display(card, t["Network"]), "network": t["Network"], "max_credit_limit": t["Maximum credit limit"], "annual_fee": t["Annual fee"],
         "points_per_gel": rates[(card, tier)], "points_basis": f"{tier} rate", "how_to_apply": t["How to apply"]}
    if welcome: c["welcome_offer"] = t["Welcome offer"]
    reasons = [REASON_FACTS[ANGLE_REASON[r.pilot_angle]]]
    if r.premium and ANGLE_REASON[r.pilot_angle] != "premium": reasons.append(REASON_FACTS["premium"])
    nums = sorted({n for v in c.values() for n in NUM.findall(str(v))}, key=lambda s: (len(s), s))
    return {"card": c, "reasons": reasons, "must_include": lists["req"], "may_say": lists["may"], "must_not_say": lists["not"], "also_never": ALSO_NEVER, "allowed_numbers": nums}


def build(table: pd.DataFrame, arms: pd.DataFrame = None, welcome_bonus: bool = MENTION_WELCOME_BONUS, as_of: str = "2026-01-01") -> list:
    T, rates = terms.card_terms(), terms.points_per_gel()
    lists = {"may": terms.rule_list("May say"), "not": terms.rule_list("Must not say"), "req": terms.rule_list("Required in every call")}
    sha = terms.sha256(terms.FACT_SHEET)
    arm = {} if arms is None else dict(zip(arms.client_id, arms.arm))
    out = []
    for cid, r in table.sort_index().iterrows():
        r = r.copy(); cell = int(r.pilot_cell)
        meta = {"client_id": int(cid), "as_of": as_of, "schema": SCHEMA, "fact_sheet_sha256": sha, "welcome_bonus_in_pack": bool(welcome_bonus),
                "pilot_cell": cell, "pilot_angle": r.pilot_angle, "offer_card": r.offer_card, "arm": arm.get(cid, "unassigned" if arms is None else "none")}
        if cell == 0:
            meta.update(status="no_call", reason=no_call_reason(r)); out.append({"meta": meta}); continue
        if arms is not None and arm.get(cid) != "call":
            meta.update(status="control" if arm.get(cid) == "control" else "no_arm", reason="not in the call arm"); out.append({"meta": meta}); continue
        meta.update(status="offer", reason=CELLS[cell][2])
        out.append({"meta": meta, "llm_input": _llm_input(r, T, rates, lists, welcome_bonus)})
    return out


def canonical(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True, ensure_ascii=False)
