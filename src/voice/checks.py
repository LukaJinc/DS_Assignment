"""Fact pack checks: `python -m src.voice.checks` (run src.voice.build_all first). Each check is written against the raw sheet or the table, not against the builder's own helpers."""
import json
import re
from pathlib import Path
import pandas as pd
from src.l3 import pilot
from src.l3.config import CELLS, CONTROL_SHARE
from . import demo, factpack as F
from .config import OUT, DEMO, FACT_SHEET, POINTS, SCHEMA

RESULTS = []


def check(name):
    def deco(f):
        try: f(); RESULTS.append((name, True, ""))
        except AssertionError as e: RESULTS.append((name, False, str(e)))
        return f
    return deco


T = F.load_table()
PACKS = [json.loads(l) for l in open(OUT / "factpacks.jsonl")]
OFFERS = [p for p in PACKS if p["meta"]["status"] == "offer"]
CODE = "\n".join(p.read_text() for p in Path(__file__).parent.glob("*.py") if p.name != "checks.py")
RAW = {n: pd.read_excel(FACT_SHEET, sheet_name=n, header=None) for n in ["Product terms", "May say", "Must not say", "Required in every call"]}
POINTS_DF = pd.read_csv(POINTS)


@check("no outcome is read: the voice package does not touch labels, targets or the test month, and fits nothing")
def _():
    assert not re.search(r"label_next_month|allow_test|\.target|december|minimize|\.fit\(", CODE, re.I)


@check("one record per client of the decision table, in client order, and a pack exactly for the clients in a pilot cell")
def _():
    assert [p["meta"]["client_id"] for p in PACKS] == list(T.sort_index().index)
    cell = {int(c): int(v) for c, v in T.pilot_cell.items()}
    assert all((p["meta"]["status"] == "offer") == (cell[p["meta"]["client_id"]] > 0) for p in PACKS)
    assert len(OFFERS) == int((T.pilot_cell > 0).sum()) == 1436


@check("the language model input holds only the allowlisted keys, and the card only its allowlisted keys")
def _():
    for p in OFFERS:
        assert set(p["llm_input"]) == F.LLM_KEYS and set(p["llm_input"]["card"]) <= F.CARD_KEYS, p["meta"]["client_id"]
    assert all("llm_input" not in p for p in PACKS if p["meta"]["status"] != "offer")


@check("nothing about the client leaks: no client id, cell, angle, arm, risk, income, age, city, segment, lift, retention or layer 2 value in the model input (outside the never-list, which names them in order to forbid them)")
def _():
    bad = re.compile(r"very_low|very_high|\bmedium\b|segment|\blift\b|pilot|control|\barm\b|retention|income|\bage\b|\bcity\b|tbilisi|\brisk\b|evidence|\bcell\b|angle|\bP4\b|N1|\bC2\b|\bL3\b", re.I)
    for p in OFFERS:
        i = {k: v for k, v in p["llm_input"].items() if k != "also_never"}
        txt = json.dumps(i); m = bad.search(txt)
        assert not m, (p["meta"]["client_id"], m.group(0))
        assert "client_id" not in txt


@check("card terms are the sheet's words for the offered card, and only that card: Gold packs carry Gold's limit and fee, Platinum packs Platinum's, nothing of the other card")
def _():
    x = RAW["Product terms"].iloc[2:].copy(); x.columns = list(x.iloc[0]); x = x.iloc[1:].set_index("Item")
    for p in OFFERS:
        card = p["meta"]["offer_card"]; c = p["llm_input"]["card"]; other = "amex_platinum" if card == "amex_gold" else "amex_gold"
        assert c["max_credit_limit"] == x.loc["Maximum credit limit", card] and c["annual_fee"] == x.loc["Annual fee", card] and c["how_to_apply"] == x.loc["How to apply", card]
        txt = json.dumps(c)
        assert x.loc["Maximum credit limit", other] not in txt and x.loc["Annual fee", other] not in txt, p["meta"]["client_id"]
        assert c["name"] == ("American Express Gold" if card == "amex_gold" else "American Express Platinum")


@check("points rate is the points table's rate of the offered card for the client's tier, and 'premium rate' only for premium clients")
def _():
    pt = {(r.card_type, r.client_tier): r.points_per_gel for r in POINTS_DF.itertuples()}
    prem = T.premium.to_dict()
    for p in OFFERS:
        cid = p["meta"]["client_id"]; tier = "premium" if prem[cid] else "standard"; c = p["llm_input"]["card"]
        assert c["points_per_gel"] == pt[(p["meta"]["offer_card"], tier)] and c["points_basis"] == f"{tier} rate", cid


@check("the angle decides the card and the reason: cell 1 = Platinum with the premium fact, cells 2 and 3 = Gold with the newcomer / debit-use fact; the premium fact is added only for premium clients")
def _():
    fact = {"premium_platinum": "you have our premium subscription", "newcomer_gold": "you joined the bank recently", "steady_spend_gold": "you pay with your debit card with us"}
    for p in OFFERS:
        m = p["meta"]; cid = m["client_id"]; ang, card = CELLS[m["pilot_cell"]][0], CELLS[m["pilot_cell"]][1]
        assert m["pilot_angle"] == ang and m["offer_card"] == card
        r = p["llm_input"]["reasons"]
        assert r[0] == fact[ang] and 1 <= len(r) <= 2, cid
        assert ("you have our premium subscription" in r) == bool(T.loc[cid, "premium"] or ang == "premium_platinum"), cid


@check("the welcome offer is absent from every pack while the setting is off, and equals the sheet's text when it is switched on")
def _():
    assert all("welcome_offer" not in p["llm_input"]["card"] and not p["meta"]["welcome_bonus_in_pack"] for p in OFFERS)
    assert not re.search(r"bonus points|welcome", json.dumps([p["llm_input"] for p in OFFERS]), re.I)
    x = RAW["Product terms"].iloc[2:].copy(); x.columns = list(x.iloc[0]); x = x.iloc[1:].set_index("Item")
    on = F.build(T.head(4000), welcome_bonus=True); one = [p for p in on if p["meta"]["status"] == "offer"][0]
    assert one["llm_input"]["card"]["welcome_offer"] == x.loc["Welcome offer", one["meta"]["offer_card"]]


@check("the may-say, must-not-say and required lists are the sheet's rows, word for word, and the required list holds the automated-call and decline lines")
def _():
    rows = lambda n: [str(v) for v in RAW[n][0].iloc[3:].dropna()]
    for p in OFFERS[:50]:
        i = p["llm_input"]
        assert i["may_say"] == rows("May say") and i["must_not_say"] == rows("Must not say") and i["must_include"] == rows("Required in every call")
    req = " ".join(OFFERS[0]["llm_input"]["must_include"]).lower()
    assert "automated call" in req and "decline" in req and "don't continue" in req


@check("every number the pack allows appears in a term of the pack, and every number in the terms is allowed (the later script checker needs exactly this list)")
def _():
    for p in OFFERS:
        i = p["llm_input"]; found = {n for v in i["card"].values() for n in F.NUM.findall(str(v))}
        assert found == set(i["allowed_numbers"]), (p["meta"]["client_id"], found)


@check("clients outside the call arm get no pack: with an arms table only 'call' clients are built, controls and unassigned ones are not")
def _():
    arms = pilot.assign(T, "check", "w1"); built = F.build(T, arms=arms)
    call = set(arms[arms.arm == "call"].client_id); ctrl = set(arms[arms.arm == "control"].client_id)
    got = {p["meta"]["client_id"] for p in built if p["meta"]["status"] == "offer"}
    assert got == call and not (got & ctrl) and len(call) + len(ctrl) == 1436
    assert all(p["meta"]["status"] == "control" for p in built if p["meta"]["client_id"] in ctrl)


@check("reproducible and independent of row order: building twice, and from a shuffled table, gives identical bytes")
def _():
    a = [F.canonical(p) for p in F.build(T)]
    assert a == [F.canonical(p) for p in F.build(T)]
    assert a == [F.canonical(p) for p in F.build(T.sample(frac=1, random_state=3))]


@check("no-call reasons are audit-only and follow the table: risk cut first, then no segment, then no debit spend")
def _():
    for p in PACKS:
        m = p["meta"]
        if m["status"] != "no_call": continue
        r = T.loc[m["client_id"]]
        want = "policy_risk_cut" if r.risk_excluded else "no_segment" if r.n_segments == 0 else "no_debit_spend" if not r.has_spend else "outside_pilot_rules"
        assert m["reason"] == want and "llm_input" not in p


@check("demo clients: 8 files, 2 + 2 + 2 clients from cells 1, 2, 3 in the call arm of the demo draw, plus a newcomer without debit spend and a risk-cut client that get no text")
def _():
    ids = demo.pick(T); files = sorted(int(p.stem) for p in DEMO.glob("*.json"))
    assert sorted(ids) == files and len(ids) == 8
    arms = pilot.assign(T, demo.DEMO_PILOT, "w1"); call = set(arms[arms.arm == "call"].client_id)
    cells = [int(T.loc[i, "pilot_cell"]) for i in ids]
    assert cells[:2] == [1, 1] and cells[2:4] == [2, 2] and cells[4:6] == [3, 3] and cells[6:] == [0, 0]
    assert all(i in call for i in ids[:6]) and T.loc[ids[2], "premium"] == 1 and T.loc[ids[3], "premium"] == 0
    assert T.loc[ids[6], "short_history"] and not T.loc[ids[6], "has_spend"] and T.loc[ids[7], "risk_excluded"] and T.loc[ids[7], "n_segments"] > 0
    for i in ids:
        d = json.loads((DEMO / f"{i}.json").read_text()); assert ("llm_input" in d) == (d["meta"]["status"] == "offer")


if __name__ == "__main__":
    for n, ok, m in RESULTS: print("PASS" if ok else "FAIL", n, m)
    print(f"{sum(o for _, o, _ in RESULTS)}/{len(RESULTS)} pass")
