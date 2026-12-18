"""Layer 2 checks: `python -m src.l2.checks`. Several recompute a number from the RAW files, not from the clean tables the modules use."""
import re
from pathlib import Path
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.config import ASOF, DATA
from . import common, offers, retention
from .config import OUT, WINDOW_START
from .facts import load_facts

RESULTS = []


def check(name):
    def deco(f):
        try: f(); RESULTS.append((name, True, ""))
        except AssertionError as e: RESULTS.append((name, False, str(e)))
        return f
    return deco


T = pd.read_csv(OUT / "l2_client_table.csv", index_col=0)
PRM = pd.read_csv(OUT / "points_parameters.csv").set_index("parameter").estimate


@check("independence: Layer 2 code imports only the clean source (clean, asof, config) from Layer 1 and never reads L1 spine, labels, segments or features")
def _():
    bad = []
    for f in Path(__file__).parent.glob("*.py"):
        if f.name == "checks.py": continue
        s = f.read_text()
        for m in re.findall(r"from src\.l1(?:\.(\w+))? import ([\w, ]+)", s):
            mods = [m[0]] if m[0] else [x.strip() for x in m[1].split(",")]
            bad += [(f.name, x) for x in mods if x not in ("clean", "asof", "config")]
        bad += [(f.name, w) for w in ("spine.csv", "label_next_month", "behaviour_60d", "l1.rules", "l1.features", "l1.segments", "l1.load", "l1.population", "cv_group", "DIRS[") if w in s]
    assert not bad, bad


@check("independence: no ranking, priority or call-decision column in the client table (Layer 3)")
def _():
    assert not [c for c in T.columns if re.search(r"rank|priority|score|call|propensity|p_open", c)], [c for c in T.columns if re.search(r"rank|priority|score|call", c)]


@check("facts: fees, welcome points and limits match the fact sheet text")
def _():
    F = load_facts()
    assert F["fee"] == {"visa_classic": 20, "visa_gold": 40, "amex_gold": 40, "amex_platinum": 60}, F["fee"]
    assert F["welcome"]["amex_gold"] == 5000 and F["welcome"]["amex_platinum"] == 10000
    assert F["limit"]["amex_gold"] == 5000 and F["limit"]["amex_platinum"] == 15000
    assert F["rate"][("amex_platinum", "premium")] == 2.4 and len(F["rate"]) == 8


@check("population: clients with no amex held at the as-of date, recomputed from products_hist.csv (raw)")
def _():
    r = pd.read_csv(DATA / "products_hist.csv"); r["s"] = pd.to_datetime(r.start_date, format="%m/%d/%Y"); r["e"] = pd.to_datetime(r.end_date, format="%m/%d/%Y")
    a = r[r.product_name.str.startswith("amex") & (r.s < ASOF) & (r.e.isna() | (r.e >= ASOF))].client_id.unique()
    expect = set(range(1, 10001)) - set(a) if r.client_id.min() == 1 else set(r.client_id.unique()) - set(a)
    assert len(T) == len(expect) and T.index.is_unique and set(T.index) == expect, (len(T), len(expect))


@check("purchases: nothing on or after the as-of date is used")
def _():
    assert common.load_purchases().date.max() < ASOF


@check("points: window spend of 5 clients equals a raw-file recompute (clients with no capped purchase)")
def _():
    raw = pd.read_csv(DATA / "transactions.csv"); raw["d"] = pd.to_datetime(raw.transaction_date, format="%m/%d/%Y")
    card = pd.read_csv(DATA / "products_hist.csv").set_index("product_id").product_name
    raw["card"] = raw.product_id.map(card); raw = raw[raw.card.isin(["visa_classic", "visa_gold"]) & (raw.d < ASOF)]
    pur = common.load_purchases(); capped = pur[pur.amount_c < pur.amount - 1e-9].client_id.unique()
    ok = T[(T.spend_window > 0) & ~T.index.isin(capped)].sample(5, random_state=1).index
    for cid in ok:
        s = raw[raw.client_id == cid].amount.sum()
        assert abs(s - T.loc[cid, "spend_window"]) < 0.01, (cid, s, T.loc[cid, "spend_window"])


@check("points: both readings follow their formulas row by row (moved = shift*S*(rate gap), added = a*S*rate_amex); added >= 0, moved >= 0")
def _():
    d = T[T.has_spend]
    assert np.allclose(PRM["shift"] * d.annual_spend * (d.rate_gold - d.rate_now).clip(lower=0), d.pts_moved_gold, rtol=1e-9)
    assert np.allclose(PRM["a"] * d.annual_spend * d.rate_plat, d.pts_added_plat, rtol=1e-9)
    assert (d.pts_moved_gold >= 0).all() and (d.pts_added_gold > 0).all() and (d.pts_moved_plat >= d.pts_moved_gold - 1e-9).all()


@check("points: break-even v * points equals the fee, in both readings")
def _():
    for rd in ("moved", "added"):
        d = T[T[f"breakeven_v_{rd}_gold"].notna()]
        assert np.allclose(d[f"breakeven_v_{rd}_gold"] * d[f"pts_{rd}_gold"], 40)
        d = T[T[f"breakeven_v_{rd}_plat"].notna()]
        assert np.allclose(d[f"breakeven_v_{rd}_plat"] * d[f"pts_{rd}_plat"], 60)


@check("points: 'all' means net > 0 in every reading and annualisation; 'none' means in none; labels agree with the numbers")
def _():
    d = T[T.has_spend]; v = 0.01
    nets = [d[f"pts_{rd}_gold{tag}"] * v - 40 for rd in ("moved", "added") for tag in ("", "_alt")]
    pos = sum((n > 0).astype(int) for n in nets)
    exp = np.where(pos == 4, "all", np.where(pos == 0, "none", "some"))
    assert (d["case_gold_v0.01"].values == exp).all()


@check("exposure: for clients who did not join inside the window the two annualisations are identical; annual spend uses days since the implied join date")
def _():
    d = T[T.has_spend & ~T.short_history]
    assert np.allclose(d.annual_spend, d.annual_spend_alt) and np.allclose(d.exposure_days, 184)
    s = T[T.has_spend & T.short_history]
    assert np.allclose(s.annual_spend, s.spend_window * 365 / (s.tenure_months * 30.4375).clip(lower=30, upper=184))


@check("retention: Kaplan-Meier equals the plain share when nothing is censored")
def _():
    d = np.array([5, 10, 10, 30, 40, 100]); e = np.ones(6, int)
    S = retention.km_curve(d, e, np.array([0, 9, 10, 29, 100]))
    assert np.allclose(S, [1, 5 / 6, 3 / 6, 3 / 6, 0], atol=1e-9), S


@check("retention: premium at opening is never 1 where today's tier is standard (C3: tier follows opening)")
def _():
    a = retention.cards(); c = clean.load_clients().set_index("client_id")
    assert ((a.premium_open == 1) & (a.client_id.map(c.client_tier) == "standard")).sum() == 0


@check("retention: a closure dated on/after the as-of date is not counted as a closure")
def _():
    a = retention.cards(); p = clean.load_products()
    late = p[p.is_amex & (p.end >= ASOF)].client_id
    assert (a[a.client_id.isin(late)].event == 0).all()


@check("retention: the 2025-cohort cells use only cards opened in 2025, the pooled cells all cards from 2023")
def _():
    c = pd.read_csv(OUT / "retention_cells.csv"); a = retention.cards()
    n25 = int((a.start >= "2025-01-01").sum())
    assert c[c.base == "cohort_2025"].cell_n.sum() == n25 and c[c.base == "pooled_2023_2025"].cell_n.sum() == len(a)


@check("offers: expired offer 16 is not live; live amex-only offers = 16")
def _():
    o = offers.live_offers()
    assert not o.loc[o.offer_id == 16, "live"].iloc[0] and int((o.live & o.needs_amex).sum()) == 16


@check("offers: a standard client never counts more offers than the live amex-only offers without a premium requirement")
def _():
    e = pd.read_csv(OUT / "offer_exposure.csv", index_col=0); o = offers.live_offers(); o = o[o.live & o.needs_amex]
    std = T[T.premium == 0].index
    assert e.loc[std, "n_amex_offers_gold"].max() <= len(o[(o.required_client_tier == "any") & (o.required_card_type == "amex")])


@check("uplift: openers sit in the window that leaves 90 days before and 30 after; every used bin is inside the data")
def _():
    from . import uplift
    O, C, op = uplift.build()
    assert op.start.min() >= WINDOW_START + pd.Timedelta(days=90) and op.start.max() < pd.Timestamp("2025-12-01")
    assert O[[-3, -2, -1, 1]].notna().all().all()


@check("expected extra spend exists only for established clients with spend; default card is Gold for everyone")
def _():
    assert T.exp_extra_spend_12m_2025.notna().sum() == int((T.established & T.has_spend).sum()) and (T.default_card == "amex_gold").all()


if __name__ == "__main__":
    for n, ok, m in RESULTS: print("PASS" if ok else "FAIL", n, m)
    print(f"{sum(o for _, o, _ in RESULTS)}/{len(RESULTS)} pass")
