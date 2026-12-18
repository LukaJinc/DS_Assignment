"""Idea 4: loyalty offers.

Only offers that need an amex are an extra reason for the amex: 'any' offers also work on a Visa. Offers are live at the as-of date when
start <= asof <= end (offer 16 ended 2025-12-31). Eligibility: card (amex = Gold or Platinum, amex_platinum = Platinum only) and tier (premium offers need
an active premium subscription at the as-of date).
Reward units are not defined in the data (cashback 5-50, multiplier 2-20), so nothing here is valued in GEL; exposure is counted, not priced.

exposure(): per client without an amex, how many live amex-only offers sit at merchants the client bought from in the last 90 days, and the share of their spend there.
steering(): did holders move spend to the amex at an offer merchant after the offer started? (descriptive, 2-4 weeks of data, no causal claim)
"""
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.config import ASOF, SEED
from . import common
from .config import DATA, OUT, WINDOW_START


def live_offers(asof=ASOF) -> pd.DataFrame:
    o = pd.read_csv(DATA / "loyalty_offers.csv", parse_dates=["start_date", "end_date"])
    m = clean.load_merchants()[["merchant_id", "merchant_category"]]
    o = o.merge(m, on="merchant_id", how="left")
    o["live"] = (o.start_date <= asof) & (o.end_date >= asof)
    o["needs_amex"] = o.required_card_type.isin(["amex", "amex_platinum"])
    return o


def exposure(asof=ASOF, days=90) -> pd.DataFrame:
    o = live_offers(asof); o = o[o.live]
    cand = common.population(asof)
    t = common.load_purchases(asof); t = t[(t.card_type == "debit") & t.client_id.isin(cand.index) & (t.date >= asof - pd.Timedelta(days=days))]
    spend_total = t.groupby("client_id").amount_c.sum().rename("spend_90d")
    out = pd.DataFrame(index=cand.index).join(spend_total).fillna({"spend_90d": 0.0})
    prem = cand.premium == 1
    for card, ok_cards in (("gold", ["amex"]), ("plat", ["amex", "amex_platinum"])):
        oo = o[o.required_card_type.isin(ok_cards)]
        hit = t[["client_id", "transaction_id", "merchant_id", "amount_c"]].merge(oo[["merchant_id", "offer_id", "required_client_tier"]], on="merchant_id")
        hit = hit[(hit.required_client_tier == "any") | hit.client_id.map(prem).fillna(False).astype(bool)]      # premium offers need premium
        out[f"n_amex_offers_{card}"] = hit.groupby("client_id").offer_id.nunique().reindex(out.index).fillna(0).astype(int)
        sp = hit.drop_duplicates("transaction_id").groupby("client_id").amount_c.sum().reindex(out.index).fillna(0.0)   # a purchase counts once
        out[f"offer_spend_share_{card}"] = (sp / out.spend_90d.where(out.spend_90d > 0)).clip(upper=1)
    any_o = o[~o.needs_amex]
    hit = t.merge(any_o[["merchant_id", "offer_id", "required_client_tier"]], on="merchant_id")
    hit = hit[(hit.required_client_tier == "any") | hit.client_id.map(prem).fillna(False).astype(bool)]
    out["n_any_card_offers"] = hit.groupby("client_id").offer_id.nunique().reindex(out.index).fillna(0).astype(int)
    return out


def steering(asof=ASOF, draws=500) -> pd.DataFrame:
    """Amex share of spend at the offer merchant, pre vs post offer start, among clients who held an amex all window and used both cards.
    Compared across eligible vs not eligible (tier or Platinum-only). Post window = start..12-31, pre window = the same length before the start."""
    p = clean.load_products(); t = common.load_purchases(asof)
    o = live_offers(asof); o = o[o.needs_amex & (o.start_date <= pd.Timestamp("2025-12-31") - pd.Timedelta(days=9))]
    am = p[p.is_amex & (p.start <= WINDOW_START) & (p.end.isna() | (p.end >= asof))].drop_duplicates("client_id").set_index("client_id")
    both = t[t.client_id.isin(am.index)].groupby(["client_id", "card_type"]).size().unstack(fill_value=0)
    ids = both[(both.amex > 0) & (both.debit > 0)].index
    rows = []
    for r in o.itertuples():
        L = (asof - r.start_date).days; pre0 = r.start_date - pd.Timedelta(days=L)
        x = t[(t.merchant_id == r.merchant_id) & t.client_id.isin(ids) & (t.date >= pre0)].copy(); x["post"] = x.date >= r.start_date
        prem = common.premium_at(ids, r.start_date, p)
        elig = ((prem == 1) | (r.required_client_tier == "any")) & ((am.reindex(ids).product_name == "amex_platinum") | (r.required_card_type == "amex"))
        g = x.groupby(["client_id", "post", "card_type"]).amount_c.sum().unstack(fill_value=0).reindex(columns=["amex", "debit"], fill_value=0).reset_index()
        g["offer_id"] = r.offer_id; g["eligible"] = g.client_id.map(elig).astype(bool); rows.append(g)
    G = pd.concat(rows, ignore_index=True)
    def share(d): return d.amex.sum() / (d.amex.sum() + d.debit.sum()) if (d.amex.sum() + d.debit.sum()) > 0 else np.nan
    def stat(d):
        r = {}
        for e in (True, False):
            for po in (False, True): r[(e, po)] = share(d[(d.eligible == e) & (d.post == po)])
        r["change_eligible"] = r[(True, True)] - r[(True, False)]; r["change_not_eligible"] = r[(False, True)] - r[(False, False)]
        r["difference_in_change"] = r["change_eligible"] - r["change_not_eligible"]; return r
    point = stat(G); cl = G.client_id.unique(); rng = np.random.default_rng(SEED); byc = {k: v for k, v in G.groupby("client_id")}; B = []
    for _ in range(draws):
        B.append(stat(pd.concat([byc[c] for c in rng.choice(cl, len(cl))], ignore_index=True)))
    B = pd.DataFrame(B)
    rows = []
    for k in ("change_eligible", "change_not_eligible", "difference_in_change"):
        lo, hi = common.boot_ci(B[k].values); rows.append(dict(metric=k, value=point[k], ci_low=lo, ci_high=hi))
    n = G.groupby(["eligible", "post"]).size()
    return pd.DataFrame(rows).assign(client_offer_cells=len(G), clients=len(cl))


if __name__ == "__main__":
    o = live_offers(); print("offers", len(o), "live", int(o.live.sum()), "live amex-only", int((o.live & o.needs_amex).sum()))
    e = exposure(); e.to_csv(OUT / "offer_exposure.csv"); print(e.describe().round(3).to_string())
    print("clients with >=1 amex-only offer at a merchant they use: gold", round((e.n_amex_offers_gold > 0).mean(), 3), "plat", round((e.n_amex_offers_plat > 0).mean(), 3))
    s = steering(); s.to_csv(OUT / "offer_steering.csv", index=False); print(s.round(4).to_string())
