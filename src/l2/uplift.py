"""Idea 3b: does total spend (all cards) rise when a client opens an amex? Event study in 30-day bins around the opening date, against clients
who never held an amex, given the same kind of anchor date.

bins (days from the anchor): -3 = [-90,-60), -2 = [-60,-30), -1 = [-30,0), 1 = [0,30), 2 = [30,60). A bin is used only if fully inside the data window.
Read: bins -3..-1 show whether spend was already rising BEFORE the card (a client who opens a card for a planned purchase); the ratio of bin 1 to bin -1
for openers divided by the same ratio for controls is the uplift estimate. It is still observational: it cannot tell "the card made them spend" from
"they were about to spend". Only a call / no-call pilot can.
"""
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.config import ASOF, SEED
from . import common
from .config import OUT, WINDOW_START

EDGES = {-3: (-90, -60), -2: (-60, -30), -1: (-30, 0), 1: (0, 30), 2: (30, 60)}
ESTABLISHED_MONTHS = 12


def bin_spend(anchors: pd.Series, t: pd.DataFrame, asof=ASOF) -> pd.DataFrame:
    """anchors: client_id -> anchor date. Returns client x bin spend; NaN where the bin is not fully observed."""
    a = anchors.rename("anchor").reset_index().rename(columns={anchors.index.name or "index": "client_id"})
    x = t[t.client_id.isin(a.client_id)][["client_id", "date", "amount_c"]].merge(a, on="client_id")
    x["rel"] = (x.date - x.anchor).dt.days
    out = pd.DataFrame(index=anchors.index)
    for k, (lo, hi) in EDGES.items():
        s = x[(x.rel >= lo) & (x.rel < hi)].groupby("client_id").amount_c.sum()
        ok = ((anchors + pd.Timedelta(days=lo)) >= WINDOW_START) & ((anchors + pd.Timedelta(days=hi)) <= asof)
        out[k] = np.where(ok, s.reindex(anchors.index).fillna(0.0), np.nan)
    return out


def build(asof=ASOF):
    p = clean.load_products(); c = clean.load_clients().set_index("client_id"); t = common.load_purchases(asof)
    am = p[p.is_amex]
    op = common.openers(ESTABLISHED_MONTHS)                                # 2025-09-29..2025-11-30: 90 days before and 30 after inside the data
    ctrl = c[~c.index.isin(am.client_id)].copy()                           # never held an amex up to asof
    rng = np.random.default_rng(SEED)
    anchors_c = pd.Series(rng.choice(op.start.values, len(ctrl)), index=ctrl.index)
    anchors_c = pd.to_datetime(anchors_c)
    ten = ctrl.tenure_months - (asof - anchors_c).dt.days / 30.4375
    anchors_c = anchors_c[ten >= ESTABLISHED_MONTHS]
    return bin_spend(op.start, t, asof), bin_spend(anchors_c, t, asof), op


def _mean_ratio(d: pd.DataFrame, num, den):
    x = d[[num, den]].dropna()
    return x[num].sum() / x[den].sum() if len(x) and x[den].sum() > 0 else np.nan


def estimate(O: pd.DataFrame, C: pd.DataFrame, draws=500):
    def stats(o, c):
        r = dict(post_over_pre_open=_mean_ratio(o, 1, -1), post_over_pre_ctrl=_mean_ratio(c, 1, -1),
                 pre_trend_open=_mean_ratio(o, -1, -3), pre_trend_ctrl=_mean_ratio(c, -1, -3),
                 post2_over_pre_open=_mean_ratio(o, 2, -1), post2_over_pre_ctrl=_mean_ratio(c, 2, -1))
        r["uplift_ratio"] = r["post_over_pre_open"] / r["post_over_pre_ctrl"]
        r["pre_trend_ratio"] = r["pre_trend_open"] / r["pre_trend_ctrl"]
        r["uplift2_ratio"] = r["post2_over_pre_open"] / r["post2_over_pre_ctrl"]
        return r
    point = stats(O, C); rng = np.random.default_rng(SEED); B = []
    for _ in range(draws):
        B.append(stats(O.iloc[rng.integers(0, len(O), len(O))], C.iloc[rng.integers(0, len(C), len(C))]))
    B = pd.DataFrame(B)
    rows = []
    for k, v in point.items():
        lo, hi = common.boot_ci(B[k].values); rows.append(dict(metric=k, value=v, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def bin_means(O, C):
    rows = []
    for name, d in (("openers", O), ("controls", C)):
        for k in EDGES:
            x = d[k].dropna(); rows.append(dict(group=name, bin=k, n=len(x), mean_spend=x.mean(), median_spend=x.median()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    O, C, op = build(); print("established openers", len(O), "controls", len(C))
    bm = bin_means(O, C); bm.to_csv(OUT / "uplift_bins.csv", index=False); print(bm.round(0).to_string())
    e = estimate(O, C); e.to_csv(OUT / "uplift_summary.csv", index=False); print(e.round(3).to_string())
