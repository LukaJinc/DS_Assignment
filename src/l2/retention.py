"""Idea 3a: how long does an amex stay open? Kaplan-Meier from opening to a visible closure (closures dated after the as-of date are not known: decision P5).

Premium status is taken AT OPENING from the subscription events. clients.client_tier is partly a consequence of holding the card (decision C3):
44% of today's premium holders were not premium when they opened, and the snapshot makes the premium gap look much larger.
Only cards opened on/after config.RETENTION_FROM are used (older behaviour is not what a new card will do).
"""
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.asof import tenure_at
from src.l1.config import ASOF, SEED
from . import common
from .config import OUT, RETENTION_FROM

HORIZONS = (90, 180, 365)


def cards(asof=ASOF) -> pd.DataFrame:
    p = clean.load_products(); c = clean.load_clients().set_index("client_id")
    a = p[p.is_amex & (p.start >= RETENTION_FROM) & (p.start < asof)].copy()
    a["end_v"] = a.end.where(a.end < asof)                               # a closure on/after asof is not yet known
    a["dur"] = (a.end_v.fillna(asof) - a.start).dt.days.clip(lower=0)
    a["event"] = a.end_v.notna().astype(int)
    a["premium_open"] = 0
    # premium at the opening date of each card (per start date, so group by date)
    for d, idx in a.groupby("start").groups.items():
        a.loc[idx, "premium_open"] = common.premium_at(a.loc[idx, "client_id"].values, d, p).values
    a = a.join(c[["risk_category", "income_monthly"]], on="client_id")
    a["tenure_open"] = (c.tenure_months.reindex(a.client_id).values - (ASOF - a.start).dt.days.values / 30.4375)
    a["risk3"] = a.risk_category.map({"very_low": "low", "low": "low", "medium": "medium", "high": "high", "very_high": "high"})
    a["income_tercile"] = pd.qcut(a.income_monthly, 3, labels=["low", "mid", "high"]).astype(str)
    a["tenure_band"] = np.where(a.tenure_open <= 12, "<=12m", ">12m")
    a["card"] = a.product_name
    return a.reset_index(drop=True)


def km_curve(dur: np.ndarray, ev: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Survival at each day in grid (right-censored data)."""
    order = np.argsort(dur, kind="stable"); d = dur[order]; e = ev[order]; n = len(d)
    times = np.unique(d[e == 1]); S = np.ones(len(times)); s = 1.0
    at_risk = n - np.searchsorted(d, times, side="left")
    deaths = np.array([((d == t) & (e == 1)).sum() for t in times])
    S = np.cumprod(1 - deaths / at_risk)
    idx = np.searchsorted(times, grid, side="right") - 1
    return np.where(idx >= 0, S[np.maximum(idx, 0)], 1.0)


def summarise(a: pd.DataFrame, draws=300) -> dict:
    grid = np.arange(0, 366)
    S = km_curve(a.dur.values, a.event.values, grid)
    rng = np.random.default_rng(SEED); n = len(a); B = np.empty((draws, len(grid)))
    for b in range(draws):
        i = rng.integers(0, n, n); B[b] = km_curve(a.dur.values[i], a.event.values[i], grid)
    r = dict(n_cards=n, closures=int(a.event.sum()))
    for h in HORIZONS:
        r[f"surv_{h}d"] = S[h]; r[f"surv_{h}d_lo"], r[f"surv_{h}d_hi"] = common.boot_ci(B[:, h])
    r["months_alive_in_12m"] = np.trapezoid(S, grid) / 30.4375          # area under the curve over 365 days, in months (max 12)
    return r


def retention_table(a: pd.DataFrame) -> pd.DataFrame:
    rows = [dict(group="all", level="all", **summarise(a))]
    for g in ["card", "premium_open", "risk3", "income_tercile", "tenure_band"]:
        for lv, d in a.groupby(g):
            rows.append(dict(group=g, level=str(lv), **summarise(d)))
    return pd.DataFrame(rows)


def cell_table(a: pd.DataFrame, base: str, min_n=60) -> pd.DataFrame:
    """Premium-at-opening x risk(3 levels): the cells a client is placed in. A cell with fewer cards than min_n falls back to its premium level.
    `base` names the set of cards the curves come from (pooled 2023-2025, or the 2025 cohort)."""
    rows = []
    for (pr, rk), d in a.groupby(["premium_open", "risk3"]):
        use = d if len(d) >= min_n else a[a.premium_open == pr]
        rows.append(dict(base=base, premium_open=pr, risk3=rk, cell_n=len(d), fallback=len(d) < min_n, **summarise(use, draws=100)))
    return pd.DataFrame(rows)


def cohort_tables(a: pd.DataFrame):
    """Why the retention level cannot be pooled: survival and early closure by opening period.
    early = closed within 90 days, among cards with at least 90 days of follow-up."""
    a = a.assign(year=a.start.dt.year, quarter=a.start.dt.to_period("Q").astype(str)); rows = []
    for yr, d in a.groupby("year"):
        for pr, e in d.groupby("premium_open"):
            r = summarise(e, draws=100); rows.append(dict(year=yr, premium_open=pr, **{k: r[k] for k in ("n_cards", "surv_90d", "surv_365d", "surv_365d_lo", "surv_365d_hi", "months_alive_in_12m")}))
    full = a[(ASOF - a.start).dt.days >= 90].assign(early=lambda x: ((x.event == 1) & (x.dur <= 90)).astype(int))
    q = full.groupby("quarter").early.agg(early_closure_share="mean", n_cards="size").reset_index()
    q = q.merge(full.groupby(["quarter", "premium_open"]).early.mean().unstack().rename(columns={0: "early_non_premium", 1: "early_premium"}).reset_index(), on="quarter", how="left")
    cl = a[(a.event == 1) & (a.start >= pd.Timestamp("2025-01-01"))].end_v.dt.to_period("M").astype(str).value_counts().sort_index().rename_axis("closure_month").reset_index(name="closures_of_2025_cards")
    return pd.DataFrame(rows), q, cl


if __name__ == "__main__":
    a = cards(); print("cards", len(a), "closed", int(a.event.sum()))
    t = retention_table(a); t.to_csv(OUT / "retention_km.csv", index=False)
    cells = pd.concat([cell_table(a, "pooled_2023_2025"), cell_table(a[a.start >= pd.Timestamp("2025-01-01")], "cohort_2025")], ignore_index=True)
    cells.to_csv(OUT / "retention_cells.csv", index=False)
    by_year, by_q, by_m = cohort_tables(a)
    by_year.to_csv(OUT / "retention_by_year.csv", index=False); by_q.to_csv(OUT / "retention_early_closure.csv", index=False); by_m.to_csv(OUT / "retention_closure_months.csv", index=False)
    print(t[["group", "level", "n_cards", "closures", "surv_90d", "surv_365d", "surv_365d_lo", "surv_365d_hi", "months_alive_in_12m"]].round(3).to_string())
    print(cells[["base", "premium_open", "risk3", "cell_n", "fallback", "surv_365d", "months_alive_in_12m"]].round(3).to_string())
    print(by_year.round(3).to_string()); print(by_q.round(3).to_string())
