"""Spending-pattern features for the liquidity-stress and big-ticket ideas (the Spending idea group, EDA/L1_Catalogue.ipynb section 3).
Same window, outlier cap (T8) and availability rule as behaviour_ext: debit purchases (amount > 0) in [cutoff-60d, cutoff), each capped at the p99 of its
merchant category computed from rows before the cutoff; no rows before 2025-09-01. Day 31 never occurs in the data (T7), so day-of-month shares use days 1-30.
Adds: share of spend late in the month (and its placebo, early in the month), tickets relative to the client's own median and to income, a durable/travel purchase flag."""
import numpy as np, pandas as pd
from ..config import LOOKBACK
from ..asof import category_caps, cap_amounts

NAME = "spend_patterns"
RULE = ("debit purchases (amount > 0) dated in [cutoff-60d, cutoff), capped at the 99th percentile of their merchant category computed from debit rows dated before "
        "the cutoff; day-of-month shares use the calendar day of the purchase date")
MIN_FOR_TICKET = 5        # a median and an outlier count need at least this many purchases
MIN_FOR_SHARE = 8         # a day-of-month share needs at least this many purchases
LATE_FROM, EARLY_TO = 21, 10
BIG_CATS = ["electronics", "home & decor", "travel & vacations"]
_D = [
    ("n_purchases", "number of purchases in the window; 0 without purchases"),
    ("median_ticket", "median capped purchase; empty with fewer than 5 purchases"),
    ("max_ticket_ratio", "largest capped purchase / median_ticket; empty with fewer than 5 purchases"),
    ("n_outliers_5x", "purchases above 5 times median_ticket; empty with fewer than 5 purchases"),
    ("max_ticket_to_income", "largest capped purchase / income_monthly; income is an undated snapshot (C4); empty without purchases"),
    ("big_durable_travel_500", "1 if any capped purchase of at least 500 GEL in electronics, home & decor or travel & vacations, else 0"),
    ("big_durable_travel_1000", "1 if any capped purchase of at least 1,000 GEL in electronics, home & decor or travel & vacations, else 0"),
    ("big_durable_travel_2000", "1 if any capped purchase of at least 2,000 GEL in electronics, home & decor or travel & vacations, else 0"),
    ("big_durable_travel_5000", "1 if any capped purchase of at least 5,000 GEL in electronics, home & decor or travel & vacations, else 0"),
    ("month_end_share", "capped purchase spend on days 21-30 of the month / total capped purchase spend; empty with fewer than 8 purchases (expected value about one third)"),
    ("early_share", "capped purchase spend on days 1-10 of the month / total capped purchase spend; placebo for month_end_share; empty with fewer than 8 purchases")]
CATALOG = [dict(column=c, description=d, source="transactions (debit cards), clients (income for max_ticket_to_income)", asof_rule=RULE, available_from="2025-09-01",
                note="no rows before 2025-09-01: transactions start 2025-07-01. The 31st of each month is missing from the data (T7). The 2025-09-01 cap rests on two months of rows")
           for c, d in _D]


def available(t, ctx): return (pd.Timestamp(t) - ctx.txc.date.min()).days >= LOOKBACK      # same rule as behaviour_60d


def build_one(t, ctx):
    X = ctx.txc[ctx.txc.date < t]; f = pd.DataFrame(index=ctx.clients.client_id); fx = lambda s: pd.Series(s).reindex(f.index)
    caps = category_caps(X, t); W = X[X.date >= t - pd.Timedelta(days=LOOKBACK)]
    pos = W[W.amount > 0].assign(a=lambda d: cap_amounts(d, caps)); gp = pos.groupby("client_id")
    n = fx(gp.size()).fillna(0).astype(int); f["n_purchases"] = n
    med = fx(gp.a.median()); tot = fx(gp.a.sum()); mx = fx(gp.a.max())
    ok_t = n >= MIN_FOR_TICKET; ok_s = n >= MIN_FOR_SHARE
    f["median_ticket"] = med.where(ok_t).round(2)
    f["max_ticket_ratio"] = (mx / med.where(med > 0)).where(ok_t).round(3)
    pos = pos.assign(med=pos.client_id.map(med)); out = pos[pos.a > 5 * pos.med]
    f["n_outliers_5x"] = fx(out.groupby("client_id").size()).fillna(0).where(ok_t).astype("Int64")
    f["max_ticket_to_income"] = (mx / ctx.clients.set_index("client_id").income_monthly).round(4)
    big = pos[pos.merchant_category.isin(BIG_CATS)]
    for thr in (500, 1000, 2000, 5000): f[f"big_durable_travel_{thr}"] = big[big.a >= thr].groupby("client_id").size().reindex(f.index).fillna(0).gt(0).astype(int)
    day = pos.date.dt.day
    for col, mask in (("month_end_share", day >= LATE_FROM), ("early_share", day <= EARLY_TO)):
        f[col] = (fx(pos[mask].groupby("client_id").a.sum()).fillna(0) / tot.where(tot > 0)).where(ok_s).round(4)
    return f
