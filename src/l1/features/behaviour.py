"""Debit-card spending behaviour in the 60 days before the cutoff. Origin: first built in an earlier notebook (archived); logic unchanged and checked against an independent recompute from the raw files.
Transactions start on 2025-07-01, so a full 60-day window exists only from 2025-09-01: earlier cutoffs have NO rows (empty by design), not zeros."""
import numpy as np, pandas as pd
from ..config import BIG, LOOKBACK
from ..asof import category_caps, cap_amounts          # decision T8: the outlier cap lives in asof.py

NAME = "behaviour_60d"
RULE = "debit rows dated in [cutoff-60d, cutoff); each positive amount capped at the 99th percentile of its merchant category computed from debit rows dated before the cutoff"
CATALOG = [dict(column=c, description=d, source="transactions (debit cards)", asof_rule=RULE, available_from="2025-09-01", note="no rows before 2025-09-01: transactions start 2025-07-01") for c, d in [
    ("n_txn", "number of purchases"), ("spend_capped", "capped spend net of refunds, GEL"), ("median_amount", "median capped purchase; empty without purchases"),
    ("n_merchants", "distinct merchants"), ("n_categories", "distinct merchant categories"), ("big_ticket_share", "share of purchases in travel, electronics, home & decor; empty without purchases"),
    ("days_since_last_txn", "days since the last purchase; empty without purchases"), ("has_history", "1 if at least one purchase in the window"), ("lookback_days_available", "days of look-back actually available (60 when the window is full)")]]


def available(t, ctx): return (pd.Timestamp(t) - ctx.txc.date.min()).days >= LOOKBACK      # a shorter window would make zeros look like inactivity


def build_one(t, ctx):
    X = ctx.txc[ctx.txc.date < t]; f = pd.DataFrame(index=ctx.clients.client_id); fx = lambda s: pd.Series(s).reindex(f.index)
    caps = category_caps(X, t)
    W = X[X.date >= t - pd.Timedelta(days=LOOKBACK)]; pos = W[W.amount > 0].assign(a=lambda d: cap_amounts(d, caps)); neg = W[W.amount < 0]
    gp = pos.groupby("client_id")
    f["n_txn"] = fx(gp.size()).fillna(0).astype(int); f["spend_capped"] = (fx(gp.a.sum()).fillna(0) + fx(neg.groupby("client_id").amount.sum()).fillna(0)).round(2)
    f["median_amount"] = fx(gp.a.median()).round(2); f["n_merchants"] = fx(gp.merchant_id.nunique()).fillna(0).astype(int); f["n_categories"] = fx(gp.merchant_category.nunique()).fillna(0).astype(int)
    f["big_ticket_share"] = fx(pos.assign(b=pos.merchant_category.isin(BIG)).groupby("client_id").b.mean()).round(3)
    f["days_since_last_txn"] = fx((t - gp.date.max()).dt.days); f["has_history"] = (f.n_txn > 0).astype(int)
    f["lookback_days_available"] = min(LOOKBACK, (t - ctx.txc.date.min()).days)
    return f
