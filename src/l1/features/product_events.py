"""NEW block: product history events. Built from non-amex products only (savings, loan, Visa classic/gold = 'visa', premium).
Supports the recent-joiner segment (days since the first non-amex product) and any 'what did the client just do' feature.
Windows are [cutoff - w days, cutoff) on product start (or end) dates, so nothing on or after the cutoff is read."""
import numpy as np, pandas as pd
from ..config import ASOF, TYPE
from ..population import visible

NAME = "product_events"
OPEN_W, CLOSE_W, FOK_W = (30, 60, 90, 180), (90, 180), (30, 90)
TYPES = ["savings", "loan", "visa", "premium"]

CATALOG = [
    dict(column="days_since_first_nonamex_product", description="days from the client's first non-amex product to the cutoff", source="products", asof_rule="first start < cutoff", available_from="2024-01-01", note="first product IN THE FILE: only the first product ever for clients who joined recently (see first_product_consistent)"),
    dict(column="first_product_consistent", description="1 if the first non-amex product started within 60 days of the tenure-implied join date, else 0", source="products + clients.tenure_months", asof_rule="join date = as-of date minus tenure_months x 30.4375 days (+-1 month)", available_from="2024-01-01", note="0 for most long-standing clients: their first product in the file is not their first product ever"),
    dict(column="n_nonamex_ever", description="non-amex products started before the cutoff", source="products", asof_rule="start < cutoff", available_from="2024-01-01", note=""),
    dict(column="n_types_ever", description="distinct non-amex product types started before the cutoff (of 4)", source="products", asof_rule="start < cutoff", available_from="2024-01-01", note=""),
    dict(column="days_since_last_product_opened", description="days since the latest product of any kind was opened", source="products", asof_rule="max start < cutoff", available_from="2024-01-01", note="same definition as the first master table (archived)"),
] + [dict(column=f"open_{ty}_{w}d", description=f"{ty} products opened in the last {w} days", source="products", asof_rule=f"start in [cutoff-{w}d, cutoff)", available_from="2024-01-01", note="") for w in OPEN_W for ty in TYPES + ["any"]] \
  + [dict(column=f"close_{ty}_{w}d", description=f"{ty} products closed in the last {w} days", source="products", asof_rule=f"end in [cutoff-{w}d, cutoff)", available_from="2024-01-01", note="a closure on/after the cutoff is not yet known") for w in CLOSE_W for ty in TYPES] \
  + [dict(column=f"close_any_{w}d", description=f"non-amex products closed in the last {w} days", source="products", asof_rule=f"end in [cutoff-{w}d, cutoff)", available_from="2024-01-01", note="") for w in (30, 90, 180)] \
  + [dict(column=f"open_first_of_kind_{w}d", description=f"products opened in the last {w} days that were the client's first of that product kind", source="products", asof_rule="same-day ties are both first", available_from="2024-01-01", note="") for w in FOK_W]


def available(t, ctx): return True


def build_one(t, ctx):
    P = visible(ctx.prod, t); NA = P[~P.is_amex].assign(type=lambda d: d.product_name.map(TYPE))
    ids = ctx.clients.client_id; f = pd.DataFrame(index=ids); fx = lambda s: pd.Series(s).reindex(ids)
    fp = NA.groupby("client_id").start.min().reindex(ids)
    join = ASOF - pd.to_timedelta(ctx.clients.set_index("client_id").tenure_months * 30.4375, unit="D")
    f["days_since_first_nonamex_product"] = (t - fp).dt.days
    f["first_product_consistent"] = ((fp - join).abs().dt.days <= 60).astype(float).where(fp.notna())
    f["n_nonamex_ever"] = fx(NA.groupby("client_id").size()).fillna(0).astype(int)
    f["n_types_ever"] = fx(NA.groupby("client_id").type.nunique()).fillna(0).astype(int)
    f["days_since_last_product_opened"] = (t - P.groupby("client_id").start.max()).dt.days.reindex(ids)
    for w in OPEN_W:
        e = NA[NA.start >= t - pd.Timedelta(days=w)]; cnt = pd.crosstab(e.client_id, e.type).reindex(index=ids, columns=TYPES, fill_value=0)
        for ty in TYPES: f[f"open_{ty}_{w}d"] = cnt[ty].values
        f[f"open_any_{w}d"] = cnt.sum(axis=1).values
    C = NA[NA.end.notna()]
    for w in CLOSE_W:
        e = C[C.end >= t - pd.Timedelta(days=w)]; cnt = pd.crosstab(e.client_id, e.type).reindex(index=ids, columns=TYPES, fill_value=0)
        for ty in TYPES: f[f"close_{ty}_{w}d"] = cnt[ty].values
    for w in (30, 90, 180): f[f"close_any_{w}d"] = fx(C[C.end >= t - pd.Timedelta(days=w)].groupby("client_id").size()).fillna(0).astype(int)
    for w in FOK_W: f[f"open_first_of_kind_{w}d"] = fx(NA[(NA.start >= t - pd.Timedelta(days=w)) & NA.first_of_kind].groupby("client_id").size()).fillna(0).astype(int)
    return f
