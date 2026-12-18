"""NEW block: how a client's relationship with the bank started, for the recent-joiner work.
Built from non-amex products only (savings, loan, Visa classic/gold = 'visa', premium). N = non-amex rows visible at the cutoff,
f = the client's first non-amex start, F = the rows of N that start on f (same-day ties all count).
Every column reads only starts before the cutoff (`asof.visible`), so nothing on or after the cutoff can enter; the tenure snapshot
is read only to place the join date, never to decide what the client held."""
import numpy as np, pandas as pd
from ..config import ASOF, TYPE
from ..population import visible

NAME = "joiner_events"
TYPES = ["savings", "loan", "visa", "premium"]
NCOL = {"savings": "n_savings_ever", "loan": "n_loans_ever", "visa": "n_visa_ever", "premium": "n_premium_ever"}
RULE = "start < cutoff (closed products count; a closure is not read)"
CATALOG = [
    dict(column="first_product_gap_days", description="days from the tenure-implied join date to the first non-amex product (signed, rounded)", source="products + clients.tenure_months", asof_rule="first start < cutoff; join date = as-of date minus tenure_months x 30.4375 days (+-1 month)", available_from="2024-01-01", note="empty without a non-amex product; near 0 for real new clients, large for long-standing clients whose first product in the file is not their first ever; continuous version of first_product_consistent (which is abs(gap) <= 60)"),
    dict(column="first_product_type", description="type of the first-day products: savings, loan, visa or premium; multi if the first day has several types; none if no non-amex product", source="products", asof_rule="first start < cutoff", available_from="2024-01-01", note="same-day ties all count (decision P7), so a bundle of two types on day one is multi"),
    dict(column="n_products_first_day", description="non-amex products that started on the client's first non-amex start date", source="products", asof_rule="first start < cutoff", available_from="2024-01-01", note="0 without a non-amex product; first day IN THE FILE, not necessarily the first ever for long-standing clients"),
    dict(column="n_products_first_7d", description="non-amex products started from the first start date to 7 days later (both ends included), before the cutoff", source="products", asof_rule="start in [f, f+7d] and start < cutoff", available_from="2024-01-01", note="counts only days before the cutoff, so a client whose first product is within 7 days of the cutoff has a shorter window; 0 without a non-amex product"),
    dict(column="visa_first_7d", description="1 if a Visa card started within 7 days of the first non-amex start (both ends included), else 0", source="products", asof_rule="start in [f, f+7d] and start < cutoff", available_from="2024-01-01", note="debit card taken at onboarding vs added later; 0 without a non-amex product (no history is not 'no Visa')"),
    dict(column="days_first_to_second_product", description="days from the first non-amex start date to the next later start date of a non-amex product", source="products", asof_rule="both start dates < cutoff", available_from="2024-01-01", note="empty if the client has only one start date before the cutoff; same-day products do not count as a second step"),
] + [dict(column=NCOL[ty], description=f"{ty} products started before the cutoff, closed ones included", source="products", asof_rule=RULE, available_from="2024-01-01", note="the 90-day windows of product_events miss older products") for ty in TYPES[:3]] \
  + [dict(column="n_premium_ever", description="premium subscriptions started before the cutoff, closed ones included", source="products", asof_rule=RULE, available_from="2024-01-01", note="re-subscriptions exist, so the count can exceed 1")]


def available(t, ctx): return True


def build_one(t, ctx):
    P = visible(ctx.prod, t); NA = P[~P.is_amex].assign(type=lambda d: d.product_name.map(TYPE))
    ids = ctx.clients.client_id; f = pd.DataFrame(index=ids); fx = lambda s: pd.Series(s).reindex(ids)
    fp = NA.groupby("client_id").start.min().rename("f")
    NA = NA.join(fp, on="client_id"); day = pd.Timedelta(days=1)
    F = NA[NA.start == NA.f]
    join = ASOF - pd.to_timedelta(ctx.clients.set_index("client_id").tenure_months * 30.4375, unit="D")
    f["first_product_gap_days"] = ((fx(fp) - join) / day).round()
    nty = F.groupby("client_id").type.nunique()
    one = F.groupby("client_id").type.first()
    f["first_product_type"] = fx(one.where(nty == 1, "multi")).fillna("none")
    f["n_products_first_day"] = fx(F.groupby("client_id").size()).fillna(0).astype(int)
    W = NA[NA.start <= NA.f + 7 * day]
    f["n_products_first_7d"] = fx(W.groupby("client_id").size()).fillna(0).astype(int)
    f["visa_first_7d"] = f.index.isin(W[W.type == "visa"].client_id).astype(int)
    later = NA[NA.start > NA.f].groupby("client_id").start.min()
    f["days_first_to_second_product"] = (fx(later) - fx(fp)) / day
    cnt = pd.crosstab(NA.client_id, NA.type).reindex(index=ids, columns=TYPES, fill_value=0)
    for ty in TYPES: f[NCOL[ty]] = cnt[ty].values
    return f
