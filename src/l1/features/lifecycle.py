"""NEW block: lifecycle. Where the client stands in the sequence of non-amex products (savings, loan, Visa, premium subscription):
months since the last product of each kind, acquisition momentum, breadth of recent acquisition, and the order of the last steps.
Built from the clean products only. Windows are [cutoff - w days, cutoff) on product start dates; a closure on or after the cutoff is not
yet known (asof.visible), so nothing on or after the cutoff day is read. A "day event" is one distinct start date of a client; products
started on the same day form one event and have no order, so ties are broken by the convention premium, loan, savings, visa."""
import numpy as np, pandas as pd
from ..config import TYPE
from ..population import visible

NAME = "lifecycle"
TYPES = ["savings", "loan", "visa", "premium"]
TIE = ["premium", "loan", "savings", "visa"]          # same-day tie-break order: the first listed type stands for the day
RANK = {ty: i for i, ty in enumerate(TIE)}

_ORD = "order of products visible in the file (thin before 2023), not the client's whole life"
CATALOG = [dict(column=f"days_since_last_{ty}", description=f"days from the latest {ty} product start to the cutoff", source="products", asof_rule="max start of that type < cutoff", available_from="2024-01-01",
                note="empty (NaN) if the client never started one before the cutoff") for ty in TYPES] + [
    dict(column="open_any_365d", description="non-amex products started in the last 365 days", source="products", asof_rule="start in [cutoff-365d, cutoff)", available_from="2024-01-01", note="0 when none"),
    dict(column="open_any_prior_90d", description="non-amex products started in the 90 days before the last 90 days", source="products", asof_rule="start in [cutoff-180d, cutoff-90d)", available_from="2024-01-01", note="0 when none"),
    dict(column="momentum_90", description="products started in the last 90 days minus products started in the 90 days before (positive = speeding up)", source="products", asof_rule="derived from the two windows", available_from="2024-01-01", note="0 when both windows are empty"),
    dict(column="n_types_open_90d", description="distinct product types among non-amex products started in the last 90 days", source="products", asof_rule="start in [cutoff-90d, cutoff)", available_from="2024-01-01", note="0 when none"),
    dict(column="n_day_events_ever", description="distinct start dates of non-amex products before the cutoff", source="products", asof_rule="start < cutoff", available_from="2024-01-01", note="0 = no visible history; separates 'no history' from 'other order' in the seq_ flags"),
    dict(column="last_product_type", description="type of the latest day event (savings, loan, visa, premium)", source="products", asof_rule="latest start < cutoff", available_from="2024-01-01",
         note="if several types start that day the first of premium, loan, savings, visa; empty (NaN) if no product"),
    dict(column="second_last_product_type", description="type of the day event before the latest", source="products", asof_rule="second latest distinct start date < cutoff", available_from="2024-01-01",
         note="same tie rule; empty (NaN) if fewer than two day events"),
    dict(column="last_two_pair", description="second_last_product_type>last_product_type as text", source="products", asof_rule="as the two columns above", available_from="2024-01-01", note="empty (NaN) if fewer than two day events"),
    dict(column="gap_last_two_days", description="days between the latest and the second latest distinct start date", source="products", asof_rule="as above", available_from="2024-01-01", note="empty (NaN) if fewer than two day events"),
    dict(column="last_product_still_open", description="1 if the latest product has no visible end at the cutoff, else 0", source="products", asof_rule="end hidden if >= cutoff", available_from="2024-01-01",
         note="latest product = a product of last_product_type started on the latest day (1 if any of them is open); empty (NaN) if no product"),
    dict(column="seq_savings_then_loan", description="1 if the first savings start is strictly earlier than the first loan start (both exist)", source="products", asof_rule="start < cutoff", available_from="2024-01-01", note=_ORD + "; 0 when not met"),
    dict(column="seq_loan_then_savings", description="1 if the first loan start is strictly earlier than the first savings start (both exist)", source="products", asof_rule="start < cutoff", available_from="2024-01-01", note=_ORD + "; 0 when not met"),
    dict(column="seq_visa_first", description="1 if the earliest day event contains a Visa product and a later day event exists", source="products", asof_rule="start < cutoff", available_from="2024-01-01", note=_ORD + "; 0 when not met"),
    dict(column="seq_premium_last", description="1 if the latest day event contains a premium subscription", source="products", asof_rule="latest start < cutoff", available_from="2024-01-01", note="no earlier event is required; 0 when not met or no history"),
]


def available(t, ctx): return True


def build_one(t, ctx):
    P = visible(ctx.prod, t); NA = P[~P.is_amex].assign(type=lambda d: d.product_name.map(TYPE))
    NA = NA.assign(rank=NA.type.map(RANK), open=NA.end.isna())
    ids = ctx.clients.client_id; f = pd.DataFrame(index=ids); fx = lambda s: pd.Series(s).reindex(ids)
    cnt = lambda e: fx(e.groupby("client_id").size()).fillna(0).astype(int)
    day = lambda w: t - pd.Timedelta(days=w)

    for ty in TYPES: f[f"days_since_last_{ty}"] = fx((t - NA[NA.type == ty].groupby("client_id").start.max()).dt.days)
    r90 = NA[NA.start >= day(90)]; prior = NA[(NA.start >= day(180)) & (NA.start < day(90))]
    f["open_any_365d"] = cnt(NA[NA.start >= day(365)]); f["open_any_prior_90d"] = cnt(prior)
    f["momentum_90"] = cnt(r90) - f["open_any_prior_90d"]
    f["n_types_open_90d"] = fx(r90.groupby("client_id").type.nunique()).fillna(0).astype(int)

    # one row per (client, start date): the tie-break rank that stands for the day, and the products of that rank still open
    ev = NA.groupby(["client_id", "start"]).agg(r=("rank", "min"), visa=("type", lambda s: (s == "visa").any()), prem=("type", lambda s: (s == "premium").any())).reset_index()
    top = NA.merge(ev[["client_id", "start", "r"]], on=["client_id", "start"]); top = top[top["rank"] == top.r]
    ev = ev.merge(top.groupby(["client_id", "start"]).open.max().rename("open_top").reset_index(), on=["client_id", "start"])
    ev = ev.sort_values(["client_id", "start"], ascending=[True, False]); ev["k"] = ev.groupby("client_id").cumcount()
    ev["type"] = ev.r.map(dict(enumerate(TIE))); n = ev.groupby("client_id").size()
    f["n_day_events_ever"] = fx(n).fillna(0).astype(int)

    L = ev[ev.k == 0].set_index("client_id"); S = ev[ev.k == 1].set_index("client_id"); E = ev[ev.k == n.reindex(ev.client_id).values - 1].set_index("client_id")
    f["last_product_type"] = fx(L.type); f["second_last_product_type"] = fx(S.type)
    f["last_two_pair"] = f.second_last_product_type + ">" + f.last_product_type
    f["gap_last_two_days"] = fx((L.start - S.start).dt.days)
    f["last_product_still_open"] = fx(L.open_top.astype(int))

    first = NA.groupby(["client_id", "type"]).start.min().unstack().reindex(ids).reindex(columns=TYPES)
    f["seq_savings_then_loan"] = (first.savings < first.loan).astype(int).values
    f["seq_loan_then_savings"] = (first.loan < first.savings).astype(int).values
    f["seq_visa_first"] = fx(E.visa & E.index.isin(S.index)).fillna(False).astype(int)   # a second (later) event exists if the client has a k == 1 event
    f["seq_premium_last"] = fx(L.prem).fillna(False).astype(int)
    return f
