"""What the client holds at the cutoff."""
import pandas as pd
from ..config import CC, DEBIT
from ..population import visible

NAME = "holdings"
RULE = "start < cutoff and not closed on or before cutoff"
CATALOG = [
    dict(column="active_debit_card", description="visa_gold, visa_classic or none (gold wins)", source="products", asof_rule=RULE, available_from="2024-01-01", note=""),
    dict(column="n_active_loans", description="number of active personal loans", source="products", asof_rule=RULE, available_from="2024-01-01", note=""),
    dict(column="n_active_savings", description="number of active savings accounts", source="products", asof_rule=RULE, available_from="2024-01-01", note=""),
    dict(column="loan_closed_last_90d", description="a loan ended in the 90 days before the cutoff", source="products", asof_rule="end in [cutoff-90d, cutoff)", available_from="2024-01-01", note="a closure on/after the cutoff is not yet known"),
    dict(column="months_since_amex_closed", description="months since a closed amex ended (lapsed clients only)", source="products", asof_rule="end < cutoff", available_from="2024-01-01", note="empty for everyone else"),
]


def available(t, ctx): return True


def build_one(t, ctx):
    P = visible(ctx.prod, t); held = P[P.end.isna()]
    f = pd.DataFrame(index=ctx.clients.client_id); fx = lambda s: pd.Series(s).reindex(f.index)
    v = held[held.product_name.isin(DEBIT)].assign(r=lambda d: d.product_name.eq("visa_gold")).sort_values("r", ascending=False).drop_duplicates("client_id")
    f["active_debit_card"] = fx(v.set_index("client_id").product_name).fillna("none")
    f["n_active_loans"] = fx(held[held.product_name == "personal_loan"].groupby("client_id").size()).fillna(0).astype(int)
    f["n_active_savings"] = fx(held[held.product_name == "savings_account"].groupby("client_id").size()).fillna(0).astype(int)
    loans = P[(P.product_name == "personal_loan") & P.end.notna()]
    f["loan_closed_last_90d"] = f.index.isin(loans[loans.end >= t - pd.Timedelta(days=90)].client_id).astype(int)
    a = P[P.product_name.isin(CC) & P.end.notna()]; closed = a.groupby("client_id").end.max()
    lapsed = set(a.client_id) - set(held[held.product_name.isin(CC)].client_id)
    f["months_since_amex_closed"] = fx(((t - closed).dt.days / 30.4375).round(1)).where(f.index.isin(lapsed))
    return f
