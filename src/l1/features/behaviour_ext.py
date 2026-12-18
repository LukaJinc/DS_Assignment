"""Extra debit-card spending features for the established-client spending rules (the Spending idea group, EDA/L1_Catalogue.ipynb section 3).
Same window, outlier cap (T8), refund handling (T5) and availability rule as behaviour_60d: debit rows in [cutoff-60d, cutoff), purchases capped per
merchant category at the p99 of rows dated before the cutoff, refunds netted in spend sums only, no rows before 2025-09-01.
Adds: spend relative to income, the last 30 days against the 30 before, ticket-size statistics, a five-group category mix and purchase frequency."""
import numpy as np, pandas as pd
from ..config import LOOKBACK
from ..asof import category_caps, cap_amounts

NAME = "behaviour_ext"
RULE = ("debit rows dated in [cutoff-60d, cutoff), W2 = last 30 days, W1 = the 30 days before; purchases (amount > 0) capped at the 99th percentile of their merchant "
        "category computed from debit rows dated before the cutoff; refunds (amount < 0) only netted in spend sums")
SMOOTH = 50.0                                       # GEL, fixed before any outcome was seen: about one fuel purchase
MIN_PURCH = 5                                       # quantiles and top_ticket_share need at least this many purchases
GROUPS = {"share_everyday": ["groceries", "fuel", "transportation"], "share_lifestyle": ["dining", "fashion", "health & beauty"],
          "share_travel": ["travel & vacations"], "share_bigdecor": ["electronics", "home & decor"], "share_other": ["other"]}
_D = [
    ("spend_to_income", "spend_capped of behaviour_60d divided by two months of income_monthly; income is an undated snapshot (C4)"),
    ("spend_30d", "capped spend net of refunds in the last 30 days of the window, GEL; 0 without rows"),
    ("spend_prev_30d", "capped spend net of refunds in the 30 days before that, GEL; 0 without rows"),
    ("spend_growth_30v30", "log((spend_30d + 50) / (spend_prev_30d + 50)); empty when growth_defined is 0 (both halves below 50 GEL)"),
    ("growth_defined", "1 if spend_30d or spend_prev_30d is at least 50 GEL, else 0"),
    ("max_ticket", "largest capped purchase in the window, GEL; empty without purchases (a maximum of nothing, not 0)"),
    ("ticket_p75", "75th percentile of capped purchases (linear interpolation); empty with fewer than 5 purchases"),
    ("ticket_p90", "90th percentile of capped purchases; empty with fewer than 5 purchases"),
    ("top_ticket_share", "share of capped purchase spend in the largest ceil(10% x n) purchases; refunds excluded; empty with fewer than 5 purchases"),
    ("share_everyday", "capped purchase spend in groceries, fuel, transportation / capped purchase spend; empty without purchases"),
    ("share_lifestyle", "dining, fashion, health & beauty / capped purchase spend; empty without purchases"),
    ("share_travel", "travel & vacations / capped purchase spend; empty without purchases"),
    ("share_bigdecor", "electronics, home & decor / capped purchase spend; empty without purchases"),
    ("share_other", "category 'other' / capped purchase spend; empty without purchases; 'other' loses 28% of its spend to the cap, so this is a check column"),
    ("n_active_days", "distinct calendar days with at least one purchase in the window; 0 without purchases"),
    ("txn_per_active_day", "number of purchases / n_active_days; empty without purchases")]
CATALOG = [dict(column=c, description=d, source="transactions (debit cards), clients (income for spend_to_income)", asof_rule=RULE, available_from="2025-09-01",
                note="no rows before 2025-09-01: transactions start 2025-07-01. The 2025-09-01 cap rests on two months of rows. The 31st of each month is missing from the data; "
                     "both 30-day halves have 29 observed days at every cutoff (asserted in the build test), so no rescaling") for c, d in _D]


def available(t, ctx): return (pd.Timestamp(t) - ctx.txc.date.min()).days >= LOOKBACK      # same rule as behaviour_60d


def build_one(t, ctx):
    X = ctx.txc[ctx.txc.date < t]; f = pd.DataFrame(index=ctx.clients.client_id); fx = lambda s: pd.Series(s).reindex(f.index)
    caps = category_caps(X, t); t2 = t - pd.Timedelta(days=LOOKBACK // 2)
    W = X[X.date >= t - pd.Timedelta(days=LOOKBACK)]; pos = W[W.amount > 0].assign(a=lambda d: cap_amounts(d, caps)); neg = W[W.amount < 0]
    half = lambda P, N, lo, hi: (fx(P[(P.date >= lo) & (P.date < hi)].groupby("client_id").a.sum()).fillna(0) + fx(N[(N.date >= lo) & (N.date < hi)].groupby("client_id").amount.sum()).fillna(0))
    lo = t - pd.Timedelta(days=LOOKBACK)
    f["spend_to_income"] = (half(pos, neg, lo, t).values / (2 * ctx.clients.set_index("client_id").income_monthly)).round(4)
    f["spend_30d"] = half(pos, neg, t2, t).round(2); f["spend_prev_30d"] = half(pos, neg, lo, t2).round(2)
    f["growth_defined"] = ((f.spend_30d >= SMOOTH) | (f.spend_prev_30d >= SMOOTH)).astype(int)
    f["spend_growth_30v30"] = np.log((f.spend_30d + SMOOTH) / (f.spend_prev_30d + SMOOTH)).where(f.growth_defined == 1).round(4)
    gp = pos.groupby("client_id"); n = fx(gp.size()).fillna(0).astype(int); enough = n >= MIN_PURCH
    f["max_ticket"] = fx(gp.a.max()).round(2)
    f["ticket_p75"] = fx(gp.a.quantile(0.75)).where(enough).round(2); f["ticket_p90"] = fx(gp.a.quantile(0.90)).where(enough).round(2)
    s = pos.sort_values(["client_id", "a"], ascending=[True, False]); k = np.ceil(0.1 * s.client_id.map(n)); top = s[s.groupby("client_id").cumcount() < k]
    f["top_ticket_share"] = (fx(top.groupby("client_id").a.sum()) / fx(gp.a.sum())).where(enough).round(4)
    for c, cats in GROUPS.items(): f[c] = (fx(pos[pos.merchant_category.isin(cats)].groupby("client_id").a.sum()).fillna(0) / fx(gp.a.sum())).round(4)
    f["n_active_days"] = fx(gp.date.nunique()).fillna(0).astype(int); f["txn_per_active_day"] = (n / f.n_active_days.where(f.n_active_days > 0)).round(3)
    return f
