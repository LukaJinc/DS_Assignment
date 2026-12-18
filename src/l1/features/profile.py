"""Who the client is. Demographics are snapshots at the as-of date (the data has no history for them); tenure and premium are rebuilt at each cutoff."""
import numpy as np, pandas as pd
from ..config import RISK
from ..population import tenure_at, visible

NAME = "profile"
SNAP = "2026-01-01 snapshot used at every cutoff (no history exists); possible leak if opening a card changes it"
CATALOG = [
    dict(column="age", description="age in years", source="clients", asof_rule="snapshot", available_from="2024-01-01", note=SNAP),
    dict(column="city", description="city group", source="clients", asof_rule="snapshot", available_from="2024-01-01", note=SNAP),
    dict(column="income_monthly", description="monthly income, GEL", source="clients", asof_rule="snapshot", available_from="2024-01-01", note=SNAP),
    dict(column="risk_category", description="bank risk category", source="clients", asof_rule="snapshot", available_from="2024-01-01", note=SNAP),
    dict(column="log_income", description="log of income_monthly", source="clients", asof_rule="snapshot", available_from="2024-01-01", note=SNAP),
    dict(column="risk_code", description="risk 0 (very_low) to 4 (very_high)", source="clients", asof_rule="snapshot", available_from="2024-01-01", note=SNAP),
    dict(column="tenure_at_cutoff", description="months as a client at the cutoff (can be <= 0 before joining)", source="clients.tenure_months", asof_rule="tenure at as-of date minus months between cutoff and as-of date (+-1 month)", available_from="2024-01-01", note="tenure is only known at the as-of date"),
    dict(column="premium_at_cutoff", description="holds an active premium subscription at the cutoff", source="products", asof_rule="start < cutoff and not closed on or before cutoff", available_from="2024-01-01", note="rebuilt per cutoff (clients.client_tier is partly a consequence of opening)"),
]


def available(t, ctx): return True


def build_one(t, ctx):
    f = ctx.clients.set_index("client_id")[["age", "city", "income_monthly", "risk_category"]].copy()
    f["log_income"] = np.log(f.income_monthly); f["risk_code"] = f.risk_category.map(RISK); f["tenure_at_cutoff"] = tenure_at(ctx.clients, t).round(1)
    held = visible(ctx.prod, t); held = held[held.end.isna()]
    f["premium_at_cutoff"] = f.index.isin(held[held.product_name == "premium_subscription"].client_id).astype(int)
    return f
