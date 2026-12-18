"""Shared inputs for Layer 2. Layer 2 reads the cleaned source (src.l1.clean, src.l1.asof) and nothing else from Layer 1:
no candidate list, no labels, no segments, no L1 features. Its population is defined here."""
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.asof import category_caps, cap_amounts, visible, tenure_at
from src.l1.config import ASOF
from .config import WINDOW_START


def load_purchases(asof=ASOF) -> pd.DataFrame:
    """All card purchases (debit + amex) dated before asof. `amount_c` = amount limited to the category p99 cap computed from earlier rows
    (decision T8); refunds stay negative so spend is net. Rows of loan/savings ids ('non_card', 528 rows) are not card spend and are dropped."""
    t = clean.load_transactions(kind="all", before=asof)
    t = t[t.card_type.isin(["debit", "amex"])].copy()
    t["amount_c"] = cap_amounts(t, category_caps(t, asof))
    return t


def premium_at(client_ids, t, prod: pd.DataFrame) -> pd.Series:
    """1 if the client has an active premium subscription at the start of day t (clients.client_tier is not used: decision C3)."""
    pr = prod[prod.product_name == "premium_subscription"]
    on = pr[(pr.start < t) & (pr.end.isna() | (pr.end >= t))].client_id.unique()
    return pd.Series(np.isin(np.asarray(client_ids), on).astype(int), index=client_ids)


def population(asof=ASOF) -> pd.DataFrame:
    """Layer 2 population: every client who holds no amex at the start of the as-of date (a closure on/after that date is not yet known: P5).
    Clients who closed an amex earlier stay in and are flagged `lapsed_amex`: whether to approach them is not decided here."""
    c = clean.load_clients().set_index("client_id"); p = clean.load_products()
    am = visible(p, asof); am = am[am.is_amex]
    holds = am[am.end.isna()].client_id.unique()
    pop = c.loc[~c.index.isin(holds), ["age", "city", "income_monthly", "risk_category"]].copy()
    pop["tenure_months"] = tenure_at(c.reset_index(), asof).reindex(pop.index).round(1)
    pop["premium"] = premium_at(pop.index, asof, p).values
    pop["lapsed_amex"] = pop.index.isin(am.client_id)
    pop["risk3"] = pop.risk_category.map({"very_low": "low", "low": "low", "medium": "medium", "high": "high", "very_high": "high"})
    return pop


def openers(min_tenure=None) -> pd.DataFrame:
    """Clients who opened an amex with 90 days of data before and 30 days after the opening (2025-09-29 .. 2025-11-30), one row per client.
    min_tenure: months as a client at opening (12 = 'established')."""
    p = clean.load_products(); c = clean.load_clients().set_index("client_id")
    op = p[p.is_amex & (p.start >= WINDOW_START + pd.Timedelta(days=90)) & (p.start < pd.Timestamp("2025-12-01"))].copy()
    op["tenure_open"] = c.tenure_months.reindex(op.client_id).values - (ASOF - op.start).dt.days.values / 30.4375
    if min_tenure is not None: op = op[op.tenure_open >= min_tenure]
    return op.drop_duplicates("client_id").set_index("client_id")


def wsum(P: pd.DataFrame, anchors: pd.Series, lo, hi, card=None) -> pd.Series:
    """Spend of each client in days [lo, hi) relative to its anchor date (all cards, or one card_type)."""
    a = pd.DataFrame({"client_id": anchors.index, "anchor": anchors.values})
    x = P if card is None else P[P.card_type == card]
    x = x[x.client_id.isin(a.client_id)][["client_id", "date", "amount_c"]].merge(a, on="client_id")
    rel = (x.date - x.anchor).dt.days
    return x[(rel >= lo) & (rel < hi)].groupby("client_id").amount_c.sum().reindex(anchors.index).fillna(0.0)


def boot_ci(draws: np.ndarray, level=0.95):
    a = (1 - level) / 2
    return float(np.nanquantile(draws, a)), float(np.nanquantile(draws, 1 - a))
