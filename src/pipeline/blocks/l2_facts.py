"""Block `l2_facts`: what Layer 2 needs to say about a client who holds no amex, as facts at an as-of date. No estimated parameter is in it
(shift, a, retention and uplift come from the L2 fit); the facts are the per-client part of the old build_points plus the offer exposure.
Rows: clients holding no amex at the as-of date (the Layer 2 population). Built from the clean source only, like all of Layer 2.
Exists from 2025-10-01: the spend window starts 2025-07-01 (first transaction) and needs 92 days to annualise."""
import pandas as pd
from src.l2 import offers, points

NAME = "l2_facts"
FROM = pd.Timestamp("2025-10-01")
WIN = "transactions of the 6-month window 2025-07-01 .. as-of date, debit cards, purchases capped at the category p99 known before the as-of date"


def _c(column, description, source, asof_rule, note=""):
    return dict(column=column, description=description, source=source, asof_rule=asof_rule, available_from="2025-10-01", note=note)


SNAP = "snapshot at the 2026-01-01 as-of date (decision C4)"
CATALOG = [
    _c("age", "age in years", "clients", "snapshot", SNAP), _c("city", "city group", "clients", "snapshot", SNAP),
    _c("income_monthly", "monthly income, GEL", "clients", "snapshot", SNAP), _c("risk_category", "bank risk category", "clients", "snapshot", SNAP),
    _c("risk3", "risk in three levels (very_low+low, medium, high+very_high)", "clients", "snapshot", SNAP),
    _c("tenure_months", "months as a client at the as-of date", "clients.tenure_months", "tenure at the as-of date (asof.tenure_at)", "+-1 month"),
    _c("premium", "1 if an active premium subscription at the as-of date", "products", "start < as-of and not closed on or before it", "client_tier is not used (decision C3)"),
    _c("lapsed_amex", "closed an amex before the as-of date", "products", "closure visible at the as-of date (asof.visible)", "flag only: whether to approach lapsed clients is not decided here"),
    _c("spend_window", "net purchase spend on debit cards over the window, GEL", "transactions", WIN, "0 when none"),
    _c("pts_window", "points the debit card(s) earned on that spend", "transactions + base_loyalty_points", WIN, "0 when none"),
    _c("first_purchase", "date of the first debit purchase in the window", "transactions", WIN, "empty when no purchase"),
    _c("has_spend", "1 if any debit purchase in the window", "transactions", WIN),
    _c("short_history", "1 if the client joined inside the window (tenure shorter than the window)", "clients", "tenure at the as-of date"),
    _c("exposure_days", "days used to annualise spend: tenure in days, between 30 and the window length", "clients", "tenure at the as-of date"),
    _c("annual_spend", "spend_window annualised over exposure_days", "derived", "from the two columns above"),
    _c("annual_spend_alt", "second annualisation for clients who joined inside the window: over the days since their first purchase (at least 60)", "derived", "from first_purchase", "equals annual_spend for everyone else"),
    _c("established", "1 if tenure is at least 12 months", "clients", "tenure at the as-of date", "the uplift and `a` were measured on established clients"),
    _c("rate_now", "points per GEL the client earns today (card used, tier at the as-of date)", "transactions + base_loyalty_points", WIN, "empty when no purchase"),
    _c("rate_gold", "points per GEL an amex_gold would pay this client's tier", "base_loyalty_points", "tier at the as-of date"),
    _c("rate_plat", "points per GEL an amex_platinum would pay this client's tier", "base_loyalty_points", "tier at the as-of date"),
    _c("spend_90d", "debit spend in the 90 days before the as-of date, GEL", "transactions", "date in [as-of - 90 d, as-of)"),
    _c("n_amex_offers_gold", "live amex-only offers at merchants the client used in the last 90 days (Gold eligible)", "loyalty_offers + transactions", "offer live at the as-of date; merchant used in the 90 days", "offers counted, never priced (reward units unknown)"),
    _c("offer_spend_share_gold", "share of the client's 90-day spend at those merchants (Gold)", "loyalty_offers + transactions", "as above", "empty when no spend"),
    _c("n_amex_offers_plat", "same for Platinum (Platinum-only offers included)", "loyalty_offers + transactions", "as above"),
    _c("offer_spend_share_plat", "share of 90-day spend at those merchants (Platinum)", "loyalty_offers + transactions", "as above", "empty when no spend"),
    _c("n_any_card_offers", "live offers that also work on a Visa at merchants the client used", "loyalty_offers + transactions", "as above"),
]


def available(t, ctx=None): return pd.Timestamp(t) >= FROM


def build_one(t, ctx=None) -> pd.DataFrame:
    """ctx is not used: Layer 2 reads the clean source through clean.load_* (the store, once etl.use_store_as_clean_source() ran)."""
    return points.build_facts(pd.Timestamp(t)).join(offers.exposure(pd.Timestamp(t))).reset_index()
