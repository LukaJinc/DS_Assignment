"""Layer 2 as two steps, so the estimates can be versioned apart from the clients they are applied to.

fit()    everything ESTIMATED from the data: the two points parameters (shift, a), the retention curves by premium x risk, the uplift of spend.
apply()  per-client facts (points.build_facts + offers.exposure, i.e. the feature-store block `l2_facts`) + the fitted estimates -> the L2 client table.

The arithmetic is the one that used to sit in build_all.main(); build_all now calls these two functions and writes the same files."""
import numpy as np, pandas as pd
from src.l1.config import ASOF
from . import points, retention, uplift
from .config import V_GRID

OFFER_COLS = ["spend_90d", "n_amex_offers_gold", "offer_spend_share_gold", "n_amex_offers_plat", "offer_spend_share_plat", "n_any_card_offers"]


def fit(asof=ASOF) -> dict:
    """Estimates. The tables that build_all also writes for the notebook (cards, bins) are returned too."""
    prm = points.estimate_parameters(asof)
    a = retention.cards(asof)
    cells = pd.concat([retention.cell_table(a, "pooled_2023_2025"), retention.cell_table(a[a.start >= pd.Timestamp("2025-01-01")], "cohort_2025")], ignore_index=True)
    O, C, _ = uplift.build(asof); est = uplift.estimate(O, C)
    return dict(params=prm, cards=a, cells=cells, O=O, C=C, uplift=est)


def apply(facts: pd.DataFrame, fitted: dict, F: dict | None = None) -> pd.DataFrame:
    """facts: one row per client (index or column client_id) with the l2_facts columns. Returns the client table of Layer 2."""
    if "client_id" in facts.columns: facts = facts.set_index("client_id")
    prm, cells, est = fitted["params"], fitted["cells"], fitted["uplift"].set_index("metric"); u = est.loc["uplift_ratio"]
    t = points.apply_parameters(facts.drop(columns=[c for c in OFFER_COLS if c in facts.columns]), prm, F=F)
    for base, tag in (("cohort_2025", "2025"), ("pooled_2023_2025", "pooled")):
        c = cells[cells.base == base][["premium_open", "risk3", "surv_365d", "months_alive_in_12m"]]
        c = c.rename(columns={"premium_open": "premium", "surv_365d": f"surv_365d_{tag}", "months_alive_in_12m": f"months_open_12m_{tag}"})
        t = t.reset_index().merge(c, on=["premium", "risk3"], how="left").set_index("client_id")
    # expected extra spend in the first 12 months if the card is opened: annual spend * (uplift - 1) * share of the year the card is open.
    # Only for established clients (tenure >= 12 months): the uplift was measured on them, newer clients have no before-period to compare with.
    est_ok = t.established & t.has_spend
    for tag, r in (("", u.value), ("_low", u.ci_low), ("_high", u.ci_high)):
        t[f"exp_extra_spend_12m_2025{tag}"] = np.where(est_ok, t.annual_spend * (r - 1) * t.months_open_12m_2025 / 12, np.nan)
    t["exp_extra_spend_12m_pooled"] = np.where(est_ok, t.annual_spend * (u.value - 1) * t.months_open_12m_pooled / 12, np.nan)
    t["default_card"] = "amex_gold"                                            # policy default: nothing in the data picks Platinum (card_choice)
    t["platinum_points_case"] = t[f"case_plat_over_gold_v{V_GRID[0]:g}"]       # Platinum's extra points pay its extra fee: all / some / none readings, at the low value per point
    return t.join(facts[[c for c in OFFER_COLS if c in facts.columns]].drop(columns="spend_90d", errors="ignore"))
