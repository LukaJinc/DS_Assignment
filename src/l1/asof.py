"""As-of treatments: cleaning rules whose result depends on the cutoff date t.

They cannot be saved in a clean file (a file has no cutoff), because a rule that looks at "the past" must not see the future.
Each function reads only rows that were known at the start of day t. Moved unchanged from population.py (visible, tenure_at) and
features/behaviour.py (the outlier cap); documented in EDA/L1_Data_Cleaning.ipynb (decisions P5, C1, T8).
"""
import numpy as np, pandas as pd
from .config import ASOF

CAP_QUANTILE = 0.99                                   # decision T8: cap each purchase at the 99th percentile of its merchant category


def visible(prod: pd.DataFrame, t) -> pd.DataFrame:
    """Products as known at the start of day t: started before t; a closure on or after t is not yet known (decision P5).
    The recorded `status` is never read: it describes 2026-01-01, not t."""
    P = prod[prod.start < t].copy(); P.loc[P.end >= t, "end"] = pd.NaT
    return P


def tenure_at(clients: pd.DataFrame, t) -> pd.Series:
    """tenure_months was measured at the as-of date (+-1 month): rebuild it at t (decision C1). A value <= 0 means not yet a client."""
    return clients.set_index("client_id").tenure_months - (ASOF - pd.Timestamp(t)).days / 30.4375


def category_caps(txn: pd.DataFrame, t, q: float = CAP_QUANTILE) -> pd.Series:
    """Cap per merchant category: the q-quantile of positive amounts dated before t (decision T8). Recomputed per cutoff, so a purchase
    never helps set the cap that is applied to a purchase before it."""
    X = txn[txn.date < t]
    return X[X.amount > 0].groupby("merchant_category").amount.quantile(q)


def cap_amounts(txn: pd.DataFrame, caps: pd.Series) -> pd.Series:
    """Amounts limited to their category cap. Raw `amount` is never changed in the clean files; the cap is applied here, when a feature asks for it."""
    return np.minimum(txn.amount, txn.merchant_category.map(caps))
