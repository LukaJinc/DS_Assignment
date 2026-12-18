"""Frames read from the store. Features and labels are separate tables; they meet here, and only here.

labelled_frame()  explore + validate rows (candidates, rule features, outcome y). Never the test month.
test_frame()      the test month. The ONLY function that reads `labels_test`; it is called by one entrypoint (experiments/test_december.py) and a check enforces that.
scoring_input()   candidates of one as-of date with the rule features and the layer 2 facts: the input of the registered models. No outcome.
Rows are in (as_of_date, client_id) order, the order the research tables had: the seeded tie-break jitter is positional, so the order is part of the result."""
import numpy as np, pandas as pd
from src.l1.config import CC, CUTOFFS, TEST_CUTOFF, ASOF
from . import frozen, store
from .config import ROLES, BLOCKS

RULE_COLS = ["tenure_at_cutoff", "open_any_365d", "loan_age_days_oldest", "income_monthly", "premium_at_cutoff", "risk_category"]
ID = ["client_id", "as_of_date"]


def role_dates(role: str) -> list[pd.Timestamp]:
    lo, hi = ROLES[role]; return [t for t in CUTOFFS if lo <= t <= hi]


def _num(df: pd.DataFrame) -> pd.DataFrame:
    """Integer columns become float: a model signature must not break on a missing value (an integer column cannot hold one)."""
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]) and c != "client_id": df[c] = df[c].astype("float64")
    return df


def candidates(as_of) -> pd.Index:
    s = store.read("spine", as_of); return pd.Index(np.sort(s[s.in_population].client_id.to_numpy()), name="client_id")


def rule_features(as_of, cols=RULE_COLS) -> pd.DataFrame:
    """Candidates (client order) x the columns the five rules and the risk cut read, as of one date."""
    out = pd.DataFrame(index=candidates(as_of)); need = list(cols)
    for b in BLOCKS:
        d = store.read(f"features/{b}", as_of).set_index("client_id"); keep = [c for c in need if c in d.columns and c not in out.columns]
        out = out.join(d[keep])
    assert set(need) <= set(out.columns), set(need) - set(out.columns)
    return out[need]


def _labelled(table: str, dates) -> pd.DataFrame:
    parts = []
    for t in dates:
        f = rule_features(t).reset_index(); f["as_of_date"] = store.iso(t)
        lab = store.read(table, t, columns=["client_id", "target"]); f = f.merge(lab, on="client_id", how="left", validate="1:1")
        f["y"] = f.target.isin(CC).astype(int); parts.append(f)
    return pd.concat(parts, ignore_index=True)


def labelled_frame(roles=("explore", "validate")) -> pd.DataFrame:
    """Candidates of the explore / validate months with the outcome (opens an amex in the next calendar month). Column `role` marks the part."""
    if set(roles) - set(ROLES): raise PermissionError(f"labelled_frame serves {sorted(ROLES)} only (got {sorted(set(roles) - set(ROLES))}): the test month has its own entrypoint")
    d = pd.concat([_labelled("labels", role_dates(r)).assign(role=r) for r in roles], ignore_index=True)
    return d


def test_frame() -> pd.DataFrame:
    """THE ONLY READER OF labels_test. Candidates of 2025-12-01 with the outcome."""
    return _labelled("labels_test", [TEST_CUTOFF]).assign(role="test")


def scoring_input(as_of=ASOF) -> pd.DataFrame:
    """Candidates x (rule features + layer 2 facts): the input of the registered models, one row per candidate, client order, no outcome."""
    f = rule_features(as_of); l2 = store.read("features/l2_facts", as_of).set_index("client_id").drop(columns=["as_of_date"])
    l2 = l2.drop(columns=[c for c in l2.columns if c in f.columns])               # income_monthly and risk_category are the same snapshot in both blocks
    x = f.join(l2, how="left").reset_index(); x.insert(1, "as_of_date", store.iso(as_of))
    return _num(x)
