"""Split schemes, kept as data (nothing is hard-coded into the tables).

cv_group.csv   per client, fixed-seed grouped-CV group (all rows of a client share a group), stratified by outcome.
                 cv_group       = stratified on the Sep-Nov 2025 openers (the original development design; kept stable so results stay comparable).
                 cv_group_long  = stratified on openers over every labelled cutoff 2024-01 .. 2025-11 (for the long history).
time_roles_<scheme>.csv  the role of each cutoff in a named scheme. The schemes below are PROPOSALS, none is chosen; add another file for another idea.
                 2025-12-01 is 'test' in every scheme and load_master refuses it without allow_test=True."""
import numpy as np, pandas as pd
from .config import CC, CUTOFFS, DIRS, LABELLED, SEED, TEST_CUTOFF, ASOF


def _groups(client_ids, labels, spine, cutoffs, seed=SEED, k=5):
    """Openers (by card type) and non-openers are spread evenly over k groups."""
    pop = spine[spine.in_population & spine.cutoff_date.isin(cutoffs)][["client_id", "cutoff_date"]]
    d = labels.merge(pop, on=["client_id", "cutoff_date"])
    outcome = d[d.target.isin(CC)].drop_duplicates("client_id").set_index("client_id").target
    strata = pd.Series("none", index=pd.Index(client_ids, name="client_id")); strata.loc[outcome.index] = outcome
    rng = np.random.default_rng(seed); cv = pd.Series(0, index=strata.index)
    for _, ids in strata.groupby(strata):
        ids = rng.permutation(ids.index.values); cv.loc[ids] = np.arange(len(ids)) % k
    return cv


def build_cv_groups(clients, labels, spine):
    legacy = _groups(clients.client_id, labels, spine, [pd.Timestamp(c) for c in ("2025-09-01", "2025-10-01", "2025-11-01")])
    long_ = _groups(clients.client_id, labels, spine, LABELLED)
    return pd.DataFrame({"client_id": legacy.index, "cv_group": legacy.values, "cv_group_long": long_.reindex(legacy.index).values})


def _roles(spec):
    r = pd.DataFrame({"cutoff_date": CUTOFFS}); r["role"] = "unused"
    for role, (lo, hi) in spec.items(): r.loc[(r.cutoff_date >= lo) & (r.cutoff_date <= hi), "role"] = role
    r.loc[r.cutoff_date == TEST_CUTOFF, "role"] = "test"; r.loc[r.cutoff_date == ASOF, "role"] = "scoring"
    return r


SCHEMES = {
    "A_sep_nov_dev": {"development": ("2025-09-01", "2025-11-01")},                                    # the original design (3 pooled months)
    "B_time_blocks": {"explore": ("2024-01-01", "2025-06-01"), "validate": ("2025-07-01", "2025-11-01")},   # long history, product-only features
    "C_txn_period": {"explore": ("2025-09-01", "2025-10-01"), "validate": ("2025-11-01", "2025-11-01")},    # months with spending features; the original time check
    "D_joiner": {"explore": ("2025-07-01", "2025-09-01"), "validate": ("2025-10-01", "2025-11-01")},        # recent joiners: the first-product age is only reliable from mid-2025
}


def build_splits(clients, labels, spine):
    DIRS["splits"].mkdir(parents=True, exist_ok=True)
    cv = build_cv_groups(clients, labels, spine); cv.to_csv(DIRS["splits"] / "cv_group.csv", index=False)
    for name, spec in SCHEMES.items():
        _roles({role: (pd.Timestamp(a), pd.Timestamp(b)) for role, (a, b) in spec.items()}).to_csv(DIRS["splits"] / f"time_roles_{name}.csv", index=False)
    return {"cv_group": len(cv), "schemes": list(SCHEMES)}
