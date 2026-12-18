"""In-month event table for new joiners (documented in EDA/L1_New_Joiners.ipynb section 2).

What it is for: the monthly batch only sees clients who are candidates on the 1st. Here we ask what a call a few days after a client's first
product would look like. One row per client and trigger lag k in {0, 7, 14, 30}: d is the date of the client's first non-amex product
(from d = 2025-07-01 on, the months where the first-product age is reliable), the trigger is the end of day d+k, so the as-of time is
t0 = start of day d+k+1 and every feature is built from products visible at t0 (asof.visible, tenure_at). A row exists only if the client is a
candidate at t0 in the L1 sense: no amex held, none ever closed (this also covers an amex as first product), and a client at t0 (the
non-amex product before t0 proves it). Clients who already hold an amex at t0 are not rows; joiner_bundle_counts.csv counts them per month
of d and k, so reach can be reported.

Label: the client opens an amex in [t0, t0 + 30 days) (target none / amex_gold / amex_platinum, days_to_open from t0). A row is labelled only
when t0 + 30 days <= 2025-12-01, so no label window enters the test month; later rows keep their features, label_complete is False and
target, days_to_open, y* are empty. Triggers after 2025-12-01 are not built at all: their candidate status would depend on December.
Role by trigger date: explore 2025-07-01..2025-09-30, validate 2025-10-01..2025-10-31, otherwise unused.
One client appears at several k (overlapping rows by design); cv_group_long keeps all of a client's rows in one fold.

Rebuild: .venv/bin/python -m src.l1.inmonth"""
import numpy as np, pandas as pd
from .config import ASOF, CC, DATA, DEBIT, OUT, RISK, TYPE
from . import clean
from .asof import tenure_at, visible

DIR = OUT / "inmonth"
KS = (0, 7, 14, 30)
FIRST_D = pd.Timestamp("2025-07-01")             # first first-product date used (the first-product age is reliable from about mid-2025)
LAST_T0 = pd.Timestamp("2025-12-01")             # no trigger on or after the test month; also the label limit
WINDOW = 30                                      # label window in days after t0
ROLES = {"explore": ("2025-07-01", "2025-09-30"), "validate": ("2025-10-01", "2025-10-31")}
TYPES = ["savings", "loan", "visa", "premium"]
OPEN_W, CLOSE_W, FOK_W = (30, 60, 90, 180), (90, 180), (30, 90)     # same windows as features/product_events.py


def _role(t0: pd.Series) -> pd.Series:
    r = pd.Series("unused", index=t0.index)
    for role, (a, b) in ROLES.items(): r[(t0 >= a) & (t0 <= b)] = role
    return r


def _visible_long(prod, E):
    """Products visible at each client's own t0 (asof.visible once per distinct t0), long frame with a t0 column."""
    parts = []
    for t0, g in E.groupby("t0"):
        V = visible(prod[prod.client_id.isin(g.client_id)], t0); V["t0"] = t0; parts.append(V)
    return pd.concat(parts, ignore_index=True)


def _count(X, ids, by=None):
    """Rows per client (and per type if `by`), zero filled."""
    if by is None: return X.groupby("client_id").size().reindex(ids, fill_value=0)
    return pd.crosstab(X.client_id, X[by]).reindex(index=ids, columns=TYPES, fill_value=0)


def _features(L, C, clients):
    """Profile, holdings, product_events and joiner_events columns for candidates C (one row per client; d = first_product_date, t0)."""
    ids = pd.Index(C.client_id, name="client_id"); cl = clients.set_index("client_id").loc[ids]
    t0 = C.set_index("client_id").t0; d = C.set_index("client_id").first_product_date
    f = pd.DataFrame(index=ids)
    # profile
    f["age"] = cl.age; f["income_monthly"] = cl.income_monthly; f["log_income"] = np.log(cl.income_monthly); f["risk_code"] = cl.risk_category.map(RISK)
    f["risk_category"] = cl.risk_category; f["city"] = cl.city
    f["tenure_at_cutoff"] = pd.concat([tenure_at(clients, t).reindex(g.client_id) for t, g in C.groupby("t0")]).reindex(ids).round(1)
    L = L[L.client_id.isin(ids)].copy(); L["t0"] = L.client_id.map(t0); L["type"] = L.product_name.map(TYPE)
    held = L[L.end.isna()]; NA = L[~L.is_amex]
    f["premium_at_cutoff"] = ids.isin(held[held.product_name == "premium_subscription"].client_id).astype(int)
    # holdings
    v = held[held.product_name.isin(DEBIT)].assign(r=lambda x: x.product_name.eq("visa_gold")).sort_values("r", ascending=False).drop_duplicates("client_id")
    f["active_debit_card"] = v.set_index("client_id").product_name.reindex(ids).fillna("none")
    f["n_active_loans"] = _count(held[held.product_name == "personal_loan"], ids); f["n_active_savings"] = _count(held[held.product_name == "savings_account"], ids)
    loans = L[(L.product_name == "personal_loan") & L.end.notna()]
    f["loan_closed_last_90d"] = ids.isin(loans[loans.end >= loans.t0 - pd.Timedelta(days=90)].client_id).astype(int)
    # product_events (non-amex products only, as in features/product_events.py)
    f["days_since_first_nonamex_product"] = (t0 - d).dt.days
    join = ASOF - pd.to_timedelta(cl.tenure_months * 30.4375, unit="D")
    f["first_product_consistent"] = ((d - join).abs().dt.days <= 60).astype(int)
    f["n_nonamex_ever"] = _count(NA, ids); f["n_types_ever"] = NA.groupby("client_id").type.nunique().reindex(ids, fill_value=0)
    f["days_since_last_product_opened"] = (t0 - L.groupby("client_id").start.max().reindex(ids)).dt.days
    for w in OPEN_W:
        c = _count(NA[NA.start >= NA.t0 - pd.Timedelta(days=w)], ids, "type")
        for ty in TYPES: f[f"open_{ty}_{w}d"] = c[ty]
        f[f"open_any_{w}d"] = c.sum(axis=1)
    C_ = NA[NA.end.notna()]
    for w in CLOSE_W:
        c = _count(C_[C_.end >= C_.t0 - pd.Timedelta(days=w)], ids, "type")
        for ty in TYPES: f[f"close_{ty}_{w}d"] = c[ty]
    for w in (30, 90, 180): f[f"close_any_{w}d"] = _count(C_[C_.end >= C_.t0 - pd.Timedelta(days=w)], ids)
    for w in FOK_W: f[f"open_first_of_kind_{w}d"] = _count(NA[(NA.start >= NA.t0 - pd.Timedelta(days=w)) & NA.first_of_kind], ids)
    # joiner_events (f = first non-amex start, F = rows starting on f)
    NA = NA.assign(d=NA.client_id.map(d)); F = NA[NA.start == NA.d]
    f["first_product_gap_days"] = (d - join).dt.days
    ty = F.groupby("client_id").type.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "multi"); f["first_product_type"] = ty.reindex(ids).fillna("none")
    f["n_products_first_day"] = _count(F, ids)
    w7 = NA[NA.start <= NA.d + pd.Timedelta(days=7)]; f["n_products_first_7d"] = _count(w7, ids)
    f["visa_first_7d"] = ids.isin(w7[w7.type == "visa"].client_id).astype(int)
    nxt = NA[NA.start > NA.d].groupby("client_id").start.min(); f["days_first_to_second_product"] = (nxt - d).dt.days.reindex(ids)
    for col, name in (("n_savings_ever", "savings"), ("n_loans_ever", "loan"), ("n_visa_ever", "visa"), ("n_premium_ever", "premium")): f[col] = _count(NA[NA.type == name], ids)
    return f.reset_index()


def build():
    """Returns (events, bundle_counts)."""
    prod = clean.load_products(); clients = clean.load_clients(); cv = pd.read_csv(OUT / "splits" / "cv_group.csv")
    na = prod[~prod.is_amex]; d = na.groupby("client_id").start.min().rename("first_product_date"); d = d[d >= FIRST_D].reset_index()
    amex = prod[prod.is_amex]; rows, bundle = [], []
    for k in KS:
        E = d.copy(); E["k"] = k; E["t0"] = E.first_product_date + pd.Timedelta(days=k + 1); E = E[E.t0 <= LAST_T0].reset_index(drop=True)
        L = _visible_long(prod, E); a = L[L.is_amex]
        held = set(a[a.end.isna()].client_id); lapsed = set(a.client_id) - held
        first_a = a.groupby("client_id").start.min(); E["amex_status"] = np.select([E.client_id.isin(held), E.client_id.isin(lapsed)], ["held", "lapsed"], "none")
        E["amex_before_d"] = E.client_id.map(first_a) < E.first_product_date
        E["month_d"] = E.first_product_date.dt.to_period("M").astype(str)
        g = E.groupby("month_d"); bundle.append(pd.DataFrame({
            "k": k, "n_first_product_clients": g.size(), "n_hold_amex_at_t0": g.apply(lambda x: (x.amex_status == "held").sum()),
            "n_hold_amex_started_d_to_t0": g.apply(lambda x: ((x.amex_status == "held") & ~x.amex_before_d).sum()),
            "n_hold_amex_before_d": g.apply(lambda x: ((x.amex_status == "held") & x.amex_before_d).sum()),
            "n_closed_amex_at_t0": g.apply(lambda x: (x.amex_status == "lapsed").sum()), "n_rows": g.apply(lambda x: (x.amex_status == "none").sum())}).reset_index())
        C = E[E.amex_status == "none"][["client_id", "first_product_date", "t0"]].reset_index(drop=True)
        X = C.merge(_features(L, C, clients), on="client_id"); X.insert(2, "k", k)
        # label: amex starting in [t0, t0 + 30d), only where the whole window lies before the test month
        o = amex.merge(C[["client_id", "t0"]], on="client_id"); o = o[(o.start >= o.t0) & (o.start < o.t0 + pd.Timedelta(days=WINDOW))].sort_values("start").drop_duplicates("client_id").set_index("client_id")
        X["label_complete"] = X.t0 + pd.Timedelta(days=WINDOW) <= LAST_T0
        X["target"] = np.where(X.label_complete, X.client_id.map(o.product_name).fillna("none"), None)
        X["days_to_open"] = np.where(X.label_complete, X.client_id.map((o.start - o.t0).dt.days), np.nan)
        rows.append(X)
    X = pd.concat(rows, ignore_index=True).rename(columns={"t0": "trigger_date"})
    X["role"] = _role(X.trigger_date)
    for c, v in (("y", X.target.isin(CC)), ("y_gold", X.target == "amex_gold"), ("y_platinum", X.target == "amex_platinum")): X[c] = v.astype("Int64").where(X.label_complete)
    X = X.merge(cv, on="client_id", how="left")
    head = ["client_id", "first_product_date", "k", "trigger_date", "role", "label_complete", "target", "days_to_open", "y", "y_gold", "y_platinum", "cv_group", "cv_group_long"]
    return X[head + [c for c in X.columns if c not in head]].sort_values(["k", "trigger_date", "client_id"]).reset_index(drop=True), pd.concat(bundle, ignore_index=True)


def save(events, bundle):
    DIR.mkdir(parents=True, exist_ok=True)
    events.to_csv(DIR / "joiner_events.csv", index=False); bundle.to_csv(DIR / "joiner_bundle_counts.csv", index=False)
    return {"joiner_events": len(events), "joiner_bundle_counts": len(bundle)}


def independent_check(k: int = 7):
    """Recompute the event rows and labels for one k from the raw files (no src.l1.clean) and compare with the saved table.
    Returns (n_bad, detail). Compared: the set of (client, first product date, trigger date), label_complete, target and days_to_open,
    and a few features (tenure, premium, debit card, active loans / savings, products ever, products on the first day)."""
    saved = pd.read_csv(DIR / "joiner_events.csv", parse_dates=["first_product_date", "trigger_date"]); saved = saved[saved.k == k].set_index("client_id")
    p = pd.read_csv(DATA / "products_hist.csv"); p["start"] = pd.to_datetime(p.start_date, format="%m/%d/%Y"); p["end"] = pd.to_datetime(p.end_date, format="%m/%d/%Y")
    p = p[~(p.end < p.start)].drop_duplicates(["client_id", "product_name", "start", "end"])
    c = pd.read_csv(DATA / "clients.csv").set_index("client_id"); amex = p.product_name.isin(["amex_gold", "amex_platinum"])
    d = p[~amex].groupby("client_id").start.min(); d = d[d >= FIRST_D]; t0 = d + pd.Timedelta(days=k + 1); t0 = t0[t0 <= LAST_T0]
    P = p[p.client_id.isin(t0.index)].assign(t0=lambda x: x.client_id.map(t0)); P = P[P.start < P.t0]; P["act"] = ~(P.end < P.t0)       # active at t0: end empty or end >= t0
    A = P[P.product_name.isin(["amex_gold", "amex_platinum"])]; ok = t0.index.difference(A.client_id.unique())                       # any amex row before t0 -> not a candidate
    n = P[P.client_id.isin(ok)]; bad, detail = 0, []
    def cmp(name, a, b):
        nonlocal bad
        a, b = pd.Series(a), pd.Series(b); a, b = a.reindex(b.index.union(a.index)), b.reindex(b.index.union(a.index))
        m = ~((a == b) | (a.isna() & b.isna())); bad += int(m.sum()); detail.append(f"{name}: {int(m.sum())} differences of {len(a)}")
    cmp("row set", pd.Series(1, index=ok), pd.Series(1, index=saved.index))
    sd = saved.index.intersection(ok)
    cmp("trigger_date", t0.reindex(sd), saved.trigger_date.reindex(sd))
    full = p[p.product_name.isin(["amex_gold", "amex_platinum"]) & p.client_id.isin(ok)].assign(t0=lambda x: x.client_id.map(t0))
    full = full[(full.start >= full.t0) & (full.start < full.t0 + pd.Timedelta(days=WINDOW))].sort_values("start").drop_duplicates("client_id").set_index("client_id")
    complete = (t0.reindex(sd) + pd.Timedelta(days=WINDOW)) <= LAST_T0
    cmp("label_complete", complete, saved.label_complete.reindex(sd))
    lab = complete[complete].index
    cmp("target", full.product_name.reindex(lab).fillna("none"), saved.target.reindex(lab))
    cmp("days_to_open", (full.start - full.t0).dt.days.reindex(lab), saved.days_to_open.reindex(lab))
    cmp("target empty after window", pd.Series(True, index=complete[~complete].index), saved.target.isna().reindex(complete[~complete].index))
    tt = t0.reindex(sd); cmp("tenure_at_cutoff", (c.tenure_months.reindex(sd) - (ASOF - tt).dt.days / 30.4375).round(1), saved.tenure_at_cutoff.reindex(sd))
    h = n[n.act]
    cmp("premium_at_cutoff", pd.Series(sd.isin(h[h.product_name == "premium_subscription"].client_id).astype(int), index=sd), saved.premium_at_cutoff.reindex(sd))
    cmp("n_active_loans", h[h.product_name == "personal_loan"].groupby("client_id").size().reindex(sd, fill_value=0), saved.n_active_loans.reindex(sd))
    cmp("n_active_savings", h[h.product_name == "savings_account"].groupby("client_id").size().reindex(sd, fill_value=0), saved.n_active_savings.reindex(sd))
    dc = np.where(sd.isin(h[h.product_name == "visa_gold"].client_id), "visa_gold", np.where(sd.isin(h[h.product_name == "visa_classic"].client_id), "visa_classic", "none"))
    cmp("active_debit_card", pd.Series(dc, index=sd), saved.active_debit_card.reindex(sd))
    cmp("n_nonamex_ever", n.groupby("client_id").size().reindex(sd, fill_value=0), saved.n_nonamex_ever.reindex(sd))
    cmp("n_products_first_day", n[n.start == n.client_id.map(d)].groupby("client_id").size().reindex(sd, fill_value=0), saved.n_products_first_day.reindex(sd))
    return bad, "; ".join(detail)


if __name__ == "__main__":
    ev, bc = build(); print(save(ev, bc)); print("independent check (k=7):", independent_check(7))
