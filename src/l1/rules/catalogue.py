"""L1 output: the segment catalogue, the client overlap matrix and the independence check (documented in EDA/L1_Catalogue.ipynb).

    .venv/bin/python -m src.l1.rules.catalogue

L1 stops at evidence. It makes no call decision: no list, no assignment of a client to one segment, no priority, no volume.
Two kinds of rule, kept apart on every slide:
  ranking  all candidates ordered by one feature (direction = the only thing learned, on the explore fold). Lift in the top 5, 10 and 20% of each
           monthly cutoff. Ties at the cut are broken at random with one fixed seed shared by all rules (equal in expectation to splitting the tie in
           proportion, and it makes every top-k set a crisp set that can be overlapped). Missing values rank last in both directions.
  group    a yes/no fact about the client. Lift of the group at its own size; no top-k.
A segment is a group, or the top k% of a ranking. It enters the catalogue when its validate lift has a lower 95% bound above 1 (client bootstrap,
500 draws, seed 42), its explore lift is above 1, and it has at least 100 validate rows and 10 validate positives.
Independence (per frame and per k): segments are examined from the strongest validate lift down. A is DEPENDENT on a stronger kept segment B when more
than half of A lies inside B and A adds nothing in either part of the frame, each compared with the other rows of the same part (not-A rows):
  outside B  A's clients keep less than half of A's excess lift (lift minus 1) with a lower 95% bound of 1 or less, or fewer than 50 rows of A lie outside B;
  inside B   A's clients do no better than the rest of B (lower 95% bound of the rate ratio is 1 or less).
Comparing inside the parts means a large B cannot absorb A by chance, and a sharper subset of B (inside B it beats the rest of B) stays in the catalogue.
Dependent segments leave the catalogue and get one appendix row naming B. Groups are judged once (in the k = 10 pass); rankings are judged in each pass
against the kept groups and the kept rankings of that pass.
Nothing here opens the test month: frames come from data.py."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from . import base, data, evaluate as ev

# The two frames the catalogue is built on: the fold scheme and the feature blocks each frame carries.
# B = long history (Jan 2024 - Nov 2025), C = months that have spending features (Sep - Nov 2025).
CFG = {
    "B": dict(scheme="B_time_blocks", blocks=["profile", "holdings", "holdings_ext", "product_events", "lifecycle", "joiner_events"]),
    "C": dict(scheme="C_txn_period", blocks=["profile", "holdings", "holdings_ext", "product_events", "lifecycle", "joiner_events", "behaviour_60d", "behaviour_ext", "spend_patterns"]),
}

OUTD = base.OUT / "catalogue"
REPORTS = Path(__file__).resolve().parents[3] / "reports" / "l1_rules"
KS = (5, 10, 20)
B_DRAWS, SEED = 500, 42
LAZY_PAIRS = False        # True: pair intervals only for pairs sharing more than SHARE_IN of A's rows (the only ones that can be dependent); used by the drift refresh
MIN_ROWS, MIN_POS, SHARE_IN, MIN_WITHOUT = 100, 10, 0.50, 50
NOTEBOOK = "11_catalogue"

# ---------------------------------------------------------------------------------------------------------------------------------------
# the rule table: one row per idea, never one row per threshold variant. ranking: (group, id, label, column, source family)
# ---------------------------------------------------------------------------------------------------------------------------------------
R = lambda g, i, label, col, fam, frame="B": dict(group=g, rule_id=i, label=label, kind="ranking", column=col, source_family=fam, frame=frame)
G = lambda g, i, label, fact, fam, frame="B": dict(group=g, rule_id=i, label=label, kind="group", column=fact[0], fn=fact[1], source_family=fam, frame=frame)
isn = lambda col, v=1: (col, lambda d: (d[col] == v).to_numpy())
ge = lambda col, v: (col, lambda d: (d[col] >= v).to_numpy())
NEW, LIFE, HOLD, LOAN, PROF, SPEND = "Newness", "Lifecycle", "Holdings", "Loans and closures", "Profile", "Spending"
RULES = [
    R(NEW, "N1", "Months as a client", "tenure_at_cutoff", "J01_tenure"),
    R(NEW, "N2", "Days since the first product", "days_since_first_nonamex_product", "J02_first_product_age"),
    R(NEW, "N3", "Products opened in the first week", "n_products_first_7d", "J09_bundle"),
    R(NEW, "N4", "Days from the first to the second product", "days_first_to_second_product", "J12_pace"),
    G(NEW, "N5", "Started using the bank's products recently", ("seg_recent_joiner_90d", lambda d: d["seg_recent_joiner_90d"].to_numpy(bool)), "J02_first_product_age"),
    G(NEW, "N6", "First product is close to the join date", isn("first_product_consistent"), "J03_consistency"),
    R(LIFE, "L1", "Days since the last product was opened", "days_since_last_product_opened", "L02_recency"),
    R(LIFE, "L2", "Products opened in the last 90 days", "open_any_90d", "L04_momentum"),
    R(LIFE, "L3", "Products opened in the last year", "open_any_365d", "L04_momentum"),
    R(LIFE, "L4", "Speed-up: last 90 days minus the 90 before", "momentum_90", "L05_acceleration"),
    R(LIFE, "L5", "Kinds of product opened in the last 90 days", "n_types_open_90d", "L06_breadth"),
    R(LIFE, "L6", "Days between the last two product openings", "gap_last_two_days", "L09_pace"),
    R(LIFE, "L7", "Days since the last savings account was opened", "days_since_last_savings", "L02_recency"),
    R(LIFE, "L8", "Days since the last loan was opened", "days_since_last_loan", "L02_recency"),
    R(LIFE, "L9", "Number of distinct opening days", "n_day_events_ever", "L06_breadth"),
    G(LIFE, "L10", "Savings account came before the first loan", isn("seq_savings_then_loan"), "L07_order"),
    G(LIFE, "L11", "Loan came before the first savings account", isn("seq_loan_then_savings"), "L07_order"),
    G(LIFE, "L12", "Visa card was the first product", isn("seq_visa_first"), "L07_order"),
    G(LIFE, "L13", "Latest product opened is premium", isn("seq_premium_last"), "L07_order"),
    R(HOLD, "H1", "Number of active products", "n_active_products", "H03_n_products"),
    R(HOLD, "H2", "Number of product kinds held", "n_types_active", "H05_n_types"),
    R(HOLD, "H3", "Account-months of savings", "savings_account_months", "H07_savings_depth"),
    R(HOLD, "H4", "Months with the premium subscription", "premium_months", "H06_premium_depth"),
    R(HOLD, "H5", "Number of active loans", "n_active_loans", "H08_loan_phase"),
    R(HOLD, "H6", "Number of active savings accounts", "n_active_savings", "H07_savings_depth"),
    G(HOLD, "H7", "Holds a savings account", isn("has_savings"), "H01_savings"),
    G(HOLD, "H8", "Holds a personal loan", isn("has_active_loan"), "H02_loan"),
    G(HOLD, "H9", "Holds only a debit card", isn("debit_only"), "H04_not_debit_only"),
    G(HOLD, "H10", "Holds no savings account, loan or Visa card", isn("no_active_products"), "H04_not_debit_only"),
    R(LOAN, "C1", "Loans that have ended", "n_loans_ended_ever", "H09_repayment"),
    R(LOAN, "C2", "Days since the oldest active loan opened", "loan_age_days_oldest", "CF4_loan_age"),
    R(LOAN, "C3", "Days since the newest active loan opened", "loan_age_days_newest", "CF4_loan_age"),
    R(LOAN, "C4", "Loans closed in the last 180 days", "close_loan_180d", "CF1_loan_closed"),
    R(LOAN, "C5", "Savings accounts closed in the last 180 days", "close_savings_180d", "SC_savings_closure"),
    G(LOAN, "C6", "Completed a loan in the last 90 days", isn("loan_closed_last_90d"), "CF1_loan_closed"),
    G(LOAN, "C7", "Closed a savings account in the last 90 days", ge("close_savings_90d", 1), "SC_savings_closure"),
    G(LOAN, "C8", "Premium subscription has lapsed", isn("premium_lapsed"), "H11_premium_lapsed"),
    R(PROF, "P1", "Monthly income", "income_monthly", "J05_income"),
    R(PROF, "P2", "Risk category (lowest risk first)", "risk_code", "J06_risk"),
    R(PROF, "P3", "Age", "age", "band:age"),
    G(PROF, "P4", "Holds the premium subscription", isn("premium_at_cutoff"), "J04_tier"),
    G(PROF, "P5", "Lives in Tbilisi", ("city", lambda d: (d.city == "Tbilisi").to_numpy()), "band:city"),
    G(PROF, "P6", "High or very high risk category", ge("risk_code", 3), "J06_risk"),
    R(SPEND, "S1", "Capped spend in the last 60 days", "spend_capped", "S02_spend_level", "C"),
    R(SPEND, "S2", "Spend relative to income", "spend_to_income", "S01_spend_to_income", "C"),
    R(SPEND, "S3", "Spend growth, last 30 days vs the 30 before", "spend_growth_30v30", "S03_growth", "C"),
    R(SPEND, "S4", "Largest single purchase", "max_ticket", "S06_max_ticket", "C"),
    R(SPEND, "S5", "Share of spend in the top 10% of purchases", "top_ticket_share", "S07_top_ticket_share", "C"),
    R(SPEND, "S6", "Share of purchases in travel, electronics, home", "big_ticket_share", "S05_big_ticket_share", "C"),
    R(SPEND, "S7", "Share of spend on travel", "share_travel", "S08_share_travel", "C"),
    R(SPEND, "S8", "Share of spend on electronics and home", "share_bigdecor", "S09_share_bigdecor", "C"),
    R(SPEND, "S9", "Share of spend on lifestyle", "share_lifestyle", "S08_share_travel", "C"),
    R(SPEND, "S10", "Number of days with a purchase", "n_active_days", "S11_n_active_days", "C"),
    R(SPEND, "S11", "Number of different merchants", "n_merchants", "S10_n_categories", "C"),
    R(SPEND, "S12", "Days since the last purchase", "days_since_last_txn", "S12_recency", "C"),
    R(SPEND, "S13", "Share of spend on days 21 to 30 of the month", "month_end_share", "LS_month_end", "C"),
    G(SPEND, "S14", "Made no debit purchase in the 60 days", isn("has_history", 0), "S15_debit_only", "C"),
]
SPENDING_COLS = {"spend_capped", "spend_to_income", "spend_growth_30v30", "max_ticket", "top_ticket_share", "big_ticket_share", "share_travel", "share_bigdecor",
                 "share_lifestyle", "n_active_days", "n_merchants", "days_since_last_txn", "month_end_share", "has_history"}


# ---------------------------------------------------------------------------------------------------------------------------------------
# sets and statistics
# ---------------------------------------------------------------------------------------------------------------------------------------
def crisp_topk(score, cutoffs, k, jitter):
    """Top k% of every monthly cutoff as a 0/1 vector. NaN ranks last; ties are broken by the shared jitter (fixed seed)."""
    s = np.where(np.isnan(score), -np.inf, score); sel = np.zeros(len(s)); c = np.asarray(cutoffs)
    for t in pd.unique(c):
        idx = np.flatnonzero(c == t); n_top = int(round(len(idx) * k / 100)); o = idx[np.lexsort((jitter[idx], -s[idx]))]; sel[o[:n_top]] = 1
    return sel


class Boot:
    """Client bootstrap on a set of rows: the same draws for every statistic (paired)."""
    def __init__(self, client_id, y, B=B_DRAWS, seed=SEED):
        self.y = np.asarray(y, float); self.codes, uniq = pd.factorize(np.asarray(client_id)); self.C = len(uniq)
        self.counts = np.random.default_rng(seed).multinomial(self.C, np.full(self.C, 1 / self.C), size=B).astype(np.float32)
        self.cy, self.cn = self.counts @ self._bc(self.y), self.counts @ self._bc(np.ones(len(self.y)))

    def _bc(self, v): return np.bincount(self.codes, weights=v, minlength=self.C)

    def point(self, sel, ref=None):
        """The point lift of `lift` without the bootstrap (same formula)."""
        sel = np.asarray(sel, float); ref = np.ones(len(sel)) if ref is None else np.asarray(ref, float)
        n, pos = sel.sum(), (self.y * sel).sum(); base_rate = (self.y * ref).sum() / max(ref.sum(), 1)
        return (pos / n) / base_rate if n and base_rate else np.nan

    def lift(self, sel, ref=None):
        """Opening rate of the selection over the opening rate of the reference rows (default: all rows of the frame), point and 95% client-bootstrap interval."""
        sel = np.asarray(sel, float); ref = np.ones(len(sel)) if ref is None else np.asarray(ref, float)
        n, pos = sel.sum(), (self.y * sel).sum(); base_rate = (self.y * ref).sum() / max(ref.sum(), 1)
        point = (pos / n) / base_rate if n and base_rate else np.nan
        cs, cp = self.counts @ self._bc(sel), self.counts @ self._bc(self.y * sel); cr, cry = self.counts @ self._bc(ref), self.counts @ self._bc(self.y * ref)
        with np.errstate(divide="ignore", invalid="ignore"): d = (cp / cs) / (cry / cr)
        d = d[np.isfinite(d)]
        lo, hi = (np.percentile(d, 2.5), np.percentile(d, 97.5)) if len(d) > 20 else (np.nan, np.nan)
        return dict(n_selected=int(round(n)), positives=int(round(pos)), rate=pos / n if n else np.nan, base_rate=base_rate, lift=point, lift_low=lo, lift_high=hi)


def values(df, r):
    """Feature values of a ranking rule. Spending features are empty (rank last whichever way the order runs) for clients with no purchase in the window:
    their zeros would otherwise turn every spending ranking into a 'no purchase = new client' list."""
    x = df[r["column"]].astype(float)
    return x.where(df["has_history"] == 1).to_numpy() if r["group"] == SPEND else x.to_numpy()


def signed(df, r, direction): return direction * values(df, r)


def lift_at(y, score, cutoffs, k, jitter):
    sel = crisp_topk(score, cutoffs, k, jitter); n = sel.sum(); base_rate = y.mean()
    return ((y * sel).sum() / n) / base_rate if n and base_rate else np.nan


def fit_direction(df, r, jitter):
    """The only thing learned: ascending or descending, whichever gives the higher lift in the top 10% of the training rows."""
    y, c = df.y.to_numpy(float), df.cutoff_date.to_numpy(); x = values(df, r)
    up, dn = lift_at(y, x, c, 10, jitter), lift_at(y, -x, c, 10, jitter)
    return (1 if np.nan_to_num(up, nan=-1) >= np.nan_to_num(dn, nan=-1) else -1), up, dn


def run(frames=("B", "C"), B=B_DRAWS):
    OUTD.mkdir(parents=True, exist_ok=True)
    F = {}
    for w in frames:
        cfg = CFG[w]; ex, va = data.explore_frame(cfg["blocks"], cfg["scheme"]), data.validate_frame(cfg["blocks"], cfg["scheme"])
        pool = pd.concat([ex, va], ignore_index=True); is_val = np.r_[np.zeros(len(ex), bool), np.ones(len(va), bool)]
        jit = np.random.default_rng(SEED).random(len(pool))
        F[w] = dict(pool=pool, is_val=is_val, jit=jit, ex=pool[~is_val].reset_index(drop=True), va=pool[is_val].reset_index(drop=True))
        F[w]["boot_ex"] = Boot(F[w]["ex"].client_id, F[w]["ex"].y, B); F[w]["boot_va"] = Boot(F[w]["va"].client_id, F[w]["va"].y, B)
        F[w]["boot_pool"] = Boot(pool.client_id, pool.y, B)
    # --- directions: learned on the explore rows of the rule's home frame (spending rules: frame C; everything else: frame B) ---
    dirs = {}
    for r in RULES:
        if r["kind"] != "ranking": continue
        home = "C" if r["frame"] == "C" else "B"
        if home not in F: continue
        f = F[home]; jit = f["jit"][~f["is_val"]]; d, up, dn = fit_direction(f["ex"], r, jit); dirs[r["rule_id"]] = dict(direction=d, explore_lift10_up=up, explore_lift10_down=dn)
    # --- frozen audit file (directions are the only fitted numbers) ---
    rules_obj = [base.Rule(r["rule_id"], r["label"], [r["column"]], "all", "score" if r["kind"] == "ranking" else "select", lambda t: {}, lambda d, p: np.zeros(len(d)),
                           family=r["source_family"]) for r in RULES if r["rule_id"] in dirs or r["kind"] == "group"]
    sha = base.freeze(NOTEBOOK, "B_time_blocks + C_txn_period", sorted({b for w in frames for b in CFG[w]["blocks"]}), rules_obj,
                      {r.rule_id: dirs.get(r.rule_id, {}) for r in rules_obj}, n_examined=2 * len(dirs) + sum(r["kind"] == "group" for r in RULES),
                      note="L1 catalogue: ranking directions learned on explore only; groups are plain facts")
    # --- evaluate every rule in every frame it belongs to ---
    rows, sets = [], {}
    for w in frames:
        f = F[w]; pool = f["pool"]; ex_m, va_m = ~f["is_val"], f["is_val"]; cut = pool.cutoff_date.to_numpy(); y = pool.y.to_numpy(float)
        for r in RULES:
            if w == "B" and r["frame"] == "C": continue                                  # spending rules need the 60-day window: frame C only
            if r["kind"] == "ranking" and r["rule_id"] not in dirs: continue
            if r["kind"] == "ranking":
                d = dirs[r["rule_id"]]["direction"]; score = signed(pool, r, d)
                # grouped CV: direction re-learned inside each training fold, scores out of fold, top k% per cutoff on the pooled out-of-fold scores
                oof = np.full(len(pool), np.nan)
                for g in sorted(pool.cv_group.dropna().unique()):
                    te = (pool.cv_group == g).to_numpy(); dd, _, _ = fit_direction(pool[~te], r, f["jit"][~te]); oof[te] = dd * values(pool[te], r)
                for k in KS:
                    sel = crisp_topk(score, cut, k, f["jit"]); sets[(w, r["rule_id"], k)] = sel > 0
                    for fold, m, bt in (("explore", ex_m, f["boot_ex"]), ("validate", va_m, f["boot_va"])):
                        rows.append(dict(frame=w, group=r["group"], rule_id=r["rule_id"], kind="ranking", k=k, fold=fold, direction=d, **bt.lift(sel[m])))
                    sel_cv = crisp_topk(oof, cut, k, f["jit"]); rows.append(dict(frame=w, group=r["group"], rule_id=r["rule_id"], kind="ranking", k=k, fold="cv", direction=d, **f["boot_pool"].lift(sel_cv)))
            else:
                sel = np.nan_to_num(np.asarray(r["fn"](pool), float)); sets[(w, r["rule_id"], 0)] = sel > 0
                for fold, m, bt in (("explore", ex_m, f["boot_ex"]), ("validate", va_m, f["boot_va"])):
                    rows.append(dict(frame=w, group=r["group"], rule_id=r["rule_id"], kind="group", k=0, fold=fold, direction=0, **bt.lift(sel[m])))
    res = pd.DataFrame(rows)
    meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ("fn",)} for r in RULES]).rename(columns={"column": "feature"})
    meta["sorted_by_or_fact"] = np.where(meta.kind == "ranking", meta.label, meta.label)
    meta = meta.merge(pd.DataFrame(dirs).T.rename_axis("rule_id").reset_index(), on="rule_id", how="left")
    meta["direction_text"] = np.where(meta.direction == 1, "highest first", np.where(meta.direction == -1, "lowest first", ""))
    res.to_csv(OUTD / "rule_results.csv", index=False); meta.drop(columns=["frame"]).assign(frame=meta.frame).to_csv(REPORTS / "11_l1_rule_table.csv", index=False)

    # --- admission, overlap, independence ---
    cat, pairs, matrices = admit_and_check(F, res, sets, meta)
    cat.to_csv(OUTD / "segment_catalogue.csv", index=False); pairs.to_csv(OUTD / "independence_pairs.csv", index=False)
    cat[cat.status != "kept"].to_csv(OUTD / "dropped_appendix.csv", index=False)
    for (w, k), m in matrices.items(): m["share_A_in_B"].to_csv(OUTD / f"overlap_share_{w}_k{k}.csv"); m["lift_A_without_B"].to_csv(OUTD / f"overlap_lift_without_{w}_k{k}.csv")
    # membership of every admitted segment (yes/no; nobody is assigned to one segment)
    for w in frames:
        pool = F[w]["pool"][["client_id", "cutoff_date"]].copy()
        for (ww, rid, k), s in sets.items():
            if ww == w: pool[f"{rid}" + (f"@{k}" if k else "")] = s.astype(np.uint8)
        pool.to_csv(OUTD / f"membership_{w}.csv.gz", index=False)
    print("frozen", sha[:12], "| rules", len(RULES), "| result rows", len(res), "| catalogue", (cat.status == "kept").sum(), "kept,", (cat.status != "kept").sum(), "dropped")
    return res, cat, pairs


# ---------------------------------------------------------------------------------------------------------------------------------------
def seg_name(rid, k, meta):
    lab = meta.set_index("rule_id").label[rid]; kind = meta.set_index("rule_id").kind[rid]
    return f"{lab} (top {k}%)" if kind == "ranking" else lab


def admit_and_check(F, res, sets, meta):
    kinds = meta.set_index("rule_id").kind; groups = meta.set_index("rule_id").group
    cat_rows, pair_rows, matrices = [], [], {}
    group_status = {}                                                         # (frame, rule_id) -> (status, explained_by, sentence), decided in the k = 10 pass
    for w, f in F.items():
        va, bt = f["va"], f["boot_va"]
        sub = res[(res.frame == w)]
        for k in (10, 5, 20):
            cand = []
            for (ww, rid, kk), s in sets.items():
                if ww != w or kk not in (0, k): continue
                e = sub[(sub.rule_id == rid) & (sub.k == kk) & (sub.fold == "explore")].iloc[0]; v = sub[(sub.rule_id == rid) & (sub.k == kk) & (sub.fold == "validate")].iloc[0]
                c = sub[(sub.rule_id == rid) & (sub.k == kk) & (sub.fold == "cv")]
                role = "home" if (w == "B" or rid.startswith("S")) else "explainer"      # frame C: spending rules are the home rows; product rules only explain
                adm = bool(v.n_selected >= MIN_ROWS and v.positives >= MIN_POS and v.lift_low > 1 and e.lift > 1)
                cand.append(dict(frame=w, rule_id=rid, k=kk, role=role, admitted=adm, sel_va=s[f["is_val"]], explore_lift=e.lift, explore_low=e.lift_low, explore_rows=e.n_selected, explore_pos=e.positives,
                                 validate_lift=v.lift, validate_low=v.lift_low, validate_high=v.lift_high, validate_rows=v.n_selected, validate_pos=v.positives, validate_rate=v.rate,
                                 base_rate=v.base_rate, cv_lift=(c.lift.iloc[0] if len(c) else np.nan), cv_low=(c.lift_low.iloc[0] if len(c) else np.nan)))
            kept_b = {(x["rule_id"], x["k"]) for x in cat_rows if x["frame"] == "B" and x["status"] == "kept"}
            expl = [c for c in cand if c["role"] == "explainer" and (c["rule_id"], c["k"]) in kept_b]       # product rules the frame-B catalogue kept, re-measured in frame C
            is_group = lambda c: kinds[c["rule_id"]] == "group"
            if k == 10: judged = [c for c in cand if c["admitted"] and c["role"] == "home"]
            else: judged = [c for c in cand if c["admitted"] and c["role"] == "home" and not is_group(c)]
            order = sorted(judged, key=lambda c: -c["validate_lift"]); kept = list(expl)
            if k != 10:                                                       # groups decided in the k = 10 pass join as already-kept members
                kept += [c for c in cand if c["role"] == "home" and is_group(c) and group_status.get((w, c["rule_id"]), ("",))[0] == "kept"]
            names = [c["rule_id"] for c in (kept + order)]; S = {c["rule_id"]: c["sel_va"] for c in (kept + order)}; Sf = {n: S[n].astype(float) for n in names}
            share = pd.DataFrame(index=names, columns=names, dtype=float); without = share.copy()
            for a in names:
                for b in names:
                    if a == b: share.loc[a, b] = 1.0; continue
                    share.loc[a, b] = (S[a] & S[b]).sum() / max(S[a].sum(), 1)
                    only = S[a] & ~S[b]; without.loc[a, b] = bt.point(Sf[a] * (1 - Sf[b]), ref=(1 - Sf[a]) * (1 - Sf[b])) if only.sum() else np.nan
            matrices[(w, k)] = dict(share_A_in_B=share, lift_A_without_B=without)
            for c in order:
                a, status, explained, sentence = c["rule_id"], "kept", "", ""
                worst = None
                for b in kept:
                    bid = b["rule_id"]; sh = share.loc[a, bid]
                    if LAZY_PAIRS and not sh > SHARE_IN:                       # cannot be dependent: no interval needed
                        nan = dict(lift=np.nan, lift_low=np.nan); pair_rows.append(dict(frame=w, k=k, A=a, B=bid, share_A_in_B=sh, share_B_in_A=share.loc[bid, a] if bid in share.index else np.nan,
                                   rows_A_without_B=int((S[a] & ~S[bid]).sum()), lift_A=c["validate_lift"], lift_A_without_B=np.nan, low_A_without_B=np.nan, lift_A_inside_B=np.nan, low_A_inside_B=np.nan,
                                   lift_B=b["validate_lift"], lift_B_without_A=np.nan, low_B_without_A=np.nan, dependent=False)); continue
                    m = bt.lift(Sf[a] * (1 - Sf[bid]), ref=(1 - Sf[a]) * (1 - Sf[bid])); mi = bt.lift(Sf[a] * Sf[bid], ref=Sf[bid] * (1 - Sf[a]))
                    mb = bt.lift(Sf[bid] * (1 - Sf[a]), ref=(1 - Sf[a]) * (1 - Sf[bid])); n_out = int((S[a] & ~S[bid]).sum())
                    adds_out = not (n_out < MIN_WITHOUT or (not (m["lift_low"] > 1) and (m["lift"] - 1) < 0.5 * (c["validate_lift"] - 1)))
                    adds_in = bool(mi["lift_low"] > 1)
                    dep = bool(sh > SHARE_IN and not adds_out and not adds_in)
                    pair_rows.append(dict(frame=w, k=k, A=a, B=bid, share_A_in_B=sh, share_B_in_A=share.loc[bid, a] if bid in share.index else np.nan, rows_A_without_B=n_out,
                                          lift_A=c["validate_lift"], lift_A_without_B=m["lift"], low_A_without_B=m["lift_low"], lift_A_inside_B=mi["lift"], low_A_inside_B=mi["lift_low"],
                                          lift_B=b["validate_lift"], lift_B_without_A=mb["lift"], low_B_without_A=mb["lift_low"], dependent=dep))
                    if dep and (worst is None or sh > worst[1]): worst = (bid, sh, m["lift"], mi["lift"], b["k"], n_out, int(S[a].sum()))
                if worst:
                    status = "dependent"; explained = worst[0]
                    wl = f"only {worst[5]} of its {worst[6]} rows are left" if worst[5] < MIN_WITHOUT else f"lift falls to {worst[2]:.1f}"
                    bn = seg_name(worst[0], worst[4], meta)
                    sentence = (f"{seg_name(a, k, meta)}: lift {c['validate_lift']:.1f}. Without clients also in {bn}, {wl}; inside {bn} it does no better than the rest of that segment, "
                                f"so that segment explains the lift.")
                else: kept.append(c)
                if is_group(c): group_status[(w, a)] = (status, explained, sentence)
                cat_rows.append(_row(c, status, explained, sentence, meta, groups, kinds))
            # candidates that did not pass admission are listed too, so the catalogue shows what was tried
            for c in cand:
                if not c["admitted"] and c["role"] == "home" and not (is_group(c) and k != 10): cat_rows.append(_row(c, "no lift", "", "", meta, groups, kinds))
    return pd.DataFrame(cat_rows), pd.DataFrame(pair_rows), matrices


def _kk(rid, k, sets, w): return k if (w, rid, k) in sets else 0


def _row(c, status, explained, sentence, meta, groups, kinds):
    rid = c["rule_id"]; k = c["k"]
    return dict(frame=c["frame"], group=groups[rid], rule_id=rid, kind=kinds[rid], k=k, segment=seg_name(rid, k, meta), status=status, explained_by=explained, sentence=sentence,
                explore_rows=c["explore_rows"], explore_pos=c["explore_pos"], explore_lift=c["explore_lift"], validate_rows=c["validate_rows"], validate_pos=c["validate_pos"],
                validate_rate=c["validate_rate"], base_rate=c["base_rate"], validate_lift=c["validate_lift"], validate_low=c["validate_low"], validate_high=c["validate_high"],
                cv_lift=c["cv_lift"], cv_low=c["cv_low"])


if __name__ == "__main__":
    run(tuple(sys.argv[1:]) or ("B", "C"))
