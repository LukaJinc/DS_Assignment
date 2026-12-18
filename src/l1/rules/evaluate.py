"""The yardstick for every rule, written once so each notebook stays short.

A rule either SELECTS clients (a yes/no per row) or SCORES them (a number per row). Both are turned into a selection weight in [0, 1]
per row: 1 for selected, 0 for not, and for a score the top k% of rows, with a tie at the cut split in proportion. Everything downstream
(rate, lift, recall, baselines, adjusted lift) is computed from that weight.

Uncertainty: clients are resampled with replacement (a client appears in many cutoffs), 500 draws, fixed seed, the same draws for
every score so differences are paired. Claim type is always "targeting": a rule picks clients with a higher opening rate, nothing more."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr

KS = (5, 10, 20)
SEED = 42
STRATA_BANDS = [-np.inf, 3, 6, 12, 24, np.inf]


# --- selection weights -------------------------------------------------------------------------------------------------------------
def top_share(score, k, w=None):
    """Selection weight for the top k% of rows by score (higher = better). NaN scores rank last. Ties at the cut share the remainder."""
    s = np.where(np.isnan(np.asarray(score, float)), -np.inf, np.asarray(score, float)); n = len(s)
    w = np.ones(n) if w is None else np.asarray(w, float)
    order = np.argsort(-s, kind="stable"); ss = s[order]; ww = w[order]
    starts = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]; gw = np.add.reduceat(ww, starts); cum = np.cumsum(gw)
    target = w.sum() * k / 100; i = np.searchsorted(cum, target, side="right")
    gsel = np.zeros(len(gw)); gsel[:i] = 1
    if i < len(gw): gsel[i] = (target - (cum[i - 1] if i else 0)) / gw[i]
    sel = np.empty(n); sel[order] = np.repeat(gsel, np.diff(np.r_[starts, n]))
    return sel


# --- metrics on a selection weight ---------------------------------------------------------------------------------------------------
def sel_metrics(y, sel, w=None):
    """Counts and rates of a selection. w = row weights (bootstrap draws); the default is one per row."""
    y = np.asarray(y, float); sel = np.asarray(sel, float); w = np.ones(len(y)) if w is None else np.asarray(w, float)
    n, pos = w.sum(), (w * y).sum(); n_sel, pos_sel = (w * sel).sum(), (w * sel * y).sum()
    rate = pos_sel / n_sel if n_sel else np.nan; base = pos / n if n else np.nan
    return dict(n=n, positives=pos, n_selected=n_sel, positives_selected=pos_sel, rate=rate, base_rate=base,
                lift=rate / base if base else np.nan, recall=pos_sel / pos if pos else np.nan, share=n_sel / n if n else np.nan)


def score_metrics(y, score, w=None, ks=KS):
    """capture@k (share of positives in the top k%), lift = capture / (k/100), and AUC. Ties split in proportion."""
    y = np.asarray(y, float); s = np.where(np.isnan(np.asarray(score, float)), -np.inf, np.asarray(score, float)); w = np.ones(len(y)) if w is None else np.asarray(w, float)
    out = {}
    for k in ks:
        m = sel_metrics(y, top_share(s, k, w), w); out[f"capture@{k}"] = m["recall"]; out[f"lift@{k}"] = m["recall"] / (k / 100)
    order = np.argsort(-s, kind="stable"); ss = s[order]; starts = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]
    gw = np.add.reduceat(w[order], starts); gp = np.add.reduceat((w * y)[order], starts); gn = gw - gp
    P, N = gp.sum(), gn.sum(); after = N - np.cumsum(gn)
    out["auc"] = (gp * (after + 0.5 * gn)).sum() / (P * N) if P and N else np.nan
    return out


# --- uncertainty: bootstrap by client ------------------------------------------------------------------------------------------------
def boot_draws(fn, client_id, B=500, seed=SEED):
    """fn(w) -> dict of numbers, called with B bootstrap row-weight vectors (client resampling). Returns a DataFrame, one row per draw.
    The same seed gives the same client draws, so two calls are paired when the client list is the same."""
    codes, uniq = pd.factorize(np.asarray(client_id)); rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=B)
    return pd.DataFrame([fn(counts[b][codes].astype(float)) for b in range(B)])


def ci(draws, level=0.95):
    a = (1 - level) / 2; return draws.quantile([a, 1 - a]).rename(index={a: "low", 1 - a: "high"})


# --- baselines, adjustment, dose-response --------------------------------------------------------------------------------------------
def baseline_scores(df, seed=SEED):
    """The three yardsticks every rule must beat: a random list, newest clients first, premium first. Needs the profile block."""
    return {"random": np.random.default_rng(seed).random(len(df)), "tenure_only": -df.tenure_at_cutoff.to_numpy(float), "tier_only": df.premium_at_cutoff.to_numpy(float)}


def default_strata(df):
    """Strata for the adjusted lift: tenure band x premium x income tercile (terciles inside the frame)."""
    t = pd.cut(df.tenure_at_cutoff, STRATA_BANDS, labels=False).astype("Int64").astype(str)
    i = pd.qcut(df.income_monthly.rank(method="first"), 3, labels=False).astype(str)
    return (t + "|" + df.premium_at_cutoff.astype(str) + "|" + i).to_numpy()


def adjusted_lift(y, sel, strata, w=None):
    """Mantel-Haenszel risk ratio of selected vs not selected, comparing like with like inside each stratum.
    1.0 = no difference once tenure, tier and income are held fixed."""
    y = np.asarray(y, float); sel = np.asarray(sel, float); w = np.ones(len(y)) if w is None else np.asarray(w, float)
    code = pd.factorize(np.asarray(strata))[0]; bc = lambda v: np.bincount(code, weights=v)
    n1, a = bc(w * sel), bc(w * sel * y); n0, c = bc(w * (1 - sel)), bc(w * (1 - sel) * y); N = n1 + n0; ok = N > 0     # a stratum can vanish in a bootstrap draw
    den = (c[ok] * n1[ok] / N[ok]).sum()
    return (a[ok] * n0[ok] / N[ok]).sum() / den if den else np.nan


def dose_response(x, y, bins=5):
    """Opening rate by quantile bin of a feature or score, and whether it rises (or falls) steadily.
    Returns (table, summary). summary: spearman of bin number vs rate, and the share of steps that go the same way as the trend."""
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    d["bin"] = pd.qcut(d.x.rank(method="first"), bins, labels=False)
    t = d.groupby("bin").agg(n=("y", "size"), positives=("y", "sum"), rate=("y", "mean"), x_low=("x", "min"), x_high=("x", "max"))
    rho = spearmanr(t.index, t.rate).statistic if len(t) > 2 else np.nan; steps = np.sign(np.diff(t.rate.to_numpy()))
    same = (steps == np.sign(rho)).mean() if len(steps) and rho == rho else np.nan
    return t, dict(spearman=rho, steps_same_way=same)


# --- cross-validation by client ------------------------------------------------------------------------------------------------------
def cv_scores(df, fit, group="cv_group"):
    """Out-of-fold scores. fit(train_df) -> function(test_df) -> scores, so thresholds or trees are re-learned inside each training fold.
    All rows of a client share a group (see splits), so a client never sits on both sides."""
    out = pd.Series(np.nan, index=df.index)
    for g in sorted(df[group].dropna().unique()):
        te = df[group] == g; out[te] = np.asarray(fit(df[~te])(df[te]), float)
    return out


# --- one rule, one fold -> the rows of rule_results.csv --------------------------------------------------------------------------------
def fold_row(df, score, kind="select", k=10, B=500, joiner_col="seg_recent_joiner_90d"):
    """All numbers for one rule on one fold. kind='select': score is a 0/1 selection. kind='score': the top k% by score is the selection.
    Compared with the same-size lists from the three baselines; lift outside recent joiners; Mantel-Haenszel adjusted lift."""
    y = df.y.to_numpy(); score = np.asarray(score, float); sel = score if kind == "select" else top_share(score, k)
    share = sel.mean() * 100; strata = default_strata(df)
    bsel = {nm: top_share(s, share) for nm, s in baseline_scores(df).items()}          # baseline lists are fixed at the point-estimate size; clients are resampled around them
    m = sel_metrics(y, sel); row = dict(n_candidates=int(m["n"]), n_positive_total=int(m["positives"]), n_selected=round(m["n_selected"], 1),
                                        n_positive=round(m["positives_selected"], 1), rate=m["rate"], base_rate=m["base_rate"], lift=m["lift"], recall=m["recall"])
    def boot(w):
        r = sel_metrics(y, sel, w); d = dict(rate=r["rate"], lift=r["lift"], adj=adjusted_lift(y, sel, strata, w))
        for nm, b in bsel.items(): d[f"vs_{nm}"] = r["rate"] / sel_metrics(y, b, w)["rate"]
        return d
    dr = boot_draws(boot, df.client_id, B=B); c = ci(dr)
    row.update(ci_low=c.rate["low"], ci_high=c.rate["high"], lift_ci_low=c.lift["low"], lift_ci_high=c.lift["high"], adjusted_lift=adjusted_lift(y, sel, strata),
               adjusted_ci_low=c.adj["low"], adjusted_ci_high=c.adj["high"])
    for nm, b in bsel.items():
        r0 = sel_metrics(y, b)["rate"]; row[f"lift_vs_{nm}"] = row["rate"] / r0 if r0 else np.nan
        row[f"lift_vs_{nm}_ci_low"], row[f"lift_vs_{nm}_ci_high"] = c[f"vs_{nm}"]["low"], c[f"vs_{nm}"]["high"]
    if joiner_col in df:
        o = ~df[joiner_col].to_numpy(bool); mo = sel_metrics(y[o], sel[o]); row["lift_outside_joiners"] = mo["lift"]; row["n_selected_outside_joiners"] = round(mo["n_selected"], 1)
    if kind == "score":
        row.update(score_metrics(y, score)); t, s = dose_response(score, y); row["dose_spearman"], row["dose_steps_same_way"] = s["spearman"], s["steps_same_way"]
    return row
