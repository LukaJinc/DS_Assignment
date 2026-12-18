"""Numbers of the report, from the per-script table only.

Rules fixed before any run (reports/voice_text_eval.md):
  * rates get Wilson 95% intervals; a zero count also gets the rule-of-three upper bound 3/n;
  * judge scores get a 95% bootstrap interval that resamples CLIENTS (a client's scripts are not independent), 2000 draws, seed 42;
  * selection: a variant is eligible only if grounding has ZERO failures on held-out + edge + extended scripts; among the eligible, the highest mean judge score on held-out + the
    judged extended sample; ties are broken by the constraint all-pass rate on the same scripts; with no eligible variant there is no winner;
  * sensitivity: the same rule with the paraphrased system prompt (Bp) in place of B."""
import numpy as np
import pandas as pd

SEED = 42
DRAWS = 2000
DIMS = ["relevance", "personalisation", "clarity", "tone"]
GROUND_SPLITS = ["held_out", "edge", "extended"]
JUDGE_SPLITS = ["held_out", "extended"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate_row(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else np.nan, "lo": lo, "hi": hi, "rule_of_three_upper": (3 / n if (k == 0 and n) else np.nan)}


def boot_mean(df: pd.DataFrame, col: str, by: str = "client_id") -> dict:
    """Mean of `col`; CI by resampling clients (each client contributes the mean of its own scripts)."""
    g = df.dropna(subset=[col]).groupby(by)[col].mean()
    if len(g) == 0: return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n_clients": 0}
    rng = np.random.default_rng(SEED); v = g.to_numpy(); m = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(DRAWS)]
    return {"mean": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)), "n_clients": int(len(g))}


def variant_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v, g in df.groupby("variant"):
        gs = g[g.split.isin(GROUND_SPLITS) & (g.status == "script")]; ok = gs.grounded.astype(bool)
        n_nums = int(gs.n_numbers.sum()); bad_nums = int(gs.n_untraced.sum())
        scored = g[g.split.isin(["held_out", "edge", "extended"])]; allp = scored[scored.status != "no_call"]
        jg = g[g.split.isin(JUDGE_SPLITS)]
        r = {"variant": v, "scripts_grounding": len(gs), "grounding_failures": int((~ok).sum()), **{f"grounding_{k}": x for k, x in rate_row(int((~ok).sum()), len(gs)).items() if k in ("rate", "lo", "hi", "rule_of_three_upper")},
             "numbers": n_nums, "numbers_untraced": bad_nums, "trace_rate": (1 - bad_nums / n_nums) if n_nums else np.nan,
             "scripts_constraints": len(allp), "all_pass_rate": float(allp.all_pass.mean()) if len(allp) else np.nan, **{f"all_pass_{k}": x for k, x in rate_row(int(allp.all_pass.sum()), len(allp)).items() if k in ("lo", "hi")},
             "expectation_ok_rate": float(scored.expectation_ok.mean()) if len(scored) else np.nan,
             "status_failed": int((g.status == "failed").sum()), "status_abstain": int((g.status == "abstain").sum()), "words_mean": float(gs.words.mean()) if len(gs) else np.nan}
        for d in DIMS:
            b = boot_mean(jg, f"judge_{d}"); r.update({f"{d}": b["mean"], f"{d}_lo": b["lo"], f"{d}_hi": b["hi"]})
        b = boot_mean(jg, "judge_mean"); r.update(judge_mean=b["mean"], judge_mean_lo=b["lo"], judge_mean_hi=b["hi"], judge_clients=b["n_clients"])
        r["judge_unsupported_per_script"] = float(jg.judge_unsupported.mean()) if jg.judge_unsupported.notna().any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("variant")


def check_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Pass rate of every constraint check per variant (scripts with status 'script' on held-out, edge, extended)."""
    g = df[df.split.isin(GROUND_SPLITS) & (df.status == "script")]; out = {}
    for v, x in g.groupby("variant"):
        n = len(x); fails = x.failed_checks.fillna("").str.split(",").explode(); fails = fails[fails != ""].value_counts()
        out[v] = {"n_scripts": n, **{k: 1 - fails.get(k, 0) / n for k in sorted(set(fails.index))}}
    return pd.DataFrame(out).T.fillna(1.0)


def select(table: pd.DataFrame) -> dict:
    """The selection rule. Returns {winner, eligible, reason}."""
    elig = table[table.grounding_failures == 0]
    if elig.empty: return {"winner": None, "eligible": [], "reason": "no variant has zero grounding failures"}
    t = elig.sort_values(["judge_mean", "all_pass_rate"], ascending=False)
    top = t.iloc[0]; tie = len(t) > 1 and abs(t.iloc[0].judge_mean - t.iloc[1].judge_mean) < 1e-9
    return {"winner": t.index[0], "eligible": list(t.index), "reason": "highest judge mean among variants with zero grounding failures" + ("; tie broken by constraint all-pass rate" if tie else ""),
            "judge_mean": float(top.judge_mean), "all_pass_rate": float(top.all_pass_rate)}


def sensitivity(df: pd.DataFrame, df_p: pd.DataFrame) -> dict:
    """Does the winner change when the paraphrased system prompt (Bp) replaces B? df_p: the scripts of the paraphrase stage (variant 'Bp')."""
    sub = df[df.variant != "B"]
    alt = pd.concat([sub, df_p.assign(variant="B")]) if len(df_p) else sub
    return {"original": select(variant_table(df)), "paraphrased_B": select(variant_table(alt)) if len(alt) else None}


def pair_table(pw: pd.DataFrame) -> pd.DataFrame:
    if pw.empty: return pw
    w = pw.assign(outcome=pw.winner.map({"a": "first_wins", "b": "second_wins", "tie": "tie_or_inconsistent"}))      # not "a"/"b": those are column names above
    t = w.groupby(["a", "b"]).outcome.value_counts().unstack(fill_value=0).rename_axis(None, axis=1).reset_index()
    return t.rename(columns={"a": "first", "b": "second"})


def retest_summary(rt: pd.DataFrame) -> dict:
    if rt.empty: return {}
    out = {"n": len(rt)}
    for d in DIMS:
        diff = (rt[f"{d}_1"] - rt[f"{d}_2"]).abs(); out[d] = {"same": float((diff == 0).mean()), "within_1": float((diff <= 1).mean())}
    out["unsupported_agree"] = float(((rt.unsupported_1 > 0) == (rt.unsupported_2 > 0)).mean())
    return out


def figure(table: pd.DataFrame, path) -> None:
    """One figure, two panels, grouped bars with 95% intervals. Static image: one mode (light). Colours: first three validated slots of the reference palette; the two warm/green slots
    sit under 3:1 on white, so every bar group is labelled directly and the legend names the variants (relief rule)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}; ink, sub, grid = "#191919", "#666666", "#e6e6e6"
    names = {"A": "A  plain prompt", "B": "B  structured, placeholders", "C": "C  B + examples + self-audit"}
    vs = [v for v in ("A", "B", "C") if v in table.index]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]}); fig.patch.set_facecolor("white")
    w = 0.26
    for i, v in enumerate(vs):
        x = np.arange(len(DIMS)) + (i - (len(vs) - 1) / 2) * w; m = table.loc[v, DIMS].to_numpy(float); lo = table.loc[v, [f"{d}_lo" for d in DIMS]].to_numpy(float); hi = table.loc[v, [f"{d}_hi" for d in DIMS]].to_numpy(float)
        a1.bar(x, m, w - 0.03, color=col[v], label=names[v], zorder=2); a1.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=ink, elinewidth=1.2, capsize=3, zorder=3)
    a1.set_xticks(range(len(DIMS))); a1.set_xticklabels([d.capitalize() for d in DIMS], color=ink); a1.set_ylim(0, 5.4); a1.set_ylabel("Judge score (1 to 5)", color=sub)
    a1.set_title("Judge scores by variant (mean, 95% interval over clients)", loc="left", color=ink, fontsize=11)
    labels = ["Grounding\nsupported", "All checks\npass"]
    for i, v in enumerate(vs):
        x = np.arange(2) + (i - (len(vs) - 1) / 2) * w; k = [1 - table.loc[v, "grounding_rate"], table.loc[v, "all_pass_rate"]]
        lo = [1 - table.loc[v, "grounding_hi"], table.loc[v, "all_pass_lo"]]; hi = [1 - table.loc[v, "grounding_lo"], table.loc[v, "all_pass_hi"]]
        a2.bar(x, k, w - 0.03, color=col[v], zorder=2); a2.errorbar(x, k, yerr=[np.array(k) - np.array(lo), np.array(hi) - np.array(k)], fmt="none", ecolor=ink, elinewidth=1.2, capsize=3, zorder=3)
    a2.set_xticks(range(2)); a2.set_xticklabels(labels, color=ink); a2.set_ylim(0, 1.08); a2.set_title("Share of scripts (Wilson 95% interval)", loc="left", color=ink, fontsize=11)
    for a in (a1, a2):
        a.grid(axis="y", color=grid, linewidth=0.8, zorder=0); a.set_axisbelow(True)
        for s in ("top", "right", "left"): a.spines[s].set_visible(False)
        a.spines["bottom"].set_color("#bdbdbd"); a.tick_params(colors=sub, length=0)
    a1.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12), labelcolor=ink, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor="white"); plt.close(fig)
