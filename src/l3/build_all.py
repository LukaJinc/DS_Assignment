"""Layer 3 decision table at the scoring date: `python -m src.l3.build_all`. One row per layer 1 candidate (7,392), nothing fitted, no outcome read.

Layer 1: membership in the five chosen segments, recomputed with their frozen definitions on the candidate list of the scoring date (top 10% of the list for
         a ranking, the yes/no fact for a group, ties broken by one seeded jitter, empty values last), plus each segment's validated lift (descriptive).
Layer 2: the points label, retention expectation and value estimate from data/outputs/l2/l2_client_table.csv.
Layer 3: the risk cut (applied AFTER the segments, so their validated definitions are unchanged) and the evidence group. Lapsed clients are not candidates and stay out.
"""
import numpy as np, pandas as pd
from src.l1.config import DIRS, ASOF, SEED
from src.l1.rules.catalogue import crisp_topk
from src.l1.rules.catalogue import REPORTS
from .config import OUT, RISK_EXCLUDE, V_GATE, SEGMENTS, GROUPS, CELLS, NO_PILOT, PLAT_CASE

L2 = OUT.parent / "l2" / "l2_client_table.csv"


def _feature_frame(cols, cutoff=ASOF) -> pd.DataFrame:
    out = None
    for name in ("profile", "lifecycle", "holdings_ext"):
        d = pd.read_csv(DIRS["features"] / f"{name}.csv", parse_dates=["cutoff_date"]); d = d[d.cutoff_date == cutoff].set_index("client_id")
        keep = [c for c in cols if c in d.columns and (out is None or c not in out.columns)]
        out = d[keep] if out is None else out.join(d[keep])
    return out


def segment_flags_from(F: pd.DataFrame, rules: pd.DataFrame, cutoff=ASOF) -> pd.DataFrame:
    """Membership from a feature frame (one row per candidate, the columns the five rules read). `cutoff` is one date or one date per row: the top 10% of a ranking
    is taken inside each cutoff. Ties are broken by one seeded jitter, positional in the frame, so the frame must be in client order."""
    n = len(F); cut = np.array([cutoff] * n) if np.isscalar(cutoff) or isinstance(cutoff, pd.Timestamp) else np.asarray(cutoff); jit = np.random.default_rng(SEED).random(n); out = {}
    for s in SEGMENTS:
        rid, k = (s.split("@") + [0])[:2]; r = rules.loc[rid]; x = F[r.feature]
        out[s] = (x == 1).to_numpy() if r.kind == "group" else crisp_topk((r.direction * x).to_numpy(float), cut, int(k), jit).astype(bool)
    return pd.DataFrame(out, index=F.index)


def segment_flags(cand_index: pd.Index, rules: pd.DataFrame, cutoff=ASOF) -> pd.DataFrame:
    """Membership at a cutoff (default the scoring date) from the frozen rule table (feature, kind, direction), features read from the L1 files."""
    feats = _feature_frame(sorted({rules.loc[s.split("@")[0], "feature"] for s in SEGMENTS}), cutoff)
    return segment_flags_from(feats.reindex(cand_index), rules, cutoff)


def assign_group(t: pd.DataFrame) -> pd.Series:
    g = np.select(
        [t.risk_excluded, t.n_segments == 0, ~t.l2_can_size, t.points_label != "all", t.premium == 1],
        ["X", "E", "D", "C", "A"], default="B")
    return pd.Series(g, index=t.index, name="evidence_group")


def assign_cell(t: pd.DataFrame) -> pd.DataFrame:
    """Pilot cell, angle and card of every candidate (see config.CELLS). A client is tested for cell 1, then 2, then 3, and keeps the first it fits; 0 = in no cell.
    The three tests use only layer 1 membership, the risk cut and layer 2 facts, so the result is a pure function of the data on the scoring date."""
    ok = ~t.risk_excluded & (t.n_segments > 0) & t.has_spend
    c1 = ok & (t.seg_P4 == 1) & (t[PLAT_CASE] == "all")
    c2 = ok & ~c1 & t.short_history & t.points_label.isin(["all", "some"])
    c3 = ok & ~c1 & ~c2 & ~t.short_history & (t.points_label == "all")
    cell = np.select([c1, c2, c3], [1, 2, 3], default=0)
    return pd.DataFrame({"pilot_cell": cell, "pilot_angle": [CELLS.get(c, NO_PILOT + ("",))[0] for c in cell],
                         "offer_card": [CELLS.get(c, NO_PILOT + ("",))[1] for c in cell]}, index=t.index)


def decide(F: pd.DataFrame, L2t: pd.DataFrame, rules: pd.DataFrame, sel: pd.DataFrame, cutoff=ASOF) -> pd.DataFrame:
    """The decision table. F: candidates (index client_id, client order) with risk_category and the rule features; L2t: the layer 2 client table (index client_id);
    sel: selected-segment table indexed by segment (validated lifts). Nothing is fitted and no outcome is read."""
    t = pd.DataFrame(index=pd.Index(F.index, name="client_id")); t["risk_category"] = F.risk_category
    S = segment_flags_from(F, rules, cutoff); t = t.join(S.add_prefix("seg_"))
    t["n_segments"] = S.sum(axis=1)
    t["segments"] = S.apply(lambda r: ";".join(c for c in S.columns if r[c]), axis=1)
    lifts = sel.validate_lift.reindex(S.columns).to_numpy()
    best = np.where(S.to_numpy(), lifts, -np.inf).max(axis=1); t["strongest_segment_validate_lift"] = np.where(np.isfinite(best), best, np.nan)   # highest validated lift among the segments the client is in
    keep = ["premium", "tenure_months", "has_spend", "short_history", "established", "annual_spend", "annual_spend_alt", "rate_now",
            f"case_gold_v{V_GATE}", f"case_plat_v{V_GATE}", "case_plat_over_gold_v0.005", "default_card", "months_open_12m_2025", "months_open_12m_pooled",
            "exp_extra_spend_12m_2025", "exp_extra_spend_12m_pooled", "n_amex_offers_gold", "offer_spend_share_gold", "n_any_card_offers"]
    t = t.join(L2t[keep].rename(columns={f"case_gold_v{V_GATE}": "points_label", f"case_plat_v{V_GATE}": "points_label_platinum"}))
    t["risk_excluded"] = t.risk_category.isin(RISK_EXCLUDE)
    t["l2_can_size"] = t.has_spend & ~t.short_history
    t["retention_expectation"] = np.where(t.premium == 1, "longer (premium)", "shorter (not premium)")
    t["evidence_group"] = assign_group(t)
    t["evidence_label"] = t.evidence_group.map(GROUPS)
    t = t.join(assign_cell(t))
    return t


def build() -> pd.DataFrame:
    sp = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"]); sp = sp[(sp.cutoff_date == ASOF) & (sp.status == "candidate")]
    rules = pd.read_csv(REPORTS / "11_l1_rule_table.csv").drop_duplicates("rule_id").set_index("rule_id")
    sel = pd.read_csv(REPORTS / "14_selected_segments.csv").set_index("segment")
    cols = sorted({rules.loc[s.split("@")[0], "feature"] for s in SEGMENTS}) + ["risk_category"]
    F = _feature_frame(cols, ASOF).reindex(pd.Index(sp.client_id.values, name="client_id"))
    return decide(F, pd.read_csv(L2, index_col=0), rules, sel)


def funnel(t: pd.DataFrame) -> pd.DataFrame:
    e = t[~t.risk_excluded]; m = e[e.n_segments > 0]; s = m[m.has_spend]
    rows = [("all candidates at the scoring date", len(t)), ("after the risk cut", len(e)), ("... in at least one of the five segments", len(m)),
            ("... with debit spend (layer 2 can describe them)", len(s)), ("... points not 'none' at the gate value", int((s.points_label != "none").sum())),
            ("... points clear in every reading", int((s.points_label == "all").sum())), ("... and not joined inside the window", int(((s.points_label == "all") & ~s.short_history).sum()))]
    return pd.DataFrame(rows, columns=["step", "clients"])


def group_summary(t: pd.DataFrame) -> pd.DataFrame:
    g = t.groupby("evidence_group")
    d = pd.DataFrame({"label": g.evidence_label.first(), "clients": g.size(), "share_of_candidates": g.size() / len(t), "premium_share": g.premium.mean(),
                      "median_segments": g.n_segments.median(), "mean_strongest_validate_lift": g.strongest_segment_validate_lift.mean(),
                      "with_value_estimate": g.exp_extra_spend_12m_2025.apply(lambda x: x.notna().mean()), "median_annual_spend": g.annual_spend.median(),
                      "median_extra_spend_12m_2025": g.exp_extra_spend_12m_2025.median(), "median_months_open_2025": g.months_open_12m_2025.mean()})
    return d.reindex(list(GROUPS))


def segment_summary(t: pd.DataFrame) -> pd.DataFrame:
    sel = pd.read_csv(REPORTS / "14_selected_segments.csv").set_index("segment"); e = t[~t.risk_excluded]; rows = []
    for s in SEGMENTS:
        a, b = t[t[f"seg_{s}"]], e[e[f"seg_{s}"]]
        rows.append(dict(segment=s, label=sel.label[s], validate_lift=sel.validate_lift[s], validate_low=sel.validate_low[s], at_scoring_date=len(a), after_risk_cut=len(b),
                         removed_by_risk=1 - len(b) / len(a), premium=b.premium.mean(), short_history=b.short_history.mean(), no_debit_spend=(~b.has_spend).mean(),
                         with_value_estimate=b.exp_extra_spend_12m_2025.notna().mean()))
    return pd.DataFrame(rows).set_index("segment")


def overlap(t: pd.DataFrame) -> pd.DataFrame:
    e = t[~t.risk_excluded]; S = e[[f"seg_{s}" for s in SEGMENTS]].to_numpy(bool)
    m = [[(S[:, i] & S[:, j]).sum() / S[:, i].sum() if i != j else np.nan for j in range(len(SEGMENTS))] for i in range(len(SEGMENTS))]
    return pd.DataFrame(m, index=SEGMENTS, columns=SEGMENTS)


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_columns", 30, "display.max_colwidth", 80)
    t = build(); t.to_csv(OUT / "l3_client_table.csv")
    f = funnel(t); f.to_csv(OUT / "funnel.csv", index=False); g = group_summary(t); g.to_csv(OUT / "evidence_groups.csv"); s = segment_summary(t); s.to_csv(OUT / "segment_summary.csv"); o = overlap(t); o.to_csv(OUT / "segment_overlap_after_risk.csv")
    print(f.to_string(index=False)); print(); print(g.round(3).to_string()); print(); print(s.round(3).to_string()); print(); print(o.round(2).to_string())
