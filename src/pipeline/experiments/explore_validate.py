"""Experiment `l1-explore-validate`: the five frozen segments on the explore months (2024-01..2025-06) and the validate months (2025-07..2025-11).

One parent run per rule set (tagged with its sha and the store version), one nested run per segment. Logged per segment: rows, openers, base rate, lift and its
95% client-bootstrap interval (500 draws, seed 42) for both parts, and the lift month by month as a step metric. On the parent: the overlap matrix, the reach of the five
together, the independence check for every pair, and a comparison with the record frozen on 2026-12-17.
Nothing here reads the test month.        python -m src.pipeline.cli explore_validate"""
import numpy as np, pandas as pd
import mlflow
from src.l1.rules import catalogue as C
from src.l1.rules.december import overlap
from src.l3.build_all import segment_flags_from
from src.l3.config import SEGMENTS
from .. import frames, frozen, tracking

NAN = float("nan")


def compute(B=500) -> dict:
    fr = frames.labelled_frame(); rules, sel = frozen.rules(), frozen.selected()
    S = segment_flags_from(fr.set_index("client_id"), rules, fr.as_of_date.to_numpy())             # top 10% inside each monthly cutoff; the fact for a group
    S = {s: S[s].to_numpy() for s in SEGMENTS}; y = fr.y.to_numpy(float); role = fr.role.to_numpy(); cid = fr.client_id.to_numpy(); month = fr.as_of_date.to_numpy()
    rows = []; boots = {}
    for part in ("explore", "validate"):
        ix = np.flatnonzero(role == part); bt = C.Boot(cid[ix], y[ix], B); boots[part] = (ix, bt)
        for s in SEGMENTS:
            r = bt.lift(S[s][ix].astype(float)); rows.append(dict(segment=s, part=part, candidates=len(ix), openers=int(y[ix].sum()), members=r["n_selected"], openers_in_segment=r["positives"],
                                                              base_rate=r["base_rate"], rate=r["rate"], lift=r["lift"], lift_low=r["lift_low"], lift_high=r["lift_high"]))
    seg = pd.DataFrame(rows)
    vix, _ = boots["validate"][0], None
    Sv = {s: S[s][vix] for s in SEGMENTS}; share, jac, chance, reach, outside, pairs, _ = overlap(Sv, y[vix], cid[vix], SEGMENTS)
    mon = []
    for m in sorted(set(month)):
        ix = np.flatnonzero(month == m); bt = C.Boot(cid[ix], y[ix], B)
        for s in SEGMENTS:
            r = bt.lift(S[s][ix].astype(float)); mon.append(dict(cutoff=m[:7], segment=s, role=str(role[ix[0]]), candidates=len(ix), members=r["n_selected"], openers_in_segment=r["positives"],
                                                                 month_openers=int(y[ix].sum()), lift=r["lift"], low=r["lift_low"], high=r["lift_high"]))
    mon = pd.DataFrame(mon)
    v = seg[seg.part == "validate"].set_index("segment"); e = seg[seg.part == "explore"].set_index("segment")
    cmp = pd.DataFrame({"explore_lift": e.lift, "frozen_explore_lift": sel.explore_lift, "validate_lift": v.lift, "frozen_validate_lift": sel.validate_lift,
                        "validate_low": v.lift_low, "frozen_validate_low": sel.validate_low, "validate_high": v.lift_high, "frozen_validate_high": sel.validate_high}).loc[SEGMENTS]
    for k in ("explore_lift", "validate_lift", "validate_low", "validate_high"): cmp[f"diff_{k}"] = (cmp[k] - cmp[f"frozen_{k}"]).abs()
    return dict(segments=seg, monthly=mon, share=share, jaccard=jac, chance=chance, reach=pd.DataFrame([reach]), outside=outside, pairs=pairs, vs_frozen=cmp, frame=fr)


def run(B=500):
    uri = tracking.setup("explore_validate"); r = compute(B); rules, sel = frozen.rules(), frozen.selected(); seg, mon, cmp = r["segments"], r["monthly"], r["vs_frozen"]
    with mlflow.start_run(run_name=f"rules-{frozen.rules_sha()}"):
        mlflow.set_tags(tracking.common_tags({"role": "explore+validate", "test_month_read": "no"}))
        mlflow.log_params({"segments": ",".join(SEGMENTS), "bootstrap_draws": B, "bootstrap_seed": C.SEED, "explore": "2024-01..2025-06", "validate": "2025-07..2025-11"})
        for s in SEGMENTS:
            rid, k = (s.split("@") + [0])[:2]; ru = rules.loc[rid]
            with mlflow.start_run(run_name=s, nested=True):
                mlflow.set_tags({"segment": s, "label": str(ru.label), "kind": str(ru.kind), "cv_lift_reference": "recorded 2026-12-17 by the catalogue cross-validation, not recomputed here"})
                mlflow.log_params({"rule_id": rid, "kind": ru.kind, "top_percent": int(k), "feature": ru.feature, "direction": "" if pd.isna(ru.direction) else int(ru.direction)})
                for part in ("explore", "validate"):
                    d = seg[(seg.segment == s) & (seg.part == part)].iloc[0]
                    mlflow.log_metrics({f"{part}_{c}": float(d[c]) for c in ("candidates", "openers", "members", "openers_in_segment", "base_rate", "rate", "lift", "lift_low", "lift_high")})
                if pd.notna(sel.cv_lift[s]): mlflow.log_metric("cv_lift_reference", float(sel.cv_lift[s]))
                m = mon[mon.segment == s].reset_index(drop=True)
                for i, row in m.iterrows(): mlflow.log_metrics({"month_lift": float(row.lift), "month_lift_low": float(row.low) if pd.notna(row.low) else NAN, "month_lift_high": float(row.high) if pd.notna(row.high) else NAN}, step=int(i))
                tracking.log_table(m, "monthly_lift")
        reach = r["reach"].iloc[0]
        mlflow.log_metrics({"reach_union_share_of_rows": float(reach.union_share_of_rows), "reach_share_of_openers": float(reach.share_of_openers), "reach_union_openers": float(reach.union_openers),
                            "pairs_dependent": float(r["pairs"].dependent.sum()), "pairs_examined": float(len(r["pairs"])), "max_abs_diff_vs_frozen": float(cmp.filter(like="diff_").to_numpy().max())})
        for name, df, idx in (("segments", seg, False), ("overlap_share", r["share"], True), ("overlap_jaccard", r["jaccard"], True), ("independence_pairs", r["pairs"], False),
                              ("outside_others", r["outside"], False), ("reach", r["reach"], False), ("monthly_lift", mon, False), ("vs_frozen_record_2026_12_17", cmp, True)): tracking.log_table(df, name, index=idx)
        print(f"logged to {uri}: rules {frozen.rules_sha()}, max |difference| vs the frozen record {cmp.filter(like='diff_').to_numpy().max():.2e}")
    return r
