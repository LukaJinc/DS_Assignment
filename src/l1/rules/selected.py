"""The segments chosen for testing (user decision, 2026-12-17): premium subscription, months as a client (top 10%), monthly income (top 10%) plus one lifecycle and one
loans-and-closures segment. Premium, months as a client and income were named by the user; the other two follow the pick rule fixed before looking:
among the kept frame-B segments of the group at the 10% size whose validate interval low is at least 1.5, take the highest EXPLORE lift (REFRESH STABLE preferred if any is).

    .venv/bin/python -m src.l1.rules.selected

Nothing here fits anything new and nothing opens the test month; it reads the frozen catalogue outputs."""
import numpy as np, pandas as pd
from . import catalogue as C
from .catalogue_cv import pool_frame

OUTD = C.OUTD / "selected"
NAMED = {"Profile": ["P4", "P1@10"], "Newness": ["N1@10"]}
CUT = 1.5


def sid(rid, k): return f"{rid}@{k}" if k else rid


def choose(cat, drift):
    kept = cat[(cat.status == "kept") & (cat.frame == "B") & (cat.k.isin([0, 10]))].copy(); kept["seg"] = [sid(r, k) for r, k in zip(kept.rule_id, kept.k)]
    kept = kept.merge(drift[["seg", "verdict"]], on="seg", how="left")
    picks = [(g, s, "named by the user") for g, ss in NAMED.items() for s in ss]
    for g in ("Lifecycle", "Loans and closures"):
        d = kept[(kept.group == g) & (kept.validate_low >= CUT)]
        stable = d[d.verdict == "REFRESH STABLE"]; pool = stable if len(stable) else d
        best = pool.sort_values("explore_lift", ascending=False).iloc[0]
        picks.append((g, best.seg, "pick rule: highest explore lift" + ("" if len(stable) else " (no REFRESH STABLE candidate in the group)")))
    return picks, kept


def run(B=500):
    OUTD.mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(C.OUTD / "segment_catalogue.csv"); drift = pd.read_csv(C.OUTD / "drift/segment_drift.csv"); drift["seg"] = [sid(r, k) for r, k in zip(drift.rule_id, drift.k)]
    rules = pd.read_csv(C.REPORTS / "11_l1_rule_table.csv").drop_duplicates("rule_id").set_index("rule_id")
    picks, kept = choose(cat, drift); kept = kept.set_index("seg")
    mem = pd.read_csv(C.OUTD / "membership_B.csv.gz"); p = pool_frame("B"); month = pd.to_datetime(p.cutoff_date)
    assert (mem.client_id.to_numpy() == p.client_id.to_numpy()).all()
    va = (month >= "2025-07-01").to_numpy(); y = p.y.to_numpy(float)[va]; bt = C.Boot(p.client_id[va], pd.Series(y), B)
    ids = [s for _, s, _ in picks]; S = {s: mem[s].to_numpy()[va] > 0 for s in ids}; Sf = {s: S[s].astype(float) for s in ids}
    dm = drift.set_index("seg"); rows = []
    for g, s, why in picks:
        r = kept.loc[s]; rid = r.rule_id; ru = rules.loc[rid]; others = np.any([S[o] for o in ids if o != s], axis=0).astype(float)
        out = bt.lift(Sf[s] * (1 - others)); out_n = int((S[s] & (others == 0)).sum())
        rows.append(dict(segment=s, group=g, label=ru.label, kind=ru.kind, direction=ru.direction_text if isinstance(ru.direction_text, str) else "", size_k=int(r.k), how_chosen=why,
                         validate_rows=int(r.validate_rows), validate_openers=int(r.validate_pos), explore_lift=r.explore_lift, validate_lift=r.validate_lift, validate_low=r.validate_low, validate_high=r.validate_high,
                         cv_lift=r.cv_lift, refresh_verdict=dm.loc[s, "verdict"], refresh_kept_origins=int(dm.loc[s, "origins_kept"]), drift=dm.loc[s, "drift"],
                         lift_2024_01_to_2025_06=dm.loc[s, "lift_before_2025_07"], lift_2025_07_to_11=dm.loc[s, "lift_2025-07..11"],
                         rows_outside_others=out_n, openers_outside_others=out["positives"], lift_outside_others=out["lift"], low_outside_others=out["lift_low"]))
    sel = pd.DataFrame(rows); sel.to_csv(OUTD / "selected_segments.csv", index=False); sel.to_csv(C.REPORTS / "14_selected_segments.csv", index=False)
    share = pd.DataFrame([[(S[a] & S[b]).sum() / S[a].sum() if a != b else np.nan for b in ids] for a in ids], index=ids, columns=ids)
    jac = pd.DataFrame([[(S[a] & S[b]).sum() / (S[a] | S[b]).sum() if a != b else np.nan for b in ids] for a in ids], index=ids, columns=ids)
    chance = pd.Series({b: S[b].mean() for b in ids}, name="share_of_all_rows")
    share.to_csv(OUTD / "overlap_share.csv"); jac.to_csv(OUTD / "overlap_jaccard.csv"); chance.to_csv(OUTD / "chance_share.csv")
    union = np.any([S[s] for s in ids], axis=0); yb = y > 0
    reach = pd.DataFrame([dict(segments=len(ids), union_rows=int(union.sum()), union_share_of_rows=union.mean(), union_openers=int((union & yb).sum()), share_of_openers=(union & yb).sum() / yb.sum(), validate_rows=len(y), validate_openers=int(yb.sum()))])
    reach.to_csv(OUTD / "reach.csv", index=False)
    print(sel[["segment", "group", "how_chosen", "validate_rows", "validate_openers", "explore_lift", "validate_lift", "validate_low", "refresh_verdict", "rows_outside_others", "lift_outside_others", "low_outside_others"]].round(2).to_string(index=False))
    print(share.round(2).to_string()); print(reach.round(3).to_string(index=False))
    return sel, share, reach


if __name__ == "__main__":
    run()
