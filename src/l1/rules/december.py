"""December test of the five chosen segments (plan fixed before the test month was opened; results in EDA/L1_Catalogue.ipynb section 12).

    .venv/bin/python -m src.l1.rules.december --check     # no December: the formation code must reproduce the saved validate-month membership exactly
    .venv/bin/python -m src.l1.rules.december --open      # opens the 2025-12-01 cutoff ONCE; writes a guard file and refuses to run again

This is the only module that passes allow_test=True. Nothing is fitted: rankings use the directions saved in reports/l1_rules/11_l1_rule_table.csv."""
import argparse, json, datetime, sys
import numpy as np, pandas as pd
from ..config import CC, OUT
from ..load import load_master
from . import catalogue as C
from .catalogue_cv import pool_frame, segment_sets
from .catalogue import CFG

IDS = ["P4", "P1@10", "N1@10", "L3@10", "C2@10"]
OUTD = OUT / "december"; GUARD = OUTD / "opened.json"
SEL = C.OUTD / "selected"


def sid(rid, k): return f"{rid}@{k}" if k else rid


def directions():
    rt = pd.read_csv(C.REPORTS / "11_l1_rule_table.csv").drop_duplicates("rule_id").set_index("rule_id")
    return {rid.split("@")[0]: int(rt.direction[rid.split("@")[0]]) for rid in IDS if rt.kind[rid.split("@")[0]] == "ranking"}


def form(df, jit):
    """Membership of the five segments on a frame (top 10% of every cutoff in it for rankings; the fact for the group)."""
    st = segment_sets(df, jit, directions(), "B", np.arange(len(df)))
    return {s: np.asarray(st[(s.split("@")[0], int(s.split("@")[1]) if "@" in s else 0)], bool) for s in IDS}


def overlap(S, y, client, ids=IDS):
    bt = C.Boot(client, pd.Series(y), 500); share = pd.DataFrame([[(S[a] & S[b]).sum() / max(S[a].sum(), 1) if a != b else np.nan for b in ids] for a in ids], index=ids, columns=ids)
    jac = pd.DataFrame([[(S[a] & S[b]).sum() / max((S[a] | S[b]).sum(), 1) if a != b else np.nan for b in ids] for a in ids], index=ids, columns=ids)
    chance = pd.Series({b: S[b].mean() for b in ids}, name="share_of_all_rows"); union = np.any([S[s] for s in ids], axis=0); yb = y > 0
    reach = dict(union_rows=int(union.sum()), union_share_of_rows=union.mean(), union_openers=int((union & yb).sum()), openers=int(yb.sum()), share_of_openers=(union & yb).sum() / max(yb.sum(), 1))
    out, pairs = [], []
    for a in ids:
        others = np.any([S[o] for o in ids if o != a], axis=0).astype(float); r = bt.lift(S[a].astype(float) * (1 - others))
        out.append(dict(segment=a, members=int(S[a].sum()), rows_outside_others=int((S[a] & (others == 0)).sum()), openers_outside_others=r["positives"], lift_outside_others=r["lift"], low_outside_others=r["lift_low"]))
        for b in ids:
            if a == b: continue
            A, Bb = S[a].astype(float), S[b].astype(float); sh = (S[a] & S[b]).sum() / max(S[a].sum(), 1)
            m = bt.lift(A * (1 - Bb), ref=(1 - A) * (1 - Bb)); mi = bt.lift(A * Bb, ref=Bb * (1 - A)); la = bt.lift(A)["lift"]; n_out = int((S[a] & ~S[b]).sum())
            adds_out = not (n_out < C.MIN_WITHOUT or (not (m["lift_low"] > 1) and (m["lift"] - 1) < 0.5 * (la - 1))); adds_in = bool(mi["lift_low"] > 1)
            pairs.append(dict(A=a, B=b, share_A_in_B=sh, rows_A_without_B=n_out, lift_A=la, lift_A_without_B=m["lift"], low_A_without_B=m["lift_low"], lift_A_inside_B=mi["lift"], low_A_inside_B=mi["lift_low"], dependent=bool(sh > C.SHARE_IN and not adds_out and not adds_in)))
    return share, jac, chance, reach, pd.DataFrame(out), pd.DataFrame(pairs), bt


def check():
    pool = pool_frame("B"); jit = np.random.default_rng(C.SEED).random(len(pool)); S = form(pool, jit)
    mem = pd.read_csv(C.OUTD / "membership_B.csv.gz"); assert (mem.client_id.to_numpy() == pool.client_id.to_numpy()).all()
    bad = {s: int((S[s] != (mem[s].to_numpy() > 0)).sum()) for s in IDS}
    print("formation code vs saved membership, mismatching rows per segment:", bad); assert sum(bad.values()) == 0, "formation code does not reproduce the saved membership: December stays closed"
    print("OK: December may be opened")


def open_december():
    if GUARD.exists(): sys.exit(f"December was already opened ({GUARD.read_text().strip()[:120]}); it is run once.")
    check()
    cfg = CFG["B"]; blocks = list(dict.fromkeys(["profile", *cfg["blocks"]]))
    dec = load_master(blocks=blocks, scheme=cfg["scheme"], roles=["test"], segments=["recent_joiner_90d"], allow_test=True)         # the only opening of the test fold
    dec["y"] = dec.target.isin(CC).astype(int); y = dec.y.to_numpy(float); assert (pd.to_datetime(dec.cutoff_date) == "2025-12-01").all()
    jit = np.random.default_rng(C.SEED).random(len(dec)); S = form(dec, jit)
    share, jac, chance, reach, outside, pairs, bt = overlap(S, y, dec.client_id)
    sel = pd.read_csv(SEL / "selected_segments.csv").set_index("segment"); mon = pd.read_csv(SEL / "monthly_lift.csv"); mon = mon[mon.role == "validate"]
    rows = []
    for s in IDS:
        r = bt.lift(S[s].astype(float)); lo, hi = r["lift_low"], r["lift_high"]
        verdict = "DOES NOT HOLD" if not r["lift"] > 1 else ("HOLDS" if lo > 1 else "ABOVE 1, NOT DECIDABLE")
        mm = mon[mon.segment == s].lift
        rows.append(dict(segment=s, december_members=r["n_selected"], december_openers_in_segment=r["positives"], december_openers=int(y.sum()), december_candidates=len(dec), december_base_rate=r["base_rate"],
                         december_lift=r["lift"], december_low=lo, december_high=hi, verdict=verdict, validate_lift=sel.loc[s, "validate_lift"], validate_low=sel.loc[s, "validate_low"], validate_months_min=mm.min(), validate_months_max=mm.max()))
    seg = pd.DataFrame(rows)
    # the same overlap analysis on the validate months, for comparison
    pool = pool_frame("B"); va = (pd.to_datetime(pool.cutoff_date) >= "2025-07-01").to_numpy(); jv = np.random.default_rng(C.SEED).random(len(pool)); Sv_all = form(pool, jv); Sv = {s: Sv_all[s][va] for s in IDS}
    vshare, vjac, vchance, vreach, voutside, vpairs, _ = overlap(Sv, pool.y.to_numpy(float)[va], pool.client_id[va])
    OUTD.mkdir(parents=True, exist_ok=True)
    seg.to_csv(OUTD / "december_segments.csv", index=False); share.to_csv(OUTD / "overlap_share_december.csv"); jac.to_csv(OUTD / "overlap_jaccard_december.csv"); chance.to_csv(OUTD / "chance_share_december.csv")
    pd.DataFrame([reach]).to_csv(OUTD / "reach_december.csv", index=False); outside.to_csv(OUTD / "outside_others_december.csv", index=False); pairs.to_csv(OUTD / "pairs_december.csv", index=False)
    vshare.to_csv(OUTD / "overlap_share_validate.csv"); pd.DataFrame([vreach]).to_csv(OUTD / "reach_validate.csv", index=False); voutside.to_csv(OUTD / "outside_others_validate.csv", index=False); vpairs.to_csv(OUTD / "pairs_validate.csv", index=False)
    GUARD.write_text(json.dumps(dict(opened=datetime.datetime.now().isoformat(timespec="seconds"), candidates=len(dec), openers=int(y.sum()), note="December test fold opened once by src/l1/rules/december.py --open")))
    pd.set_option("display.width", 250); print(seg.round(2).to_string(index=False)); print(share.round(2).to_string()); print(pd.DataFrame([reach]).round(3).to_string(index=False)); print(outside.round(2).to_string(index=False))
    print(pairs.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--check", action="store_true"); g.add_argument("--open", action="store_true"); a = ap.parse_args()
    check() if a.check else open_december()
