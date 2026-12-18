"""Drift refresh of the catalogue (criteria fixed before the first run; results in EDA/L1_Catalogue.ipynb section 11).

    .venv/bin/python -m src.l1.rules.catalogue_drift

Part 1, rolling rebuild: for each origin month H in 2025-07..2025-11 the build (directions, segments, admission, independence) is repeated on the 12 cutoffs before H
(oldest 8 = explore, newest 4 = validate); the segments are then formed on the cutoffs of month H alone and measured against that month's base rate.
Part 2, lift over time: lift of every segment of the frozen catalogue in four calendar blocks.
Frame B only. Nothing here opens the test month."""
import numpy as np, pandas as pd
from . import catalogue as C
from .catalogue_cv import meta_frame, pool_frame, segment_sets

OUTD = C.OUTD / "drift"
ORIGINS = ["2025-07-01", "2025-08-01", "2025-09-01", "2025-10-01", "2025-11-01"]
TRAIN_MONTHS, EXPLORE_MONTHS = 12, 8
BLOCKS = {"2024-01..06": ("2024-01-01", "2024-06-01"), "2024-07..12": ("2024-07-01", "2024-12-01"), "2025-01..06": ("2025-01-01", "2025-06-01"), "2025-07..11": ("2025-07-01", "2025-11-01")}
LATEST, EARLIER = "2025-07..11", ["2024-01..06", "2024-07..12", "2025-01..06"]


def key_name(rid, k): return f"{rid}@{k}" if k else rid


def pooled(boot, pos, exp):
    """Observed openers over expected openers (each month at its own base rate), with a client-bootstrap interval from per-client sums."""
    d = (boot.counts @ pos) / (boot.counts @ exp)
    return dict(lift=pos.sum() / exp.sum() if exp.sum() else np.nan, low=np.percentile(d, 2.5), high=np.percentile(d, 97.5), openers=int(round(pos.sum())), draws=d)


def run(B=500):
    OUTD.mkdir(parents=True, exist_ok=True)
    C.LAZY_PAIRS = True                                                     # intervals only for pairs that can be dependent (same decisions, see the plan)
    meta = meta_frame(); pool = pool_frame("B"); pool["cutoff_date"] = pd.to_datetime(pool.cutoff_date)
    jit = np.random.default_rng(C.SEED).random(len(pool)); y = pool.y.to_numpy(float); month = pool.cutoff_date
    boot = C.Boot(pool.client_id, pool.y, B); codes = boot.codes; NC = boot.C
    months = sorted(month.unique()); base_row = pool.groupby("cutoff_date").y.transform("mean").to_numpy()
    time_cat = pd.read_csv(C.OUTD / "segment_catalogue.csv"); time_cat = time_cat[time_cat.frame == "B"]
    frozen_dir = pd.read_csv(C.REPORTS / "11_l1_rule_table.csv").set_index("rule_id").direction
    mem = pd.read_csv(C.OUTD / "membership_B.csv.gz")
    assert (mem.client_id.to_numpy() == pool.client_id.to_numpy()).all() and (pd.to_datetime(mem.cutoff_date).to_numpy() == month.to_numpy()).all(), "membership rows do not match the pool"

    vec = {}                                                                # (rid, k) -> [per-client openers, per-client expected], all five held-out months
    kept_pos, kept_exp = np.zeros(NC), np.zeros(NC)
    cats, tests, dirs_rows = [], [], []
    for H in ORIGINS:
        H = pd.Timestamp(H); i = months.index(H); win = months[i - TRAIN_MONTHS:i]; ex_m, va_m = win[:EXPLORE_MONTHS], win[EXPLORE_MONTHS:]
        assert max(win) < H
        ex_i = np.flatnonzero(month.isin(ex_m).to_numpy()); tr = np.flatnonzero(month.isin(win).to_numpy()); te = np.flatnonzero((month == H).to_numpy())
        is_val = month.iloc[tr].isin(va_m).to_numpy(); train = pool.iloc[tr].reset_index(drop=True)
        dirs = {}
        for r in C.RULES:
            if r["kind"] == "ranking" and r["frame"] != "C":
                dirs[r["rule_id"]] = C.fit_direction(pool.iloc[ex_i].reset_index(drop=True), r, jit[ex_i])[0]
                dirs_rows.append(dict(origin=H, rule_id=r["rule_id"], direction=dirs[r["rule_id"]], frozen_direction=int(frozen_dir[r["rule_id"]]), flipped=dirs[r["rule_id"]] != int(frozen_dir[r["rule_id"]])))
        st = segment_sets(pool, jit, dirs, "B", tr); st_te = segment_sets(pool, jit, dirs, "B", te)
        b_ex, b_va = C.Boot(train.client_id[~is_val], train.y[~is_val], B), C.Boot(train.client_id[is_val], train.y[is_val], B)
        rows, sets = [], {}
        for (rid, k), s in st.items():
            r = meta.set_index("rule_id").loc[rid]
            for fold, m, bt in (("explore", ~is_val, b_ex), ("validate", is_val, b_va)):
                rows.append(dict(frame="B", group=r.group, rule_id=rid, kind=r.kind, k=k, fold=fold, direction=dirs.get(rid, 0), **bt.lift(s[m])))
            sets[("B", rid, k)] = s
        cat, _, _ = C.admit_and_check({"B": dict(va=train[is_val], boot_va=b_va, is_val=is_val)}, pd.DataFrame(rows), sets, meta)
        cat["origin"] = H; cats.append(cat)
        status = cat.set_index(["rule_id", "k"]).status; base_h = y[te].mean()
        for (rid, k), s in st_te.items():
            pos_c = np.bincount(codes[te], weights=y[te] * s, minlength=NC); exp_c = np.bincount(codes[te], weights=s * base_h, minlength=NC)
            v = vec.setdefault((rid, k), [np.zeros(NC), np.zeros(NC)]); v[0] += pos_c; v[1] += exp_c
            n, pos = int(s.sum()), float((y[te] * s).sum()); st_ = status.get((rid, k), "n/a")
            tests.append(dict(origin=H, rule_id=rid, k=k, status=st_, test_rows=n, test_pos=int(pos), test_base=base_h, test_lift=(pos / n) / base_h if n and base_h else np.nan))
            if st_ == "kept": kept_pos += pos_c; kept_exp += exp_c
        print(f"origin {H:%Y-%m}: kept {int((cat.status == 'kept').sum())}, explained {int((cat.status == 'dependent').sum())}, flips {sum(d['flipped'] for d in dirs_rows if d['origin'] == H)}", flush=True)
    cat = pd.concat(cats, ignore_index=True); tests = pd.DataFrame(tests); dirs_df = pd.DataFrame(dirs_rows)
    cat.to_csv(OUTD / "origin_catalogue.csv", index=False); tests.to_csv(OUTD / "origin_test.csv", index=False); dirs_df.to_csv(OUTD / "directions.csv", index=False)

    # ---- per segment: kept counts, pooled refreshed lift, lift over time ----
    ORDER = [r["rule_id"] for r in C.RULES]
    keys = set(map(tuple, time_cat[time_cat.status.isin(["kept", "dependent"])][["rule_id", "k"]].to_numpy()))
    kc = cat[cat.status == "kept"].groupby(["rule_id", "k"]).origin.nunique(); keys |= {tuple(i) for i, n in kc.items() if n >= 4}
    out = []
    for (rid, k) in sorted(keys, key=lambda t: (ORDER.index(t[0]), t[1])):
        c = cat[(cat.rule_id == rid) & (cat.k == k)]; kept_n = int((c.status == "kept").sum()); expl_n = int((c.status == "dependent").sum()); adm_n = kept_n + expl_n
        ts = time_cat[(time_cat.rule_id == rid) & (time_cat.k == k)]; time_status = ts.status.iloc[0] if len(ts) else "not in time build"
        p = pooled(boot, *vec[(rid, k)]) if (rid, k) in vec else None
        flips = int(dirs_df[(dirs_df.rule_id == rid) & dirs_df.flipped].origin.nunique()) if rid in set(dirs_df.rule_id) else 0
        s = mem[key_name(rid, k)].to_numpy(float) if key_name(rid, k) in mem.columns else None
        blk = {}
        if s is not None:
            for name, (a, b) in BLOCKS.items():
                m = ((month >= a) & (month <= b)).to_numpy()
                blk[name] = pooled(boot, np.bincount(codes[m], weights=y[m] * s[m], minlength=NC), np.bincount(codes[m], weights=s[m] * base_row[m], minlength=NC))
            em = np.isin(month.dt.strftime("%Y-%m").to_numpy(), [str(x)[:7] for x in months if x < pd.Timestamp("2025-07-01")])
            early = pooled(boot, np.bincount(codes[em], weights=y[em] * s[em], minlength=NC), np.bincount(codes[em], weights=s[em] * base_row[em], minlength=NC))
            diff = blk[LATEST]["draws"] - early["draws"]; dl, dh = np.percentile(diff, 2.5), np.percentile(diff, 97.5); dpt = blk[LATEST]["lift"] - early["lift"]
            drift = "DRIFTS UP" if dl > 0 else ("DRIFTS DOWN" if dh < 0 else "NO DETECTABLE DRIFT")
        else: early, dpt, dl, dh, drift = dict(lift=np.nan), np.nan, np.nan, np.nan, ""
        if time_status == "kept":
            verdict = ("REFRESH STABLE" if kept_n >= 4 else "REFRESH UNSTABLE") if (p and p["low"] > 1) else "REFRESH NOT CONFIRMED"
        else: verdict = "LEAD" if kept_n >= 4 else "STAYS OUT"
        out.append(dict(rule_id=rid, k=k, time_status=time_status, origins_admitted=adm_n, origins_kept=kept_n, origins_explained=expl_n, direction_flips=flips,
                        heldout_openers=(p["openers"] if p else np.nan), heldout_lift=(p["lift"] if p else np.nan), heldout_low=(p["low"] if p else np.nan), heldout_high=(p["high"] if p else np.nan),
                        **{f"lift_{n}": blk[n]["lift"] if n in blk else np.nan for n in BLOCKS}, lift_before_2025_07=early["lift"], change_latest_vs_earlier=dpt, change_low=dl, change_high=dh, drift=drift, verdict=verdict))
    seg = pd.DataFrame(out); seg.to_csv(OUTD / "segment_drift.csv", index=False)

    # ---- build level and verdict rule ----
    kt = tests[tests.status == "kept"]; bp = pooled(boot, kept_pos, kept_exp)
    summ = pd.DataFrame([dict(pairs=len(kt), share_pairs_lift_gt1=(kt.test_lift > 1).mean(), pooled_heldout_lift=bp["lift"], low=bp["low"], high=bp["high"], median_pair_lift=kt.test_lift.median())])
    summ.to_csv(OUTD / "build_summary.csv", index=False)
    cat_seg = seg[seg.time_status == "kept"]; n = len(cat_seg)
    share_stable = (cat_seg.verdict == "REFRESH STABLE").mean(); share_down = (cat_seg.drift == "DRIFTS DOWN").mean()
    verdict = "DRIFT-ROBUST" if share_stable >= 0.8 and share_down <= 0.1 else "REBUILD ON A ROLLING WINDOW BEFORE LAYER 3"
    print(seg.verdict.value_counts().to_string()); print(cat_seg.drift.value_counts().to_string()); print(summ.to_string(index=False))
    print(f"catalogue segments {n}: stable {share_stable:.0%}, drift down {share_down:.0%} -> {verdict}")
    return seg, summ


if __name__ == "__main__":
    run()
