"""Cross-validation of the whole catalogue build (criteria fixed before the first run; results in EDA/L1_Catalogue.ipynb section 7).

    .venv/bin/python -m src.l1.rules.catalogue_cv

For each of the 5 client-grouped folds the build is repeated from scratch on the training clients only: directions of the rankings, segments, admission and
the independence check (the same `admit_and_check` as the time-based build). The segments are then formed on the held-out clients and their lift is measured
against the base rate of the pooled frame. Nothing here opens the test month."""
import numpy as np, pandas as pd
from . import base, data
from .catalogue import CFG
from . import catalogue as C

OUTD = C.OUTD / "cv"
FOLDS = [0, 1, 2, 3, 4]
KS = C.KS
ORDER = []


def meta_frame():
    return pd.DataFrame([{k: v for k, v in r.items() if k != "fn"} for r in C.RULES]).rename(columns={"column": "feature"})


def pool_frame(w):
    cfg = CFG[w]
    return pd.concat([data.explore_frame(cfg["blocks"], cfg["scheme"]), data.validate_frame(cfg["blocks"], cfg["scheme"])], ignore_index=True)


def segment_sets(pool, jit, dirs, frame, rows):
    """Boolean membership of every (rule, k) on the given rows of the pool (top k% per monthly cutoff inside those rows; groups as facts)."""
    d = pool.iloc[rows]; cut = d.cutoff_date.to_numpy(); out = {}
    for r in C.RULES:
        if frame == "B" and r["frame"] == "C": continue
        if r["kind"] == "ranking":
            if r["rule_id"] not in dirs: continue
            score = dirs[r["rule_id"]] * C.values(d, r)
            for k in KS: out[(r["rule_id"], k)] = C.crisp_topk(score, cut, k, jit[rows]) > 0
        else:
            out[(r["rule_id"], 0)] = np.nan_to_num(np.asarray(r["fn"](d), float)) > 0
    return out


def lift_rows(boot, sel, ref=None):
    return boot.lift(sel.astype(float), ref)


def run(B=500):
    OUTD.mkdir(parents=True, exist_ok=True)
    meta = meta_frame(); pools = {w: pool_frame(w) for w in "BC"}; jit = {w: np.random.default_rng(C.SEED).random(len(pools[w])) for w in pools}
    boot_pool = {w: C.Boot(pools[w].client_id, pools[w].y, B) for w in pools}
    ORDER.extend(r["rule_id"] for r in C.RULES) if not ORDER else None
    oof = {w: {} for w in pools}
    acc = {w: dict(pos=np.zeros(boot_pool[w].C), exp=np.zeros(boot_pool[w].C)) for w in pools}     # per-client sums over all kept (fold, segment) pairs                       # (rule, k) -> boolean vector over the pool, filled fold by fold with the held-out segments
    fold_cat, fold_test, fold_pairs = [], [], []
    for g in FOLDS:
        F, res_rows, sets, test_sets = {}, [], {}, {}
        dirs_B = None
        for w in "BC":
            pool = pools[w]; tr = np.flatnonzero((pool.cv_group != g).to_numpy()); te = np.flatnonzero((pool.cv_group == g).to_numpy())
            train = pool.iloc[tr].reset_index(drop=True)
            # directions: learned on the training clients of the rule's home frame (spending rules: C; all others: B, also used inside C)
            dirs = {}
            for r in C.RULES:
                if r["kind"] != "ranking": continue
                home = "C" if r["frame"] == "C" else "B"
                if home != w and not (w == "C" and home == "B"): continue
                if w == "C" and home == "B": dirs[r["rule_id"]] = dirs_B[r["rule_id"]]; continue
                dirs[r["rule_id"]] = C.fit_direction(train, r, jit[w][tr])[0]
            if w == "B": dirs_B = dirs
            st = segment_sets(pool, jit[w], dirs, w, tr); sets_te = segment_sets(pool, jit[w], dirs, w, te)
            bt = C.Boot(train.client_id, train.y, B)
            F[w] = dict(va=train, boot_va=bt, is_val=np.ones(len(train), bool))
            for (rid, k), s in st.items():
                m = bt.lift(s.astype(float)); kind = meta.set_index("rule_id").kind[rid]; grp = meta.set_index("rule_id").group[rid]
                for fold in ("explore", "validate"): res_rows.append(dict(frame=w, group=grp, rule_id=rid, kind=kind, k=k, fold=fold, direction=dirs.get(rid, 0), **m))
                sets[(w, rid, k)] = s
            test_sets[w] = (te, sets_te)
            for (rid, k), s in sets_te.items():
                v = oof[w].setdefault((rid, k), np.zeros(len(pool), bool)); v[te[s]] = True
        cat, pairs, _ = C.admit_and_check(F, pd.DataFrame(res_rows), sets, meta)
        cat["fold"] = g; pairs["fold"] = g; fold_cat.append(cat); fold_pairs.append(pairs)
        # held-out lift of every segment kept in this fold's build
        for w in "BC":
            te, sets_te = test_sets[w]; held = pools[w].iloc[te]; rate = held.y.mean()
            for _, r in cat[(cat.frame == w) & (cat.status == "kept")].iterrows():
                s = sets_te.get((r.rule_id, int(r.k)))
                if s is None: continue
                n, pos = int(s.sum()), int(held.y.to_numpy()[s].sum())
                codes = boot_pool[w].codes[te]; acc[w]["pos"] += np.bincount(codes, weights=held.y.to_numpy() * s, minlength=boot_pool[w].C)
                acc[w]["exp"] += np.bincount(codes, weights=s * rate, minlength=boot_pool[w].C)
                fold_test.append(dict(fold=g, frame=w, rule_id=r.rule_id, k=int(r.k), train_lift=r.validate_lift, train_low=r.validate_low, test_rows=n, test_pos=pos,
                                      test_rate=pos / n if n else np.nan, held_base_rate=rate, test_lift=(pos / n) / rate if n and rate else np.nan))
        print(f"fold {g}: kept " + ", ".join(f"{w}={int(((cat.frame == w) & (cat.status == 'kept')).sum())}" for w in "BC"), flush=True)
    fold_cat = pd.concat(fold_cat, ignore_index=True); fold_test = pd.DataFrame(fold_test); fold_pairs = pd.concat(fold_pairs, ignore_index=True)
    fold_cat.to_csv(OUTD / "fold_catalogue.csv", index=False); fold_test.to_csv(OUTD / "fold_test.csv", index=False); fold_pairs.to_csv(OUTD / "fold_pairs.csv", index=False)

    # pooled out-of-fold lift of every (rule, k) of every frame
    rows = []
    for w in "BC":
        for (rid, k), s in oof[w].items():
            m = boot_pool[w].lift(s.astype(float)); rows.append(dict(frame=w, rule_id=rid, k=k, oof_rows=m["n_selected"], oof_pos=m["positives"], oof_lift=m["lift"], oof_low=m["lift_low"], oof_high=m["lift_high"], pool_base_rate=m["base_rate"]))
    oofdf = pd.DataFrame(rows); oofdf.to_csv(OUTD / "oof_lift.csv", index=False)
    seg = verdicts(fold_cat, fold_test, oofdf); seg.to_csv(OUTD / "segment_cv.csv", index=False)
    summ = build_summary(fold_test, acc, boot_pool); summ.to_csv(OUTD / "build_summary.csv", index=False)
    print(seg.verdict.value_counts().to_string()); print(summ.to_string(index=False))
    return seg, summ


def verdicts(fold_cat, fold_test, oofdf):
    """Segment verdicts as fixed in the plan. One row per segment of the time-based catalogue (kept or explained) and per segment kept in at least 4 folds only in CV."""
    time_cat = pd.read_csv(C.OUTD / "segment_catalogue.csv"); time_cat = time_cat[time_cat.status.isin(["kept", "dependent"])]
    out = []
    keys = set(map(tuple, time_cat[["frame", "rule_id", "k"]].to_numpy()))
    fk = fold_cat[fold_cat.status == "kept"].groupby(["frame", "rule_id", "k"]).fold.nunique()
    keys |= {tuple(i) for i, n in fk.items() if n >= 4}
    for (w, rid, k) in sorted(keys, key=lambda t: (t[0], ORDER.index(t[1]), t[2])):
        fc = fold_cat[(fold_cat.frame == w) & (fold_cat.rule_id == rid) & (fold_cat.k == k)]
        kept_f = int((fc.status == "kept").sum()); expl_f = int((fc.status == "dependent").sum()); adm_f = kept_f + expl_f
        o = oofdf[(oofdf.frame == w) & (oofdf.rule_id == rid) & (oofdf.k == k)]
        o = o.iloc[0] if len(o) else None
        t = time_cat[(time_cat.frame == w) & (time_cat.rule_id == rid) & (time_cat.k == k)]
        time_status = t.status.iloc[0] if len(t) else "not in time build"
        if time_status == "dependent":
            need = int(np.ceil(0.8 * adm_f)) if adm_f else 99
            verdict = "EXPLANATION CONFIRMED" if adm_f >= 3 and expl_f >= need else "EXPLANATION NOT STABLE"
        else:
            if o is None or o.oof_pos < 10: verdict = "CANNOT BE DECIDED"
            elif o.oof_low > 1: verdict = "CONFIRMED" if kept_f >= 4 else "LIFT HOLDS, BUILD UNSTABLE"
            else: verdict = "NOT CONFIRMED"
            if time_status == "not in time build": verdict = "ONLY IN CV" if verdict in ("CONFIRMED", "LIFT HOLDS, BUILD UNSTABLE") else "ONLY IN CV, NOT CONFIRMED"
        out.append(dict(frame=w, rule_id=rid, k=k, time_status=time_status, folds_kept=kept_f, folds_explained=expl_f, oof_rows=(o.oof_rows if o is not None else np.nan),
                        oof_pos=(o.oof_pos if o is not None else np.nan), oof_lift=(o.oof_lift if o is not None else np.nan), oof_low=(o.oof_low if o is not None else np.nan),
                        oof_high=(o.oof_high if o is not None else np.nan), verdict=verdict))
    return pd.DataFrame(out)


def build_summary(fold_test, acc, boot_pool):
    """Build-level check: share of (fold, kept segment) pairs with held-out lift above 1, and the pooled held-out lift of all kept pairs
    (observed openers / openers expected at the held-out base rate) with a client bootstrap."""
    rows = []
    for w in "BC":
        d = fold_test[fold_test.frame == w]
        if not len(d): continue
        bp = boot_pool[w]; pos, exp = acc[w]["pos"], acc[w]["exp"]
        draws = (bp.counts @ pos) / (bp.counts @ exp)
        rows.append(dict(frame=w, pairs=len(d), share_pairs_lift_gt1=(d.test_lift > 1).mean(), pooled_heldout_lift=pos.sum() / exp.sum(),
                         low=np.percentile(draws, 2.5), high=np.percentile(draws, 97.5), median_pair_lift=d.test_lift.median(), min_pair_lift=d.test_lift.min()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
