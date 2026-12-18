"""Checks for the Layer 1 tables.   python -m src.l1.checks [--include-test-labels]
Each check prints PASS/FAIL with the number of mismatches. The test-fold LABELS are not read unless --include-test-labels is given."""
import argparse, sys
import numpy as np, pandas as pd
from . import asof, clean, features, population
from .config import ASOF, CC, CUTOFFS, DATA, DEBIT, DIRS, KEYS, LABELLED, TEST_CUTOFF
from .load import load_master

RESULTS = []
def report(name, bad, detail=""):
    RESULTS.append((name, int(bad), detail)); print(f"{'PASS' if bad == 0 else 'FAIL'}  {name}: {int(bad)} {detail}")


def _raw():
    """Independent re-implementation from the RAW files (does not call src.l1.clean or src.l1.population)."""
    P = pd.read_csv(DATA / "products_hist.csv")
    for c in ("start_date", "end_date"): P[c] = pd.to_datetime(P[c], format="%m/%d/%Y")
    P = P[~(P.end_date < P.start_date)].drop_duplicates(["client_id", "product_name", "start_date", "end_date"])
    return pd.read_csv(DATA / "clients.csv").set_index("client_id"), P, P[P.product_name.isin(CC)]


def check_clean():
    """One named check per decision in clean.DECISIONS ("clean:<id>"). Each recomputes the expectation from the RAW files without calling clean.py."""
    d = lambda s: pd.to_datetime(s, format="%m/%d/%Y")
    C = pd.read_csv(DATA / "clients.csv"); RP = pd.read_csv(DATA / "products_hist.csv"); RT = pd.read_csv(DATA / "transactions.csv"); RM = pd.read_csv(DATA / "merchants.csv")
    RP["start"], RP["end"] = d(RP.start_date), d(RP.end_date); RT["date"] = d(RT.transaction_date)
    CL, CP, CT, CM = (pd.read_csv(DIRS["clean"] / f"{n}_clean.csv") for n in ("clients", "products", "transactions", "merchants"))
    for c in ("start", "end"): CP[c] = pd.to_datetime(CP[c])
    CT["date"] = pd.to_datetime(CT.date)
    raw_end = RP.set_index("product_id").end; raw_start = RP.set_index("product_id").start
    pk = ["client_id", "product_name", "start", "end"]; tk = ["client_id", "merchant_id", "product_id", "date", "amount"]

    # products
    bad = RP[RP.end < RP.start]; ok = RP[~(RP.end < RP.start)]; extra = ok.duplicated(pk).sum()
    report("clean:P1 end-before-start rows are gone", len(bad) - len(bad[~bad.product_id.isin(CP.product_id)]) + (CP.end < CP.start).sum(), f"{len(bad)} dropped")
    kept = ok[~ok.duplicated(pk)]
    report("clean:P2 exact duplicate bookings dropped, one copy kept", abs(len(CP) - len(kept)) + CP.duplicated(pk).sum() + (set(CP.product_id) != set(kept.product_id)), f"{extra} copies, {len(CP):,} rows")
    grp = kept.duplicated(["client_id", "product_name", "start"], keep=False); got = CP.set_index("product_id").same_start_other_end
    report("clean:P3 same-start-other-end rows kept and flagged", int((got.reindex(kept.product_id).values != grp.values).sum()), f"{int(grp.sum())} rows flagged, none dropped")
    got = CP.set_index("product_id"); k = kept.set_index("product_id")
    report("clean:P4 zero_length = start equals end", int((got.zero_length != (k.start == k.end).reindex(got.index)).sum()), f"{int(got.zero_length.sum())} rows")
    report("clean:P5 ends_after_asof = end on/after as-of; end dates untouched", int((got.ends_after_asof != (raw_end >= ASOF).reindex(got.index)).sum())
           + int((got.end.fillna(pd.Timestamp(0)) != raw_end.reindex(got.index).fillna(pd.Timestamp(0))).sum()), f"{int(got.ends_after_asof.sum())} rows")
    exp = RP.set_index("product_id").pipe(lambda x: x.product_category != x.product_name.map(clean.CATEGORY_OF)).reindex(got.index)
    report("clean:P6 category_mismatch flagged; status / product_category not carried", int((got.category_mismatch != exp).sum()) + sum(c in CP.columns for c in ("status", "product_category")), f"{int(got.category_mismatch.sum())} rows")
    na = CP[~CP.product_name.isin(CC)]; first = na.groupby("client_id").start.min(); fl = CP[CP.first_non_amex]
    report("clean:P7 first_non_amex = the client's earliest non-amex start (same-day ties both first)",
           int((fl.start != fl.client_id.map(first)).sum()) + len(set(first.index) - set(fl.client_id)) + int(fl.product_name.isin(CC).sum()), f"{len(fl):,} flagged rows")
    report("clean:P8 no_products = clients absent from the raw products file", int((CL.set_index("client_id").no_products != ~C.set_index("client_id").index.isin(RP.client_id)).sum()), f"{int(CL.no_products.sum())} clients")

    # transactions
    n_dup = RT.duplicated(tk).sum(); loose = RT.drop(columns="transaction_id").duplicated().sum()
    report("clean:T1 exact duplicate dropped, rows = raw minus copies", abs(len(CT) - (len(RT) - n_dup)) + CT.duplicated(tk).sum() + abs(loose - n_dup), f"{n_dup} dropped; same count with the id column ignored")
    nm = RT.product_id.map(RP.set_index("product_id").product_name); ct = np.select([nm.isin(DEBIT), nm.isin(CC)], ["debit", "amex"], "non_card")
    exp = pd.Series(ct, index=RT.transaction_id).reindex(CT.transaction_id).values
    default = clean.load_transactions(); n_def = int(((nm.isin(DEBIT)) & (RT.date < ASOF) & ~RT.duplicated(tk)).sum())
    report("clean:T2 every row has a card type = raw product mapping; default loader = debit rows before as-of", int((CT.card_type.values != exp).sum()) + CT.product_name.isna().sum() + abs(len(default) - n_def), f"debit {int((CT.card_type == 'debit').sum()):,}, amex {int((CT.card_type == 'amex').sum()):,}, non-card {int((CT.card_type == 'non_card').sum())}; loader {len(default):,}")
    report("clean:T3 is_after_asof = dated on/after the as-of date", int((CT.is_after_asof != (CT.date >= ASOF)).sum()) + int((default.date >= ASOF).sum()), f"{int(CT.is_after_asof.sum())} rows")
    exp = (CT.date - CT.product_id.map(raw_end)).dt.days; exp = exp.where(exp > 0)
    report("clean:T4 days_after_card_end = days past the card's end date", int((~((CT.days_after_card_end.values == exp.values) | (CT.days_after_card_end.isna().values & exp.isna().values))).sum()), f"{int(CT.days_after_card_end.notna().sum()):,} rows, max {int(CT.days_after_card_end.max())} days")
    report("clean:T5 is_refund = negative amount; raw amounts untouched", int((CT.is_refund != (CT.amount < 0)).sum()) + int((RT.set_index("transaction_id").amount.reindex(CT.transaction_id).values != CT.amount.values).sum()), f"{int(CT.is_refund.sum())} rows")
    report("clean:T6 is_tiny = absolute amount below 1 GEL", int((CT.is_tiny != (CT.amount.abs() < 1)).sum()), f"{int(CT.is_tiny.sum())} rows")
    obs = set(RT.date[RT.date < ASOF]); n_days = {t: sum(x in obs for x in pd.date_range(t - pd.Timedelta(days=60), t - pd.Timedelta(days=1))) for t in CUTOFFS if t - pd.Timedelta(days=60) >= RT.date.min()}
    report("clean:T7 every full 60-day window has the same number of observed days", len(set(n_days.values())) - 1, f"{sorted(set(n_days.values()))} days over {len(n_days)} cutoffs")
    bad = 0
    for t in (pd.Timestamp(x) for x in ("2025-09-01", "2025-11-01", "2025-12-01")):
        X = RT[(RT.date < t) & nm.isin(DEBIT) & (RT.amount > 0)].merge(RM, on="merchant_id"); want = X.groupby("merchant_category").amount.quantile(.99)
        caps = asof.category_caps(default, t); bad += int(not np.allclose(caps.sort_index(), want.sort_index()))
        bad += int(not asof.category_caps(default[default.date < t], t).equals(caps))                                  # same cap if every later row is removed
        W = default[(default.date < t) & (default.amount > 0)]; a = asof.cap_amounts(W, caps); bad += int((a > W.merchant_category.map(caps) + 1e-9).sum()) + int((a[W.amount <= W.merchant_category.map(caps)] != W.amount[W.amount <= W.merchant_category.map(caps)]).sum())
    report("clean:T8 category caps = independent p99 of earlier rows; no later row changes them; capped <= cap", bad, "3 cutoffs")

    # clients
    t0 = asof.tenure_at(C, ASOF); t1 = asof.tenure_at(C, "2025-12-01")
    report("clean:C1 tenure_at(as-of) = tenure_months; one month earlier is one month less", int((t0 != C.set_index("client_id").tenure_months).sum()) + int(not np.allclose(t0 - t1, 31 / 30.4375)), "")
    c2 = CL.set_index("client_id"); a, b = (c2.tenure_months / 12 > c2.age - 18), (c2.tenure_months / 12 > c2.age)
    report("clean:C2 tenure_gt_adult_life / tenure_gt_age equal their definitions", int((c2.tenure_gt_adult_life != a).sum() + (c2.tenure_gt_age != b).sum()), f"{int(a.sum()):,} and {int(b.sum())} clients")
    held = RP[RP.product_name.eq("premium_subscription") & RP.end.isna()].client_id
    report("clean:C3 client_tier equals the rebuilt premium at the as-of date; tier not used as a feature", int(((C.client_tier == "premium") != C.client_id.isin(held)).sum()) + int("client_tier" in pd.read_csv(DIRS["features"] / "profile.csv", nrows=1).columns), f"{int((C.client_tier == 'premium').sum()):,} premium")
    cat = pd.read_csv(DIRS["features"] / "_catalog.csv").set_index("column")
    report("clean:C4 age, city, income, risk are labelled as snapshots in the catalogue", sum("snapshot" not in str(cat.loc[x, "note"]) for x in ("age", "city", "income_monthly", "risk_category")), "")
    dd = RT[(RT.date < ASOF) & nm.isin(DEBIT) & (RT.amount > 0) & ~RT.duplicated(tk)]; months = ((dd.date.max() - dd.date.min()).days + 1) / 30.4375
    sp = (dd.groupby("client_id").amount.sum() / months).reindex(C.client_id).fillna(0).values > 10 * C.income_monthly.values
    report("clean:C5 no_transactions and spend_gt_10x_income equal their definitions", int((c2.no_transactions != ~C.set_index("client_id").index.isin(RT.client_id)).sum()) + int((c2.spend_gt_10x_income.values != sp).sum()), f"{int(CL.no_transactions.sum()):,} and {int(CL.spend_gt_10x_income.sum())} clients")
    report("clean:M1 merchants unique, complete, every transaction has one", int(RM.merchant_id.duplicated().sum() + RM.isna().sum().sum() + (~RT.merchant_id.isin(RM.merchant_id)).sum() + (len(CM) != len(RM))), f"{len(RM)} merchants, {RM.merchant_category.nunique()} categories")
    wf = pd.read_csv(DIRS["clean"] / "_row_waterfall.csv"); last = wf.groupby("table").rows_remaining.last()
    report("clean:waterfall last step of each table equals the file's row count", sum(int(last[n] != len(x)) for n, x in (("products", CP), ("transactions", CT), ("clients", CL), ("merchants", CM))), "")


def check_decisions_covered():
    names = [r[0] for r in RESULTS]; missing = [x["id"] for x in clean.DECISIONS if not any(n.startswith(f"clean:{x['id']} ") for n in names)]
    report("every decision in clean.DECISIONS has a check", len(missing), str(missing) if missing else f"{len(clean.DECISIONS)} decisions")


def check_keys():
    for name, path in [("spine", DIRS["spine"] / "spine.csv"), ("label_next_month", DIRS["labels"] / "label_next_month.csv")] + \
                      [(b, DIRS["features"] / f"{b}.csv") for b in features.BLOCKS]:
        d = pd.read_csv(path, usecols=KEYS); report(f"key unique: {name}", d.duplicated(KEYS).sum(), f"of {len(d):,} rows")
    sp = pd.read_csv(DIRS["spine"] / "spine.csv", usecols=KEYS)
    report("spine has 10,000 rows per cutoff, 25 cutoffs", (sp.groupby("cutoff_date").size() != 10000).sum() + (sp.cutoff_date.nunique() != 25))


def check_population():
    C, P, A = _raw(); sp = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"]); bad = 0
    for t in CUTOFFS:
        holds = set(A[(A.start_date < t) & (A.end_date.isna() | (A.end_date >= t))].client_id)
        closed = set(A[(A.start_date < t) & (A.end_date < t)].client_id) - holds
        ten = C.tenure_months - (ASOF - t).days / 30.4375
        client = set(ten.index[ten > 0]) | set(P[P.start_date < t].client_id)
        mine = pd.Series("candidate", index=C.index); mine[~mine.index.isin(client)] = "not_yet_client"
        mine[mine.index.isin(closed) & (mine == "candidate")] = "lapsed_amex"; mine[mine.index.isin(holds)] = "holds_amex"
        got = sp[sp.cutoff_date == t].set_index("client_id").status
        bad += int((mine != got.reindex(mine.index)).sum())
    report("population = independent recompute from raw files (25 cutoffs)", bad, f"clients x {len(CUTOFFS)} cutoffs")


def check_labels(include_test):
    C, P, A = _raw(); cuts = LABELLED + ([TEST_CUTOFF] if include_test else []); bad = 0
    lab = pd.concat([pd.read_csv(DIRS["labels"] / "label_next_month.csv", parse_dates=["cutoff_date"])] +
                    ([pd.read_csv(DIRS["labels"] / "label_next_month_TEST.csv", parse_dates=["cutoff_date"])] if include_test else []))
    for t in cuts:
        o = A[(A.start_date >= t) & (A.start_date < t + pd.offsets.MonthBegin(1))].set_index("client_id").product_name
        got = lab[lab.cutoff_date == t].set_index("client_id").target
        bad += int((o.reindex(got.index).fillna("none") != got).sum())
    report("label = independent recompute from raw amex starts", bad, f"{len(cuts)} cutoffs" + ("" if include_test else " (test-fold labels not read)"))


def check_leakage():
    ctx = population.load_context(); bad = 0; n = 0
    for name, m in features.BLOCKS.items():
        for t in (pd.Timestamp(x) for x in ("2024-06-01", "2025-09-01", "2025-11-01", "2026-01-01")):
            if not m.available(t, ctx): continue
            a = m.build_one(t, ctx); b = m.build_one(t, population.truncate(ctx, t)); n += 1
            try: pd.testing.assert_frame_equal(a, b, check_dtype=False)
            except AssertionError: bad += 1; print("      leak in", name, t.date())
    report("leakage: blocks rebuilt from inputs truncated before the cutoff are identical", bad, f"of {n} block x cutoff tests")


def check_catalog():
    cat = pd.read_csv(DIRS["features"] / "_catalog.csv"); bad = 0
    for b in features.BLOCKS:
        cols = set(pd.read_csv(DIRS["features"] / f"{b}.csv", nrows=1).columns) - set(KEYS); bad += len(cols ^ set(cat[cat.block == b].column))
    report("catalog lists exactly the columns of every block", bad)


def check_guards():
    try: load_master(roles=["test"]); bad = 1
    except PermissionError: bad = 0
    report("loader refuses the test fold without allow_test=True", bad)


def check_inmonth():
    """In-month joiner events: the saved table equals an independent rebuild from the raw files, and no row inside the test month's label window carries a label."""
    from . import inmonth
    bad, detail = inmonth.independent_check(7); report("in-month joiner events (k=7) = independent recompute from raw files", bad, str(detail))
    d = pd.read_csv(DIRS["features"].parent / "inmonth" / "joiner_events.csv", usecols=["label_complete", "target", "role"])
    report("in-month: no label and no explore/validate role where the label window reaches the test month", ((~d.label_complete) & (d.target.notna() | d.role.isin(["explore", "validate"]))).sum(), "")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--include-test-labels", action="store_true"); a = ap.parse_args(argv)
    check_clean(); check_keys(); check_population(); check_labels(a.include_test_labels); check_leakage(); check_catalog(); check_guards(); check_inmonth(); check_decisions_covered()
    failed = [r for r in RESULTS if r[1]]; print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed"); sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
