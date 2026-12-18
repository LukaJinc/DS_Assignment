"""Stress tests of the Layer 2 findings: `python -m src.l2.stress` (about 1 minute; run build_all first). Each test asks one question that could overturn a
finding; results go to data/outputs/l2/stress/. Layer 2 stands alone, so nothing here uses Layer 1 labels or lists, and nothing changes the L2 tables.

T1 shift         does the 'share of spend on the amex' vary by client? (is there anything to personalise on?)
T2 calibration   does spend before the card predict the amex spend after it? moved or added spend?
T3 uplift        is the spend uplift robust to controls, outliers, cohorts?
T4 retention     does the premium effect survive opening year, income strata, card type, split halves?
T5 new clients   how much do the bracket and the exposure fix change the benefit label for clients who joined inside the window?
T6 platinum      does Platinum keep clients longer once premium is held fixed? is the points case more than 'premium'?
T7 offers        how much spend do the amex-only offers touch?
"""
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.config import ASOF, SEED
from . import card_choice, common, retention, uplift
from .config import OUT, WINDOW_START

S = OUT / "stress"; S.mkdir(exist_ok=True)
p = clean.load_products(); c = clean.load_clients().set_index("client_id"); P = common.load_purchases()
TAB = pd.read_csv(OUT / "l2_client_table.csv", index_col=0)
PRM = pd.read_csv(OUT / "points_parameters.csv").set_index("parameter").estimate


def t1_shift():
    am = p[p.is_amex & (p.start <= WINDOW_START) & (p.end.isna() | (p.end >= ASOF))].drop_duplicates("client_id").set_index("client_id")
    x = P[P.client_id.isin(am.index)].groupby(["client_id", "card_type"]).amount_c.sum().unstack(fill_value=0)
    x = x[(x.amex > 0) & (x.debit > 0)]; x["share"] = x.amex / (x.amex + x.debit); x["total"] = x.amex + x.debit
    x["premium"] = common.premium_at(x.index, pd.Timestamp("2025-10-01"), p).values; x["card"] = am.product_name.reindex(x.index).values
    rows = [dict(group="all", level="all", n=len(x), median_share=x.share.median(), q25=x.share.quantile(.25), q75=x.share.quantile(.75))]
    for g, k in (("premium", x.premium), ("card", x.card), ("spend_tercile", pd.qcut(x.total, 3, labels=["low", "mid", "high"]))):
        for lv, d in x.groupby(k): rows.append(dict(group=g, level=str(lv), n=len(d), median_share=d.share.median(), q25=d.share.quantile(.25), q75=d.share.quantile(.75)))
    return pd.DataFrame(rows)


def t2_calibration():
    rows = []
    for name, op in (("established (tenure>=12m)", common.openers(12)), ("all openers", common.openers())):
        a = op.start; pre30 = common.wsum(P, a, -90, 0) / 3; post_a = common.wsum(P, a, 0, 30, "amex"); post_d = common.wsum(P, a, 0, 30, "debit"); pred = PRM["shift"] * pre30
        ok = pre30 > 0
        rows.append(dict(group=name, n=len(op), n_with_pre_spend=int(ok.sum()), pre_30d_mean=pre30.mean(), post_amex_30d_mean=post_a.mean(), post_debit_30d_mean=post_d.mean(),
                         moved_reading_predicted_amex_30d=pred.mean(), added_reading_predicted_amex_30d=PRM["a"] * pre30.mean(),
                         realized_over_moved_prediction=post_a.sum() / pred.sum(), debit_post_over_pre=post_d.sum() / pre30.sum(), total_post_over_pre=(post_a.sum() + post_d.sum()) / pre30.sum(),
                         spearman_pred_vs_real=pred[ok].corr(post_a[ok], method="spearman"), within_factor2=((post_a[ok] / pred[ok]).between(0.5, 2)).mean()))
    return pd.DataFrame(rows)


def _ratio(O, C): return (O[1].sum() / O[-1].sum()) / (C[1].sum() / C[-1].sum())


def _boot(fn, O, C, draws=300):
    r = np.random.default_rng(SEED); v = [fn(O.iloc[r.integers(0, len(O), len(O))], C.iloc[r.integers(0, len(C), len(C))]) for _ in range(draws)]
    return fn(O, C), *common.boot_ci(np.array(v))


def t3_uplift():
    O, C, op = uplift.build(); rows = []
    def add(name, fn, O_=O, C_=C):
        v, lo, hi = _boot(fn, O_, C_); rows.append(dict(variant=name, n_openers=len(O_), uplift=v, ci_low=lo, ci_high=hi))
    add("base (random-anchor controls)", _ratio)
    cap = np.nanquantile(pd.concat([O[[-1, 1]].stack(), C[[-1, 1]].stack()]), 0.99)
    add("winsorised at pooled p99", _ratio, O.clip(upper=cap), C.clip(upper=cap))
    add("without the 5 openers with most post spend", _ratio, O.drop(O[1].nlargest(5).index), C)
    add("median of per-client log change (difference)", lambda O_, C_: np.exp(np.median(np.log((O_[1] + 1) / (O_[-1] + 1))) - np.median(np.log((C_[1] + 1) / (C_[-1] + 1)))))
    a = op.start.reindex(O.index)
    add("openers 2025-09-29..10-31 only", _ratio, O[a < pd.Timestamp("2025-11-01")], C)
    add("openers in November only", _ratio, O[a >= pd.Timestamp("2025-11-01")], C)
    return pd.DataFrame(rows)             # a 'matched on pre-card spend' variant was tried and dropped: it divided by tiny pre-spend and exploded (5.6 [2.6, 26.9])


def t4_retention():
    a = retention.cards(); a["year"] = a.start.dt.year; rows = []
    def add(tag, level, d):
        if len(d) >= 40: r = retention.summarise(d, draws=100); rows.append(dict(test=tag, level=level, **{k: r[k] for k in ("n_cards", "surv_90d", "surv_365d", "surv_365d_lo", "surv_365d_hi")}))
    for it in ("low", "mid", "high"):
        for pr in (0, 1): add("premium effect within income tercile", f"income {it} premium={pr}", a[(a.income_tercile == it) & (a.premium_open == pr)])
    for cd in ("amex_gold", "amex_platinum"):
        for pr in (0, 1): add("premium effect within card type", f"{cd} premium={pr}", a[(a.card == cd) & (a.premium_open == pr)])
    for h in (0, 1):
        half = a.sample(frac=.5, random_state=SEED) if h == 0 else a.drop(a.sample(frac=.5, random_state=SEED).index)
        for pr in (0, 1): add("split half", f"half {h} premium={pr}", half[half.premium_open == pr])
    return pd.DataFrame(rows)             # premium by opening year is a first-class output: retention_by_year.csv


def t5_new_clients():
    d = TAB[TAB.has_spend]; rows = []
    for v in (0.005, 0.01, 0.02):
        col = f"case_gold_v{v:g}"
        for grp, g in (("joined inside the window", d[d.short_history]), ("others", d[~d.short_history])):
            vc = g[col].value_counts(normalize=True)
            rows.append(dict(v_gel_per_point=v, group=grp, n=len(g), all_readings=vc.get("all", 0), some_readings=vc.get("some", 0), no_reading=vc.get("none", 0)))
    s = d[d.short_history]
    rows.append(dict(v_gel_per_point=np.nan, group="joined inside the window: median annual spend primary / alt", n=len(s), all_readings=s.annual_spend.median(), some_readings=s.annual_spend_alt.median(), no_reading=np.nan))
    return pd.DataFrame(rows)


def t6_platinum():
    d = TAB[TAB.has_spend & (TAB.premium == 1)]
    return card_choice.retention_within_premium(), pd.DataFrame([dict(
        premium_with_spend=len(d), points_case_all_readings_low_v=int((d["case_plat_over_gold_v0.005"] == "all").sum()),
        points_case_all_readings_mid_v=int((d["case_plat_over_gold_v0.01"] == "all").sum()),
        non_premium_with_spend=int((TAB.has_spend & (TAB.premium == 0)).sum()),
        points_case_all_readings_low_v_non_premium=int(((TAB["case_plat_over_gold_v0.005"] == "all") & (TAB.premium == 0)).sum()))])


def t7_offers():
    e = pd.read_csv(OUT / "offer_exposure.csv", index_col=0); e = e[e.spend_90d > 0]
    return pd.DataFrame([dict(card=k, with_spend=len(e), at_least_one_offer=(e[f"n_amex_offers_{k}"] > 0).mean(), offer_share_ge_5pct=(e[f"offer_spend_share_{k}"] >= .05).mean(),
                              offer_share_ge_10pct=(e[f"offer_spend_share_{k}"] >= .10).mean(), offer_share_ge_25pct=(e[f"offer_spend_share_{k}"] >= .25).mean()) for k in ("gold", "plat")])


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for name, fn in (("t1_shift", t1_shift), ("t2_calibration", t2_calibration), ("t3_uplift", t3_uplift), ("t4_retention", t4_retention), ("t5_new_clients", t5_new_clients), ("t7_offers", t7_offers)):
        r = fn(); r.to_csv(S / f"{name}.csv", index=False); print(f"\n== {name}"); print(r.round(3).to_string(index=False))
    r, cov = t6_platinum(); r.to_csv(S / "t6_platinum.csv", index=False); cov.to_csv(S / "t6_platinum_coverage.csv", index=False); print("\n== t6_platinum"); print(r.round(3).to_string(index=False)); print(cov.to_string(index=False))
