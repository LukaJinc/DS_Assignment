"""Idea 1: what would a client gain in points from an amex, and at what annual spend does it pay for the fee?

Two readings of what the card does to spend, because the data supports neither alone (stress T2: after the card, debit spend stays, amex spend is extra):
  moved  the amex takes a share of today's spend:        points = shift * S * (rate_amex - rate_now)          (lower bound; debit points are lost on what moves)
  added  the amex spend comes on top of today's spend:   points = a * S * rate_amex                           (upper bound; debit points are kept)
  S = annual spend today, rate_now = the client's own points per GEL today (card used, tier at the as-of date),
  shift = median share of spend on the amex among holders with both cards, a = amex spend in the first 30 days / spend before the card (established openers).
Value of a point is NOT in the data. Steady state (year 2+): net GEL = points * v - fee; year 1 has no fee but the welcome bonus (first purchase within 30 days).
Exposure of clients who joined inside the 6-month window: S is annualised twice, over the days since the tenure-implied join date (primary) and over
the days since the first debit purchase (alt, at least 60 days; first purchases come about 60 days after the implied join date). A client is called
'beneficial under all readings' only if net > 0 for both readings AND both annualisations.
"""
import numpy as np, pandas as pd
from src.l1.config import ASOF, SEED
from . import common
from .config import OUT, V_GRID, SHIFT_GRID, WINDOW_START
from .facts import load_facts

WINDOW_DAYS = (ASOF - WINDOW_START).days
MIN_ALT_DAYS = 60


def estimate_parameters(asof=ASOF, draws=500) -> pd.DataFrame:
    """shift (moved reading) and a (added reading) with a client bootstrap interval, plus a second-month check of a."""
    from src.l1 import clean
    P = common.load_purchases(asof); p = clean.load_products(); rng = np.random.default_rng(SEED)
    am = p[p.is_amex & (p.start <= WINDOW_START) & (p.end.isna() | (p.end >= asof))]
    x = P[P.client_id.isin(am.client_id)].groupby(["client_id", "card_type"]).amount_c.sum().unstack(fill_value=0)
    x = x[(x.amex > 0) & (x.debit > 0)]; share = (x.amex / (x.amex + x.debit)).values
    sh = [np.median(share[rng.integers(0, len(share), len(share))]) for _ in range(draws)]
    op = common.openers(12); a0 = op.start
    pre = common.wsum(P, a0, -90, 0) / 3; m1 = common.wsum(P, a0, 0, 30, "amex"); m2 = common.wsum(P, a0, 30, 60, "amex")
    ok2 = (a0 + pd.Timedelta(days=60)) <= asof
    d = pd.DataFrame({"pre": pre, "m1": m1, "m2": m2})
    a1 = [(lambda i: d.m1.values[i].sum() / d.pre.values[i].sum())(rng.integers(0, len(d), len(d))) for _ in range(draws)]
    rows = [dict(parameter="shift", estimate=float(np.median(share)), ci_low=common.boot_ci(sh)[0], ci_high=common.boot_ci(sh)[1], n=len(share),
                 basis="median share of spend on the amex, holders with both cards the whole window"),
            dict(parameter="a", estimate=d.m1.sum() / d.pre.sum(), ci_low=common.boot_ci(a1)[0], ci_high=common.boot_ci(a1)[1], n=len(d),
                 basis="amex spend in the first 30 days / monthly spend before the card, established openers (tenure >= 12 months)"),
            dict(parameter="a_second_month", estimate=d.m2[ok2].sum() / d.pre[ok2].sum(), ci_low=np.nan, ci_high=np.nan, n=int(ok2.sum()),
                 basis="same for days 30-60 after opening (check that the first month is not just a welcome-bonus rush)")]
    return pd.DataFrame(rows)


def _inc(df: pd.DataFrame, reading: str, par: float, card: str, S: str = "annual_spend") -> pd.Series:
    r = df[f"rate_{card}"]
    if reading == "moved": return par * df[S] * (r - df.rate_now).clip(lower=0)
    return par * df[S] * r


def build_facts(asof=ASOF) -> pd.DataFrame:
    """Per-client facts at the as-of date: population columns, spend and points over the window, annualised spend (two ways), the points rate today
    and the rate each amex would pay. Nothing estimated: no shift, no `a`. Stored in the feature store as the block `l2_facts`."""
    F = load_facts(); R = F["rate"]; window_days = (asof - WINDOW_START).days
    pop = common.population(asof)
    P = common.load_purchases(asof); t = P[(P.card_type == "debit") & P.client_id.isin(pop.index)].copy()
    t["tier"] = np.where(t.client_id.map(pop.premium) == 1, "premium", "standard")
    t["rate"] = [R[(c, ti)] for c, ti in zip(t.product_name, t.tier)]; t["pts"] = t.amount_c * t.rate
    g = t.groupby("client_id").agg(spend_window=("amount_c", "sum"), pts_window=("pts", "sum"), first_purchase=("date", "min"))
    out = pop.join(g).fillna({"spend_window": 0.0, "pts_window": 0.0})
    out["has_spend"] = out.spend_window > 0
    out["short_history"] = out.tenure_months * 30.4375 < window_days           # joined inside the window
    out["exposure_days"] = (out.tenure_months * 30.4375).clip(lower=30, upper=window_days)
    out["annual_spend"] = out.spend_window * 365 / out.exposure_days
    alt_days = (asof - out.first_purchase).dt.days.clip(lower=MIN_ALT_DAYS, upper=window_days)
    out["annual_spend_alt"] = np.where(out.short_history & out.has_spend, out.spend_window * 365 / alt_days, out.annual_spend)
    out["established"] = out.tenure_months >= 12                              # the readings' parameters were estimated on established clients
    out["rate_now"] = np.where(out.has_spend, out.pts_window / out.spend_window.where(out.has_spend), np.nan)
    tier = np.where(out.premium == 1, "premium", "standard")
    out["rate_gold"] = [R[("amex_gold", ti)] for ti in tier]; out["rate_plat"] = [R[("amex_platinum", ti)] for ti in tier]
    return out


def apply_parameters(facts: pd.DataFrame, params: pd.DataFrame, asof=ASOF, F: dict | None = None) -> pd.DataFrame:
    """Facts + the two estimated parameters (shift, a) -> points under both readings, break-even values, net GEL and the all / some / none labels.
    F = the bank facts (fees, welcome points, rates); read from the fact sheet when not given."""
    F = F or load_facts(); out = facts.copy()
    par = params.set_index("parameter").estimate; shift, a = float(par["shift"]), float(par["a"])
    fee = {"gold": F["fee"]["amex_gold"], "plat": F["fee"]["amex_platinum"]}; gap = fee["plat"] - fee["gold"]
    for k in ("gold", "plat"):
        for rd, pr in (("moved", shift), ("added", a)):
            for S, tag in (("annual_spend", ""), ("annual_spend_alt", "_alt")):
                out[f"pts_{rd}_{k}{tag}"] = _inc(out, rd, pr, k, S)
            out[f"breakeven_v_{rd}_{k}"] = fee[k] / out[f"pts_{rd}_{k}"].where(out[f"pts_{rd}_{k}"] > 0)
        out[f"welcome_pts_{k}"] = F["welcome"]["amex_gold" if k == "gold" else "amex_platinum"]
    for v in V_GRID:
        s = f"{v:g}"
        net = {}
        for k in ("gold", "plat"):
            for rd in ("moved", "added"):
                for tag in ("", "_alt"):
                    net[(k, rd, tag)] = out[f"pts_{rd}_{k}{tag}"] * v - fee[k]
                out[f"net_{rd}_{k}_v{s}"] = net[(k, rd, "")]
        for k in ("gold", "plat"):
            out[f"case_{k}_v{s}"] = _case([net[(k, rd, tag)] for rd in ("moved", "added") for tag in ("", "_alt")])
        diffs = [(out[f"pts_{rd}_plat{tag}"] - out[f"pts_{rd}_gold{tag}"]) * v - gap for rd in ("moved", "added") for tag in ("", "_alt")]
        out[f"case_plat_over_gold_v{s}"] = _case(diffs)
    out.loc[~out.has_spend, [c for c in out.columns if c.startswith("case_")]] = "no spend"
    out.attrs.update(shift=shift, a=a); return out


def build_points(asof=ASOF, params: pd.DataFrame | None = None) -> pd.DataFrame:
    return apply_parameters(build_facts(asof), estimate_parameters(asof) if params is None else params, asof)


def _case(parts: list) -> pd.Series:
    pos = np.column_stack([p.values > 0 for p in parts]).sum(axis=1)
    return pd.Series(np.where(pos == len(parts), "all", np.where(pos == 0, "none", "some")), index=parts[0].index)


def summary(out: pd.DataFrame) -> pd.DataFrame:
    """Share of clients with spend whose steady-state net is positive, per reading and parameter (the sensitivity table)."""
    F = load_facts(); fee = {"gold": F["fee"]["amex_gold"], "plat": F["fee"]["amex_platinum"]}; gap = fee["plat"] - fee["gold"]
    par = pd.read_csv(OUT / "points_parameters.csv").set_index("parameter"); d = out[out.has_spend]; rows = []
    grids = {"moved": sorted({*SHIFT_GRID, par.estimate["shift"]}), "added": [par.ci_low["a"], par.estimate["a"], par.ci_high["a"]]}
    for rd, vals in grids.items():
        for pv in vals:
            for v in V_GRID:
                g, pl = _inc(d, rd, pv, "gold"), _inc(d, rd, pv, "plat")
                rows.append(dict(reading=rd, parameter=pv, base_case=bool(abs(pv - par.estimate["shift" if rd == "moved" else "a"]) < 1e-12), v_gel_per_point=v, n=len(d),
                                 gold_net_positive=(g * v > fee["gold"]).mean(), plat_net_positive=(pl * v > fee["plat"]).mean(),
                                 plat_beats_gold=((pl - g) * v > gap).mean(), median_points_gold=g.median(), median_points_plat=pl.median()))
    return pd.DataFrame(rows)


def cases(out: pd.DataFrame) -> pd.DataFrame:
    d = out[out.has_spend]; rows = []
    for v in V_GRID:
        for k, col in (("gold", f"case_gold_v{v:g}"), ("plat", f"case_plat_v{v:g}"), ("plat_over_gold", f"case_plat_over_gold_v{v:g}")):
            vc = d[col].value_counts(normalize=True)
            rows.append(dict(v_gel_per_point=v, question=k, all_readings=vc.get("all", 0.0), some_readings=vc.get("some", 0.0), no_reading=vc.get("none", 0.0), n=len(d)))
    return pd.DataFrame(rows)


def thresholds(out: pd.DataFrame) -> pd.DataFrame:
    """Annual spend (GEL) at which the card pays its fee, by reading, assumed value per point, tier and the card held today; and the share of clients above it."""
    F = load_facts(); R = F["rate"]; par = pd.read_csv(OUT / "points_parameters.csv").set_index("parameter").estimate; d = out[out.has_spend]; rows = []
    for card, k in (("amex_gold", "gold"), ("amex_platinum", "plat")):
        for tier in ("standard", "premium"):
            for v in V_GRID:
                for cur in ("visa_classic", "visa_gold"):
                    thr = F["fee"][card] / (par["shift"] * v * (R[(card, tier)] - R[(cur, tier)]))
                    rows.append(dict(card=card, tier=tier, reading="moved", current_card=cur, v_gel_per_point=v, annual_spend_needed=thr, share_above=(d.annual_spend >= thr).mean()))
                thr = F["fee"][card] / (par["a"] * v * R[(card, tier)])
                rows.append(dict(card=card, tier=tier, reading="added", current_card="any", v_gel_per_point=v, annual_spend_needed=thr, share_above=(d.annual_spend >= thr).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    prm = estimate_parameters(); prm.to_csv(OUT / "points_parameters.csv", index=False); print(prm.round(3).to_string(index=False))
    d = build_points(params=prm); print("population", len(d), "with spend", int(d.has_spend.sum()), "short history with spend", int((d.short_history & d.has_spend).sum()))
    summary(d).to_csv(OUT / "points_summary.csv", index=False); cases(d).to_csv(OUT / "points_cases.csv", index=False); thresholds(d).to_csv(OUT / "points_thresholds.csv", index=False)
    print(cases(d).round(3).to_string(index=False))
