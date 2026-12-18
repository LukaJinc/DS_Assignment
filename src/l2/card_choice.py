"""Idea 2: Gold or Platinum.

Points cannot decide it: Platinum earns +0.5 points/GEL over Gold for 20 GEL more a year, so it wins on points for most spenders (points.py).
Limits cannot decide it from the data either: spend is not capped by the limit (limit_check), so 'needs a bigger limit' is not observable without balances.
What remains is the bank's own past choice: which clients got a Platinum? A small ridge logistic on the profile at opening (premium at opening, log income,
risk, age, tenure) is checked by 5-fold CV against one-feature baselines. This recovers what the bank approved, not what is best for the client; it is used
as evidence about the choice, not to score clients. Retention does not favour Platinum once premium is held fixed (retention_within_premium).
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from src.l1 import clean
from src.l1.config import ASOF, SEED, RISK
from . import common, retention
from .config import OUT
from .facts import load_facts

FEATS = ["premium_open", "log_income", "risk_code", "age", "tenure_open"]


def holders() -> pd.DataFrame:
    a = retention.cards()
    c = clean.load_clients().set_index("client_id")
    a = a.join(c[["age"]], on="client_id")
    a["log_income"] = np.log(a.income_monthly); a["risk_code"] = a.risk_category.map(RISK)
    a["plat"] = (a.product_name == "amex_platinum").astype(int)
    return a


def _fit(X, y, lam=1.0):
    def f(w):
        z = X @ w[1:] + w[0]; p = 1 / (1 + np.exp(-z))
        ll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + lam * np.sum(w[1:] ** 2) / len(y)
        g = np.concatenate([[np.mean(p - y)], X.T @ (p - y) / len(y) + 2 * lam * w[1:] / len(y)])
        return ll, g
    return minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B").x


def _predict(w, X): return 1 / (1 + np.exp(-(X @ w[1:] + w[0])))


def auc(y, s):
    s = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (s[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cv_scores(a: pd.DataFrame, feats, folds=5):
    X = a[feats].astype(float).values; mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd; y = a.plat.values
    rng = np.random.default_rng(SEED); fold = rng.permutation(len(a)) % folds; s = np.zeros(len(a))
    for k in range(folds):
        w = _fit(X[fold != k], y[fold != k]); s[fold == k] = _predict(w, X[fold == k])
    return s


def boot_auc(y, s, draws=500):
    rng = np.random.default_rng(SEED); n = len(y)
    d = [auc(y[i], s[i]) for i in (rng.integers(0, n, n) for _ in range(draws))]
    return common.boot_ci(np.array(d))


def evaluate(a: pd.DataFrame) -> pd.DataFrame:
    y = a.plat.values; rows = []
    cases = {"profile model (5 features)": cv_scores(a, FEATS)}
    for f in FEATS: cases[f"{f} only"] = a[f].astype(float).values
    for name, s in cases.items():
        lo, hi = boot_auc(y, s); rows.append(dict(model=name, auc=auc(y, s), ci_low=lo, ci_high=hi, n_cards=len(a), n_platinum=int(y.sum())))
    return pd.DataFrame(rows)


def retention_within_premium() -> pd.DataFrame:
    """Does a Platinum stay open longer than a Gold once premium status is held fixed? (Platinum holders are mostly premium, so the raw gap is composition.)"""
    a = retention.cards(); rows = []
    for tag, mask in (("premium at opening", a.premium_open == 1), ("not premium at opening", a.premium_open == 0), ("premium and high income", (a.premium_open == 1) & (a.income_tercile == "high"))):
        for cd in ("amex_gold", "amex_platinum"):
            d = a[mask & (a.card == cd)]
            if len(d) >= 40:
                r = retention.summarise(d, draws=100); rows.append(dict(group=tag, card=cd, n_cards=r["n_cards"], surv_365d=r["surv_365d"], ci_low=r["surv_365d_lo"], ci_high=r["surv_365d_hi"]))
    return pd.DataFrame(rows)


def by_score(a: pd.DataFrame) -> pd.DataFrame:
    """Platinum share and 12-month survival of past holders by CV score band: where the bank's own choice turns from Gold to Platinum."""
    s = cv_scores(a, FEATS); b = a.assign(score=s, band=pd.qcut(s, 5, labels=False, duplicates="drop"))
    return b.groupby("band").agg(n=("plat", "size"), mean_score=("score", "mean"), platinum_share=("plat", "mean")).reset_index()


def limit_check(asof=ASOF) -> pd.DataFrame:
    """Share of client-months in which the spend on the amex is above the card's maximum limit (a limit-fit rule would see all of these as unaffordable)."""
    F = load_facts(); t = common.load_purchases(asof); t = t[t.card_type == "amex"].copy(); t["month"] = t.date.dt.to_period("M")
    p = clean.load_products(); card = p[p.is_amex].drop_duplicates("client_id").set_index("client_id").product_name
    m = t.groupby(["client_id", "month"]).amount_c.sum().reset_index(); m["card"] = m.client_id.map(card)
    return m.groupby("card").amount_c.agg(client_months="size", median_monthly_amex_spend="median",
                                          share_above_limit=lambda x: np.nan).reset_index().assign(
        share_above_limit=lambda d: [(m[m.card == c].amount_c > F["limit"][c]).mean() for c in d.card])


if __name__ == "__main__":
    a = holders(); print("holders", len(a), "platinum", int(a.plat.sum()))
    e = evaluate(a); e.to_csv(OUT / "card_choice_auc.csv", index=False); print(e.round(3).to_string())
    b = by_score(a); b.to_csv(OUT / "card_choice_by_score.csv", index=False); print(b.round(3).to_string())
    l = limit_check(); l.to_csv(OUT / "limit_check.csv", index=False); print(l.round(3).to_string())
    r = retention_within_premium(); r.to_csv(OUT / "card_choice_retention.csv", index=False); print(r.round(3).to_string())
