"""Extended holdings: breadth, loan phase, repayment history and depth of savings / premium, read from products only.
'Held' = visible non-amex row with an empty end (asof.visible hides a closure on or after the cutoff). Premium is not a product count
(premium_at_cutoff in the profile block says whether it is active); here it only has its own depth columns."""
import numpy as np, pandas as pd
from ..config import DEBIT
from ..population import visible

NAME = "holdings_ext"
MONTH = 30.4375
RULE = "start < cutoff and not closed on or before cutoff"
COUNTED = ["savings_account", "personal_loan", *DEBIT]      # products counted in n_active_products (premium and amex are not)


def _c(column, description, asof_rule=RULE, note=""):
    return dict(column=column, description=description, source="products", asof_rule=asof_rule, available_from="2024-01-01", note=note)


CATALOG = [
    _c("n_active_products", "active savings accounts + loans + Visa cards (premium subscription and amex not counted)", note="two accounts of one kind count twice (decisions P3, P4)"),
    _c("n_types_active", "distinct kinds among the active savings / loan / Visa products, 0 to 3"),
    _c("n_active_debit", "active Visa classic or gold cards"),
    _c("has_savings", "1 if at least one savings account is active"),
    _c("has_active_loan", "1 if at least one personal loan is active"),
    _c("debit_only", "1 if a Visa card is active and no savings account or loan is active (premium ignored)"),
    _c("no_active_products", "1 if no savings account, loan or Visa card is active", note="their products all ended, or they hold only a subscription or nothing"),
    _c("loan_age_days_oldest", "days from the start of the oldest active loan to the cutoff", note="empty without an active loan; elapsed time only, the end of an active loan is hidden"),
    _c("loan_age_days_newest", "days from the start of the newest active loan to the cutoff", note="empty without an active loan"),
    _c("n_loans_ended_ever", "loans that ended before the cutoff", asof_rule="end < cutoff", note="a closure on/after the cutoff is not yet known"),
    _c("savings_account_months", "sum over savings accounts started before the cutoff of (min(end, cutoff) - start) in months of 30.4375 days", asof_rule="start < cutoff, end capped at cutoff",
       note="overlapping accounts add up (account-months); history before the file begins is missing, so long-standing clients are understated"),
    _c("premium_months", "same sum over premium subscription rows", asof_rule="start < cutoff, end capped at cutoff", note="re-subscriptions add separate stretches"),
    _c("premium_lapsed", "1 if a premium subscription ended before the cutoff and none is active at the cutoff", asof_rule="end < cutoff", note="a subscription ending exactly on the cutoff counts as still active"),
]


def available(t, ctx): return True


def build_one(t, ctx):
    P = visible(ctx.prod, t); P = P[P.product_name.isin([*COUNTED, "premium_subscription"])]
    ids = ctx.clients.client_id; f = pd.DataFrame(index=ids); fx = lambda s: pd.Series(s).reindex(ids)
    cnt = lambda d: fx(d.groupby("client_id").size()).fillna(0).astype(int)
    held = P[P.end.isna() & P.product_name.isin(COUNTED)]
    sav, loan, deb = held[held.product_name == "savings_account"], held[held.product_name == "personal_loan"], held[held.product_name.isin(DEBIT)]
    n_sav, n_loan, n_deb = cnt(sav), cnt(loan), cnt(deb)
    f["n_active_products"] = n_sav + n_loan + n_deb
    f["n_types_active"] = (n_sav > 0).astype(int) + (n_loan > 0).astype(int) + (n_deb > 0).astype(int)
    f["n_active_debit"] = n_deb
    f["has_savings"] = (n_sav > 0).astype(int)
    f["has_active_loan"] = (n_loan > 0).astype(int)
    f["debit_only"] = ((n_deb > 0) & (n_sav == 0) & (n_loan == 0)).astype(int)
    f["no_active_products"] = (f.n_active_products == 0).astype(int)
    f["loan_age_days_oldest"] = (t - loan.groupby("client_id").start.min()).dt.days.reindex(ids)
    f["loan_age_days_newest"] = (t - loan.groupby("client_id").start.max()).dt.days.reindex(ids)
    L = P[P.product_name == "personal_loan"]
    f["n_loans_ended_ever"] = cnt(L[L.end.notna()])
    months = lambda d: fx(((d.end.fillna(t) - d.start).dt.days / MONTH).groupby(d.client_id).sum()).fillna(0.0).round(2)
    f["savings_account_months"] = months(P[P.product_name == "savings_account"])
    pr = P[P.product_name == "premium_subscription"]
    f["premium_months"] = months(pr)
    f["premium_lapsed"] = (cnt(pr[pr.end.notna()]) > 0).astype(int) * (cnt(pr[pr.end.isna()]) == 0).astype(int)
    return f
