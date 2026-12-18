"""Who is in the population at a cutoff (the spine) and the inputs every block reads (Context).
Origin: first built in an earlier notebook (archived); logic unchanged and checked against an independent recompute from the raw files. visible() and tenure_at() now live in asof.py (re-exported here)."""
from dataclasses import dataclass
import numpy as np, pandas as pd
from .config import ASOF, CC, CUTOFFS, DIRS
from . import clean
from .asof import visible, tenure_at          # noqa: F401  (re-exported: feature blocks import them from here)


@dataclass
class Context:
    clients: pd.DataFrame      # clean clients (raw columns + flags; tenure_months is a snapshot at the as-of date)
    prod: pd.DataFrame         # clean products with flags
    txc: pd.DataFrame          # clean debit transactions dated before the as-of date (clean.load_transactions default)


def load_context() -> Context:
    return Context(clean.load_clients(), clean.load_products(), clean.load_transactions())


def truncate(ctx: Context, t) -> Context:
    """Inputs as they were known at the start of day t: products started before t (closures on/after t not yet known), transactions before t.
    Flags are recomputed from the truncated rows, so a leak through a flag would show up in the leakage test."""
    t = pd.Timestamp(t)
    return Context(ctx.clients, clean.add_flags(visible(ctx.prod, t)), ctx.txc[ctx.txc.date < t])


def group_at(t, ctx: Context) -> pd.Series:
    """holds_amex / lapsed_amex / not_yet_client / candidate for every client at the start of day t."""
    t = pd.Timestamp(t); P = visible(ctx.prod, t); a = P[P.product_name.isin(CC)]
    held = set(a[a.end.isna()].client_id); lapsed = set(a[a.end.notna()].client_id) - held
    joined = (ctx.clients.client_id.map(tenure_at(ctx.clients, t)) > 0) | ctx.clients.client_id.isin(set(P.client_id))   # a product before t proves the client existed
    g = np.select([ctx.clients.client_id.isin(held), ctx.clients.client_id.isin(lapsed), ~joined], ["holds_amex", "lapsed_amex", "not_yet_client"], "candidate")
    return pd.Series(g, index=ctx.clients.client_id)


def build_spine(ctx: Context) -> pd.DataFrame:
    """One row per client and cutoff: who is in the population. No features, no labels, no split."""
    parts = []
    for t in CUTOFFS:
        g = group_at(t, ctx)
        parts.append(pd.DataFrame({"client_id": g.index, "cutoff_date": t, "status": g.values, "in_population": (g == "candidate").values,
                                   "label_end": t + pd.offsets.MonthBegin(1)}))
    return pd.concat(parts, ignore_index=True)


def save_spine(spine: pd.DataFrame):
    DIRS["spine"].mkdir(parents=True, exist_ok=True); spine.to_csv(DIRS["spine"] / "spine.csv", index=False)
