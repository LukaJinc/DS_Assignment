"""Feature blocks. One module per block, each with:
  NAME      block name (file features/<NAME>.csv)
  CATALOG   list of dicts describing every column (source, as-of rule, available_from, leakage note)
  build_one(t, ctx) -> DataFrame indexed by client_id, using only data known at the start of day t
  available(t, ctx) -> bool, False when the block cannot be built honestly at t (the rows are then left out, never filled with zeros)

To try a new feature: add a module, register it below, run build_all --blocks <name>."""
import pandas as pd
from ..config import CUTOFFS, DIRS
from . import profile, holdings, product_events, behaviour, joiner_events, lifecycle, holdings_ext, behaviour_ext, spend_patterns

BLOCKS = {m.NAME: m for m in (profile, holdings, product_events, behaviour, joiner_events, lifecycle, holdings_ext, behaviour_ext, spend_patterns)}


def build_block(name, ctx, cutoffs=None):
    m = BLOCKS[name]; parts = []
    for t in (cutoffs or CUTOFFS):
        if not m.available(t, ctx): continue
        f = m.build_one(pd.Timestamp(t), ctx); f.insert(0, "cutoff_date", pd.Timestamp(t)); parts.append(f.reset_index(names="client_id"))
    return pd.concat(parts, ignore_index=True)


def save_block(name, df):
    DIRS["features"].mkdir(parents=True, exist_ok=True); df.to_csv(DIRS["features"] / f"{name}.csv", index=False)


def build_catalog():
    rows = [{"block": n, **c} for n, m in BLOCKS.items() for c in m.CATALOG]
    cat = pd.DataFrame(rows); DIRS["features"].mkdir(parents=True, exist_ok=True); cat.to_csv(DIRS["features"] / "_catalog.csv", index=False)
    return cat
