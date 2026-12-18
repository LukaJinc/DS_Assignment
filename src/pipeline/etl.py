"""Build the Delta store from the raw sources: raw -> clean -> spine, features, labels. Only pairs the manifest calls stale are rebuilt (--force: all).
The cleaning, the as-of rules, the spine, the labels and the Layer 1 feature blocks are the existing src.l1 code, called unchanged; the Layer 2 block
(l2_facts) calls src.l2, which reads the clean tables FROM THE STORE (clean.use_source), so every table downstream of `clean` has one source."""
import time
import pandas as pd
from src.l1 import clean, features, labels, population
from src.l1.config import ASOF
from src.l1.population import Context
from . import state, store
from .blocks import l2_facts
from .config import BLOCKS, L2_BLOCKS, ALL, CLEAN_TABLES


def use_store_as_clean_source():
    clean.use_source(lambda name: store.read(f"clean/{name}"))


def build_context():
    """Clean tables in memory, exactly as clean.build_clean makes them (the loaders' default view of transactions: debit rows before the as-of date)."""
    steps = []; m = clean.clean_merchants(); p = clean.clean_products(steps); t = clean.clean_transactions(steps); c = clean.clean_clients(p, t)
    ctx = Context(c, p, t[(t.card_type == "debit") & (t.date < ASOF)].reset_index(drop=True))
    return dict(clients=c, products=p, transactions=t, merchants=m), ctx


def _ds(df: pd.DataFrame) -> pd.DataFrame:
    """The store keys a partition by a string as_of_date; the row-level cutoff column is dropped."""
    return df.drop(columns=[c for c in ("cutoff_date",) if c in df.columns])


def write_catalog() -> int:
    rows = [{"block": n, **c} for n in BLOCKS for c in features.BLOCKS[n].CATALOG] + [{"block": l2_facts.NAME, **c} for c in l2_facts.CATALOG]
    return store.write_full("_catalog", pd.DataFrame(rows))


def run(as_of_dates, force=False, only=None, blocks=None) -> pd.DataFrame:
    only = set(only or ["clean", "spine", "features", "labels"]); blocks = list(blocks or BLOCKS + L2_BLOCKS)
    chk = state.check(as_of_dates)
    if force: chk = chk.assign(status="FORCED")
    keep = chk.table.map(lambda t: ("clean" if t.startswith("clean/") else "labels" if t.startswith("labels") else "features" if t.startswith("features/") else t) in only)
    keep &= ~chk.table.str.startswith("features/") | chk.table.str.removeprefix("features/").isin(blocks)
    todo = chk[keep & (chk.status != "UP_TO_DATE")]
    if todo.empty: print("store is up to date: nothing to build"); return chk
    t0 = time.time(); frames, ctx = build_context(); print(f"[clean in memory] {time.time() - t0:.0f}s; {len(todo)} (table, date) pairs to build")
    rec = []
    if todo.table.str.startswith("clean/").any():
        for name in CLEAN_TABLES:
            v = store.write_full(f"clean/{name}", frames[name]); rec.append(state.stamp(f"clean/{name}", ALL, len(frames[name]), v))
        print(f"[clean] wrote {', '.join(f'{n}={len(frames[n]):,}' for n in CLEAN_TABLES)}")
    state.record(rec) if rec else None; rec = []
    use_store_as_clean_source()                                       # from here on Layer 2 reads the tables just written
    for r in todo[~todo.table.str.startswith("clean/")].itertuples():
        t1 = time.time(); d = pd.Timestamp(r.as_of_date)
        if r.table == "spine":
            g = population.group_at(d, ctx); df = pd.DataFrame({"client_id": g.index, "status": g.values, "in_population": (g == "candidate").values})
        elif r.table == f"features/{l2_facts.NAME}":
            df = l2_facts.build_one(d, ctx)
        elif r.table.startswith("features/"):
            df = _ds(features.build_block(r.table.removeprefix("features/"), ctx, cutoffs=[d]))
        else:                                                         # labels / labels_test: same builder, the test month goes to its own table
            df = _ds(labels.label(d, ctx))
        v = store.write_partition(r.table, d, df); rec.append(state.stamp(r.table, d, len(df), v))
        print(f"[{r.table} @ {r.as_of_date}] {len(df):,} rows  {time.time() - t1:.1f}s")
    if rec: state.record(rec)
    write_catalog(); print(f"done in {time.time() - t0:.0f}s")
    return state.check(as_of_dates)
