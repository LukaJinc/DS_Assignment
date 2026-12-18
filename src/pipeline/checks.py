"""Checks of the store.   python -m src.pipeline.checks   (inside the job container: docker compose run --rm job python -m src.pipeline.checks)
 parity:*   every store table equals the table the research pipeline wrote (data/outputs/l1), value for value
 no_labels  no feature table holds an outcome column; labels live in their own tables
 state:*    the freshness check names the right reason when raw bytes, builder code or the table itself change (run on a temp copy of the store)"""
import shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from src.l1 import clean
from src.l1.config import DIRS, CUTOFFS, LABELLED, TEST_CUTOFF, ASOF
from . import state, store
from ._check import compare, registry
from .config import BLOCKS, L2_BLOCKS, CLEAN_TABLES, STORE, ALL, DATA, RAW, EXTRA_RAW

check, RESULTS = registry()
LABEL_WORDS = ("target", "days_to_open", "label_end")


for blk in BLOCKS:
    @check(f"parity:features/{blk}")
    def _(blk=blk):
        csv = pd.read_csv(DIRS["features"] / f"{blk}.csv", parse_dates=["cutoff_date"]); n = 0
        for t in CUTOFFS:
            n = compare(store.read(f"features/{blk}", t), csv[csv.cutoff_date == t].drop(columns="cutoff_date"))
        return f"{len(CUTOFFS)} dates x {n} columns identical"


@check("parity:spine")
def _():
    csv = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"])
    for t in CUTOFFS: compare(store.read("spine", t), csv[csv.cutoff_date == t][["client_id", "status", "in_population"]])
    return f"{len(CUTOFFS)} dates identical"


@check("parity:labels")
def _():
    csv = pd.read_csv(DIRS["labels"] / "label_next_month.csv", parse_dates=["cutoff_date"]); cols = ["client_id", "target", "days_to_open", "target_gold", "target_platinum"]
    for t in LABELLED: compare(store.read("labels", t), csv[csv.cutoff_date == t][cols])
    tcsv = pd.read_csv(DIRS["labels"] / "label_next_month_TEST.csv", parse_dates=["cutoff_date"]); compare(store.read("labels_test", TEST_CUTOFF), tcsv[cols])
    return f"{len(LABELLED)} labelled dates + the test table identical"


@check("parity:clean")
def _():
    out = []
    for n in CLEAN_TABLES:
        csv = pd.read_csv(DIRS["clean"] / f"{n}_clean.csv", parse_dates={"products": ["start", "end"], "transactions": ["date"]}.get(n, []))
        key = {"clients": "client_id", "products": "product_id", "transactions": "transaction_id", "merchants": "merchant_id"}[n]
        compare(store.read(f"clean/{n}"), csv, key=(key,)); out.append(f"{n} {len(csv):,}")
    return "; ".join(out)


L2_SAVED = DATA / "outputs" / "l2"


@check("parity:features/l2_facts")
def _():
    f = store.read("features/l2_facts", ASOF).drop(columns="as_of_date")
    t = pd.read_csv(L2_SAVED / "l2_client_table.csv", parse_dates=["first_purchase"]); ex = pd.read_csv(L2_SAVED / "offer_exposure.csv")
    saved = t.drop(columns=[c for c in ex.columns if c != "client_id" and c in t.columns]).merge(ex, on="client_id")
    assert set(f.columns) <= set(saved.columns), set(f.columns) - set(saved.columns)
    compare(f, saved[list(f.columns)]); return f"{len(f):,} clients x {f.shape[1]} columns identical to the saved L2 table"


@check("parity:l2_client_table (fit + apply from the store)")
def _():
    from src.l2 import apply as l2
    from . import etl
    etl.use_store_as_clean_source()
    try: fitted = l2.fit(); t = l2.apply(store.read("features/l2_facts", ASOF).drop(columns="as_of_date"), fitted)
    finally: clean.use_source(None)
    saved = pd.read_csv(L2_SAVED / "l2_client_table.csv", parse_dates=["first_purchase"]); n = compare(t.reset_index(), saved)
    return f"{len(t):,} clients x {n} columns identical to the saved table (estimates re-fitted from the store's clean tables)"


@check("catalog:covers_every_feature_column")
def _():
    cat = store.read("_catalog"); out = []
    for b in BLOCKS + L2_BLOCKS:
        cols = set(store.read(f"features/{b}", ASOF if b in L2_BLOCKS else CUTOFFS[0]).columns) - {"client_id", "as_of_date"}
        miss = cols - set(cat[cat.block == b].column); assert not miss, f"{b}: {sorted(miss)}"; out.append(f"{b} {len(cols)}")
    return "every column has a catalogue row: " + ", ".join(out)


@check("no_labels")
def _():
    for b in BLOCKS + L2_BLOCKS:
        bad = [c for c in store.read(f"features/{b}", ASOF).columns if any(w in c for w in LABEL_WORDS)]
        assert not bad, f"{b} has outcome columns {bad}"
    return "no outcome column in any feature table"


def _tmp_store():
    stale = state.check(CUTOFFS); stale = stale[stale.status != "UP_TO_DATE"]
    assert stale.empty, f"the store itself is not up to date ({stale.status.value_counts().to_dict()}): run `etl --backfill` before these tests"
    tmp = Path(tempfile.mkdtemp()); shutil.copytree(STORE, tmp / "s"); return tmp


@check("state:stale_raw")
def _():
    tmp = _tmp_store(); raw = tmp / "raw"; raw.mkdir()
    for f in RAW + EXTRA_RAW: shutil.copy(DATA / f, raw / f)
    b = (raw / "clients.csv").read_bytes(); (raw / "clients.csv").write_bytes(b[:-2] + bytes([b[-2] ^ 1]) + b[-1:])    # one flipped bit
    old = (store.STORE, state.STORE, state.DATA); store.STORE = state.STORE = tmp / "s"; state.DATA = raw
    try: c = state.check(CUTOFFS)
    finally: store.STORE, state.STORE, state.DATA = old
    assert set(c.status) == {"STALE_RAW"}, c.status.value_counts().to_dict()
    return f"one flipped byte in clients.csv -> all {len(c)} pairs STALE_RAW"


@check("state:stale_code")
def _():
    tmp = _tmp_store(); f = tmp / "lifecycle_edit.py"; f.write_text("# edited builder\n")
    old = (store.STORE, state.STORE, dict(state.CODE)); store.STORE = state.STORE = tmp / "s"; state.CODE["features/lifecycle"] = [f]
    try: c = state.check(CUTOFFS)
    finally: store.STORE, state.STORE = old[0], old[1]; state.CODE.clear(); state.CODE.update(old[2])
    st = c.groupby("table").status.agg(lambda s: set(s))
    assert st["features/lifecycle"] == {"STALE_CODE"} and st["features/profile"] == {"UP_TO_DATE"} and st["spine"] == {"UP_TO_DATE"}, st.to_dict()
    return "an edited lifecycle builder marks only features/lifecycle stale"


@check("state:stale_store")
def _():
    tmp = _tmp_store(); old = (store.STORE, state.STORE); store.STORE = state.STORE = tmp / "s"
    try:
        d = CUTOFFS[3]; df = store.read("spine", d).iloc[:-5].drop(columns="as_of_date"); store.write_partition("spine", d, df)       # 5 rows removed behind the manifest's back
        c = state.check(CUTOFFS)
    finally: store.STORE, state.STORE = old
    bad = c[c.status != "UP_TO_DATE"]; assert list(bad.status) == ["STALE_STORE"] and list(bad.table) == ["spine"], bad.to_dict("records")
    return f"rows removed from spine {store.iso(d)} -> exactly that pair STALE_STORE"


@check("state:rebuild_idempotent")
def _():
    tmp = _tmp_store(); old = (store.STORE, state.STORE); store.STORE = state.STORE = tmp / "s"
    try:
        d = CUTOFFS[5]; a = store.read("features/profile", d).sort_values("client_id").reset_index(drop=True)
        from . import etl; etl.run([d], force=True, only=["features"], blocks=["profile"])
        b = store.read("features/profile", d).sort_values("client_id").reset_index(drop=True)
        n = store.count("features/profile"); expect = len(CUTOFFS) * 10_000
    finally: store.STORE, state.STORE = old
    assert a.equals(b) and n == expect, (a.equals(b), n, expect)
    return "forced rebuild of one date gives the same rows and no duplicates in the table"


if __name__ == "__main__":
    from ._check import report; sys.exit(report(RESULTS))
