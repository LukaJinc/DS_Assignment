"""Is the store on the latest version?  One manifest row per (table, as_of_date) in the Delta table `_state`:
source_fp (hash of the raw files), code_fp (hash of the code that builds the table), delta_version, rows, built_at.

check() recomputes both fingerprints and the live row count and returns one status per pair:
  MISSING      never built            STALE_RAW   raw files changed since the build
  STALE_CODE   builder code changed   STALE_STORE the table's rows differ from what the manifest recorded (edited outside the job)
  UP_TO_DATE   none of the above"""
import datetime as dt, hashlib, json
import pandas as pd
from . import store
from .config import ROOT, DATA, RAW, EXTRA_RAW, CLEAN_TABLES, BLOCKS, L2_BLOCKS, L2_FROM, CUTOFFS, LABELLED, TEST_CUTOFF, STORE, ALL

L1 = ROOT / "src" / "l1"
_COMMON = [L1 / "population.py", L1 / "asof.py", L1 / "clean.py", L1 / "config.py"]
CODE = {"clean": [L1 / "clean.py", L1 / "config.py"], "spine": _COMMON, "labels": [L1 / "labels.py", *_COMMON],
        **{f"features/{b}": [L1 / "features" / f"{b}.py", *_COMMON] for b in BLOCKS},
        "features/l2_facts": [ROOT / "src" / "pipeline" / "blocks" / "l2_facts.py", *[ROOT / "src" / "l2" / f"{m}.py" for m in ("points", "common", "offers", "facts", "config")], *_COMMON]}


def _sha(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=str):
        h.update(p.name.encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()[:16]


def source_fingerprint(table: str | None = None) -> str:
    """Hash of the raw files a table is built from; Layer 2 facts also read the fact sheet, the points table and the offers."""
    return _sha([DATA / n for n in RAW + (EXTRA_RAW if table == "features/l2_facts" else [])])
def code_fingerprint(stage: str) -> str: return _sha(CODE[stage])


def stage_of(table: str) -> str: return "clean" if table.startswith("clean/") else table if table in ("spine", "labels") else table


def expected(as_of_dates) -> list[tuple[str, str]]:
    """Every (table, as_of_date) the store must hold for these dates."""
    ds = [store.iso(d) for d in as_of_dates]; out = [(f"clean/{t}", ALL) for t in CLEAN_TABLES]
    out += [("spine", d) for d in ds] + [(f"features/{b}", d) for b in BLOCKS for d in ds]
    out += [(f"features/{b}", d) for b in L2_BLOCKS for d in ds if pd.Timestamp(d) >= L2_FROM]
    out += [("labels", d) for d in ds if pd.Timestamp(d) in LABELLED] + [("labels_test", d) for d in ds if pd.Timestamp(d) == TEST_CUTOFF]
    return out


def _stage(table: str) -> str: return "clean" if table.startswith("clean/") else "labels" if table.startswith("labels") else table


def read_manifest() -> pd.DataFrame:
    cols = ["table", "as_of_date", "source_fp", "code_fp", "delta_version", "rows", "built_at"]
    return store.read("_state") if store.exists("_state") else pd.DataFrame(columns=cols)


def record(rows: list[dict]):
    """Upsert manifest rows (one Delta commit per call)."""
    m = read_manifest(); new = pd.DataFrame(rows); keys = set(zip(new.table, new.as_of_date))
    m = m[[k not in keys for k in zip(m.table, m.as_of_date)]]
    store.write_full("_state", pd.concat([m, new], ignore_index=True).astype({"delta_version": "int64", "rows": "int64"}))


def stamp(table: str, as_of, rows: int, delta_version: int) -> dict:
    return dict(table=table, as_of_date=as_of if as_of == ALL else store.iso(as_of), source_fp=source_fingerprint(table), code_fp=code_fingerprint(_stage(table)),
                delta_version=int(delta_version), rows=int(rows), built_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))


def check(as_of_dates) -> pd.DataFrame:
    srcs = {}; src = lambda tb: srcs.setdefault(tb == "features/l2_facts", source_fingerprint(tb))
    m = read_manifest().set_index(["table", "as_of_date"]); rows = []
    for table, d in expected(as_of_dates):
        if (table, d) not in m.index or not store.exists(table): status = "MISSING"
        else:
            r = m.loc[(table, d)]
            if r.source_fp != src(table): status = "STALE_RAW"
            elif r.code_fp != code_fingerprint(_stage(table)): status = "STALE_CODE"
            elif store.count(table, None if d == ALL else d) != r.rows: status = "STALE_STORE"
            else: status = "UP_TO_DATE"
        rows.append(dict(table=table, as_of_date=d, status=status))
    return pd.DataFrame(rows)


def summarise(c: pd.DataFrame) -> dict:
    n = c.status.value_counts().to_dict(); ok = bool((c.status == "UP_TO_DATE").all())
    return dict(up_to_date=ok, pairs=len(c), counts=n, source_fp=source_fingerprint(),
                stale=c[c.status != "UP_TO_DATE"].groupby("status").table.unique().apply(list).to_dict() if not ok else {})


def write_status(c: pd.DataFrame) -> dict:
    s = summarise(c); STORE.mkdir(parents=True, exist_ok=True); (STORE / "_status.json").write_text(json.dumps(s, indent=2, default=str)); return s
