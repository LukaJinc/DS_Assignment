"""Shared pieces of the two check suites (a tiny runner and the value-for-value comparison)."""
import numpy as np, pandas as pd
from pathlib import Path
from src.l1.config import DATA


def _is_research_output(e) -> bool:
    """A missing file under data/outputs: the saved tables of the research pipeline, which a reviewer's checkout does not have."""
    f = getattr(e, "filename", None)
    return bool(f) and Path(str(f)).resolve().is_relative_to((DATA / "outputs").resolve())


def _rel(f) -> str:
    p, root = Path(str(f)).resolve(), DATA.parent.resolve()
    return str(p.relative_to(root)) if p.is_relative_to(root) else str(f)


def report(results) -> int:
    """Print PASS / SKIP / FAIL per check and a summary; the exit code is non-zero only for a FAIL."""
    for n, ok, m in results: print(f"{'SKIP' if m.startswith('SKIPPED') else 'PASS' if ok else 'FAIL'}  {n}  {m}")
    skip = sum(m.startswith("SKIPPED") for _, _, m in results); ok = sum(o for _, o, _ in results) - skip
    print(f"{ok} pass, {skip} skipped (research outputs not present), {len(results) - ok - skip} fail"); return 0 if all(o for _, o, _ in results) else 1


def registry():
    results = []
    def check(name):
        def deco(fn):
            try: msg = fn(); results.append((name, True, msg or ""))
            except FileNotFoundError as e:
                if _is_research_output(e): results.append((name, True, f"SKIPPED: {_rel(e.filename)} is a research output that is not in this checkout (it is not in the repository); this comparison runs where the research pipeline was run"))
                else: results.append((name, False, f"{type(e).__name__}: {e}"))
            except Exception as e: results.append((name, False, f"{type(e).__name__}: {e}"))
            return fn
        return deco
    return check, results


def same(a: pd.Series, b: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(a):
        return bool(np.allclose(a.astype(float), b.astype(float), rtol=1e-9, atol=0, equal_nan=True))
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if not (a.isna() == b.isna()).all(): return False                       # missing in the same places
    ok = a.notna(); return bool((a[ok].astype(object) == b[ok].astype(object)).all())


def compare(delta: pd.DataFrame, csv: pd.DataFrame, key=("client_id",)) -> int:
    """Number of columns compared; raises on the first difference."""
    delta = delta.sort_values(list(key)).reset_index(drop=True); csv = csv.sort_values(list(key)).reset_index(drop=True)
    assert len(delta) == len(csv), f"rows {len(delta)} vs {len(csv)}"
    cols = [c for c in csv.columns if c not in ("cutoff_date",)]
    for c in cols:
        assert c in delta.columns, f"column {c} missing in the store"
        assert same(delta[c], csv[c]), f"column {c} differs"
    return len(cols)
