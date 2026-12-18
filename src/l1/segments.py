"""Segments: membership tables derived ONLY from feature blocks and the spine, by a parameterised definition.
A new segment = a new entry in DEFINITIONS (or a new function). Nothing else needs rebuilding. The definitions below are demonstrations: the cut is not decided."""
import pandas as pd
from .config import DIRS


def recent_joiner(max_days=90, require_consistent=False, **_):
    """Candidates whose first non-amex product is at most max_days old. require_consistent keeps only clients whose first product is
    close to the tenure-implied join date (a real new client, not a long-standing client whose first product in the file is recent)."""
    s = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"], usecols=["client_id", "cutoff_date", "in_population"])
    e = pd.read_csv(DIRS["features"] / "product_events.csv", parse_dates=["cutoff_date"], usecols=["client_id", "cutoff_date", "days_since_first_nonamex_product", "first_product_consistent"])
    d = s.merge(e, on=["client_id", "cutoff_date"]); m = d.in_population & (d.days_since_first_nonamex_product <= max_days)
    if require_consistent: m &= d.first_product_consistent.eq(1)
    return d[m][["client_id", "cutoff_date"]]


DEFINITIONS = {
    "recent_joiner_90d": (recent_joiner, dict(max_days=90, require_consistent=False)),
    "recent_joiner_90d_consistent": (recent_joiner, dict(max_days=90, require_consistent=True)),
}


def build_segments(names=None):
    DIRS["segments"].mkdir(parents=True, exist_ok=True); rows = []
    for name, (fn, params) in DEFINITIONS.items():
        if names and name not in names: continue
        m = fn(**params); m.to_csv(DIRS["segments"] / f"{name}.csv", index=False); rows.append({"segment": name, "function": fn.__name__, "params": str(params), "rows": len(m)})
    d = pd.DataFrame(rows)
    old = DIRS["segments"] / "_definitions.csv"
    if old.exists() and names: d = pd.concat([pd.read_csv(old).loc[lambda x: ~x.segment.isin(d.segment)], d])
    d.to_csv(old, index=False); return d
