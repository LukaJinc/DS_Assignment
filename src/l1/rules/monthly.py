"""Lift of the chosen segments for every monthly cutoff separately (frame B, 2024-01..2025-11), as of each cutoff date.

    .venv/bin/python -m src.l1.rules.monthly

A segment's members for a cutoff are fixed by that cutoff's own data (top 10% of that month's candidates for a ranking; the fact for a group). The lift of a month is the opening
rate of the members over the opening rate of all candidates of the same month, with a client-bootstrap interval inside the month (500 draws, seed 42). Directions were learned on
the explore months (2024-01..2025-06); the months from 2025-07 are the validate months. Nothing here opens the test month."""
import numpy as np, pandas as pd
from . import catalogue as C
from .catalogue_cv import pool_frame

OUT = C.OUTD / "selected"


def run(B=500):
    sel = pd.read_csv(OUT / "selected_segments.csv"); ids = list(sel.segment)
    mem = pd.read_csv(C.OUTD / "membership_B.csv.gz"); p = pool_frame("B"); month = pd.to_datetime(p.cutoff_date)
    assert (mem.client_id.to_numpy() == p.client_id.to_numpy()).all()
    rows = []
    for m in sorted(month.unique()):
        ix = np.flatnonzero((month == m).to_numpy()); y = p.y.to_numpy(float)[ix]; bt = C.Boot(p.client_id.iloc[ix], pd.Series(y), B)
        for s in ids:
            sel_m = (mem[s].to_numpy()[ix] > 0).astype(float); r = bt.lift(sel_m)
            rows.append(dict(cutoff=pd.Timestamp(m).strftime("%Y-%m"), segment=s, role="validate" if m >= pd.Timestamp("2025-07-01") else "explore", candidates=len(ix), members=r["n_selected"],
                             openers_in_segment=r["positives"], month_openers=int(y.sum()), month_base_rate=r["base_rate"], lift=r["lift"], low=r["lift_low"], high=r["lift_high"]))
    d = pd.DataFrame(rows); d.to_csv(OUT / "monthly_lift.csv", index=False); return d


if __name__ == "__main__":
    d = run(); pd.set_option("display.width", 250)
    print(d.pivot(index="cutoff", columns="segment", values="lift")[list(pd.read_csv(OUT / "selected_segments.csv").segment)].round(2).to_string())
