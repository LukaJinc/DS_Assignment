"""Experiment `l2-parameters`: everything Layer 2 ESTIMATES from the data (it is descriptive, so there is no test month and no label):
the two points parameters (shift, a), the retention curves by premium x risk, the uplift of spend. The estimates are saved as the artifact folder `fitted/`,
which the registered models carry.    python -m src.pipeline.cli l2_fit"""
import tempfile
from pathlib import Path
import mlflow, pandas as pd
from src.l2 import apply as l2, retention, uplift
from src.l2.facts import load_facts
from .. import l2io, tracking


def compute() -> dict:
    fitted = l2.fit(); a = fitted["cards"]
    by_year, by_q, by_m = retention.cohort_tables(a)
    fitted.update(retention_km=retention.retention_table(a), uplift_bins=uplift.bin_means(fitted["O"], fitted["C"]), by_year=by_year, early_closure=by_q, closure_months=by_m)
    return fitted


def run():
    uri = tracking.setup("l2"); f = compute(); F = load_facts(); prm = f["params"].set_index("parameter"); up = f["uplift"].set_index("metric")
    with mlflow.start_run(run_name="l2-fit-2026-01-01") as r:
        mlflow.set_tags(tracking.common_tags({"role": "descriptive estimates, no test month", "l2_reads": "the clean tables only (never L1 features, labels or segments)", "as_of": "2026-01-01"}))
        for p in prm.index:
            mlflow.log_metrics({f"{p}": float(prm.estimate[p]), f"{p}_n": float(prm.n[p])})
            if pd.notna(prm.ci_low[p]): mlflow.log_metrics({f"{p}_low": float(prm.ci_low[p]), f"{p}_high": float(prm.ci_high[p])})
        for m in ("uplift_ratio", "pre_trend_ratio", "uplift2_ratio"): mlflow.log_metrics({m: float(up.value[m]), f"{m}_low": float(up.ci_low[m]), f"{m}_high": float(up.ci_high[m])})
        mlflow.log_metrics({"cards_for_retention": float(len(f["cards"])), "closures_observed": float(f["cards"].event.sum()), "established_openers": float(len(f["O"])), "controls": float(len(f["C"]))})
        for c in f["cells"].itertuples():
            tag = f"{c.base}.premium{int(c.premium_open)}.risk_{c.risk3}"; mlflow.log_metrics({f"months_open_12m.{tag}": float(c.months_alive_in_12m), f"cell_cards.{tag}": float(c.cell_n)})
        with tempfile.TemporaryDirectory() as d: mlflow.log_artifacts(str(l2io.save(Path(d) / "fitted", f, F)), "fitted")      # what the registered models carry
        for name, df in (("points_parameters", f["params"]), ("retention_cells", f["cells"]), ("uplift_summary", f["uplift"]), ("uplift_bins", f["uplift_bins"]), ("retention_km", f["retention_km"]),
                         ("retention_by_year", f["by_year"]), ("retention_early_closure", f["early_closure"]), ("retention_closure_months", f["closure_months"])): tracking.log_table(df, name)
        print(f"logged to {uri}: shift {prm.estimate['shift']:.3f}, a {prm.estimate['a']:.3f}, uplift {up.value['uplift_ratio']:.3f}  (run {r.info.run_id})")
    return f
