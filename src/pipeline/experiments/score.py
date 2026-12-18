"""Experiment `l3-scoring`: score one as-of date with the registered champion `l3_decision_table`. Writes the decision table to the store
(serving/l3_decision_table, partition = as-of date) and logs the funnel, the evidence-group counts and the table.   python -m src.pipeline.cli score --as-of 2026-01-01
The table is a set of facts and reasons, not a call list: who is called, and how many, is decided downstream."""
import mlflow, pandas as pd
from src.l3.build_all import funnel, group_summary
from src.l3.config import GROUPS, SEGMENTS
from .. import frames, frozen, store, tracking
from ..config import MODELS


def run(as_of="2026-01-01"):
    uri = tracking.setup("scoring"); X = frames.scoring_input(as_of); info = mlflow.models.get_model_info(f"models:/{MODELS['l3']}@champion")
    mv = mlflow.MlflowClient().get_model_version_by_alias(MODELS["l3"], "champion")
    with mlflow.start_run(run_name=f"score-{store.iso(as_of)}") as r:
        mlflow.set_tags(tracking.common_tags({"as_of": store.iso(as_of), "model": f"{MODELS['l3']} v{mv.version} (champion)", "model_version": str(mv.version), "model_evidence_l2_fit_run": mv.tags.get("evidence_l2_fit_run", ""),
                                              "no_outcome_read": "true"}))
        t = mlflow.pyfunc.load_model(f"models:/{MODELS['l3']}@champion").predict(X).set_index("client_id")
        v = store.write_partition("serving/l3_decision_table", as_of, t.reset_index()); mlflow.set_tag("serving.delta_version", str(v))
        f = funnel(t); g = group_summary(t)
        mlflow.log_metrics({"candidates": float(len(t)), **{f"group_{k}": float((t.evidence_group == k).sum()) for k in GROUPS}, **{f"members_{tracking.key(s)}": float(t[f"seg_{s}"].sum()) for s in SEGMENTS},
                            **{f"funnel_{i}": float(n) for i, n in enumerate(f.clients)}})
        tracking.log_table(f, "funnel"); tracking.log_table(g, "evidence_groups", index=True); tracking.log_table(t.reset_index(), "l3_decision_table")
        print(f"logged to {uri}: {len(t):,} candidates scored for {store.iso(as_of)}; groups " + ", ".join(f"{k} {int((t.evidence_group == k).sum())}" for k in GROUPS) + f"  (run {r.info.run_id})")
    return t
