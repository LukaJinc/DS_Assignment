"""Pilot arms in the store.   python -m src.pipeline.cli pilot_assign --pilot-id jan26 [--as-of 2026-01-01] [--wave 2026-01-01]

Reads the scored decision table of one as-of date (serving/l3_decision_table), gives every client in a pilot cell an arm ('call' or 'control', 20% control per cell,
src/l3/pilot.py) and APPENDS the clients that do not hold an arm in this pilot yet to `pilot/assignment`. Rows already there are never changed, so re-running the
command, or re-scoring the table every day, cannot move a client between arms. It is a separate step on purpose: starting a pilot is a decision, not part of the daily job.
The text-writing step reads only rows of this table with arm = 'call'."""
import mlflow, pandas as pd
from src.l3 import pilot as P
from . import store, tracking
from .config import MODELS

NAME = "pilot/assignment"
KEY = ("pilot_id", "client_id")


def run(as_of="2026-01-01", pilot_id=None, wave=None):
    if not pilot_id: raise SystemExit("give --pilot-id")
    if not store.exists("serving/l3_decision_table") or not store.count("serving/l3_decision_table", as_of): raise SystemExit(f"no scored table for {store.iso(as_of)}: run `score` first")
    t = store.read("serving/l3_decision_table", as_of).set_index("client_id")
    if "pilot_cell" not in t.columns: raise SystemExit("the scored table has no pilot columns: register the new model version and score again")
    have = store.read(NAME) if store.exists(NAME) else pd.DataFrame(columns=P.COLUMNS)
    already = have[have.pilot_id == pilot_id].client_id
    new = P.assign(t, pilot_id, wave or store.iso(as_of), already=already)
    v, n = store.append_new(NAME, new, KEY) if len(new) else (store.version(NAME), 0)
    uri = tracking.setup("scoring")
    with mlflow.start_run(run_name=f"pilot-assign-{pilot_id}-{store.iso(as_of)}") as r:
        mv = mlflow.MlflowClient().get_model_version_by_alias(MODELS["l3"], "champion")
        mlflow.set_tags(tracking.common_tags({"as_of": store.iso(as_of), "pilot_id": pilot_id, "kind": "pilot-assignment", "model_version": str(mv.version), "no_outcome_read": "true"}))
        mlflow.log_metrics({"assigned_now": float(n), **{f"cell{c}_{arm}": float(((new.pilot_cell == c) & (new.arm == arm)).sum()) for c in (1, 2, 3) for arm in ("call", "control")}})
        tracking.log_table(new, "pilot_assignment_new")
    print(f"pilot {pilot_id}: {n:,} clients newly assigned ({len(already):,} already held an arm); " + ", ".join(
        f"cell {c}: {int(((new.pilot_cell == c) & (new.arm == 'call')).sum())} call / {int(((new.pilot_cell == c) & (new.arm == 'control')).sum())} control" for c in (1, 2, 3)) + f"; Delta version {v}")
    return new
