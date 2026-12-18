"""MLflow wiring. Every setting comes from an environment variable, so a reviewer changes the environment and nothing else:
  MLFLOW_TRACKING_URI          the server to log to (default: a local SQLite file, so plain `python -m` runs need no server)
  MLFLOW_TRACKING_USERNAME / _PASSWORD / _TOKEN   read by MLflow itself when the server is secured
  RECSYS_EXPERIMENT_PREFIX     prefix of the experiment names (keep apart on a shared server)
Artifacts are uploaded through the server (it must run with --serve-artifacts, the MLflow default), so the client needs no shared disk."""
import json, os, tempfile
from pathlib import Path
import mlflow
import pandas as pd
from . import frozen, state, store
from .config import DEFAULT_TRACKING_URI, EXPERIMENTS


def key(segment: str) -> str:
    """Segment ids like P1@10 as metric / tag names (MLflow allows letters, digits and _ - . : / space only)."""
    return segment.replace("@", "_")


def tracking_uri() -> str: return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


def setup(experiment_key: str) -> str:
    uri = tracking_uri()
    if uri.startswith("sqlite:///"): os.makedirs(os.path.dirname(uri.removeprefix("sqlite:///")), exist_ok=True)
    mlflow.set_tracking_uri(uri); mlflow.set_registry_uri(uri); name = EXPERIMENTS[experiment_key]
    if uri.startswith("sqlite:///") and mlflow.MlflowClient().get_experiment_by_name(name) is None:       # no server: keep artifacts beside the database, not in ./mlruns
        mlflow.create_experiment(name, artifact_location=(Path(uri.removeprefix("sqlite:///")).parent / "artifacts" / name).resolve().as_uri())
    mlflow.set_experiment(name); return uri


def ping() -> str:
    """Can this process reach the tracking server? Returns the URI, or raises with the usual causes spelled out."""
    uri = tracking_uri(); setup("explore_validate")
    try: mlflow.MlflowClient().search_experiments(max_results=1)
    except Exception as e:
        raise SystemExit(f"cannot reach MLflow at {uri}: {type(e).__name__}: {str(e)[:200]}\n"
                         "  inside a container 'localhost' is the container itself: use http://host.docker.internal:<port> for a server on this machine, or leave MLFLOW_TRACKING_URI empty for the bundled one")
    return uri


def store_tags() -> dict:
    """Which version of the store a run saw: per table the highest Delta version, its row count and the fingerprints from the manifest."""
    m = state.read_manifest()
    if m.empty: return {"store.version": "empty"}
    g = m.groupby("table").agg(delta_version=("delta_version", "max"), rows=("rows", "sum"), code_fp=("code_fp", "first"), source_fp=("source_fp", "first")).reset_index()
    return {"store.version": json.dumps({r.table: dict(v=int(r.delta_version), rows=int(r.rows), code=r.code_fp, src=r.source_fp) for r in g.itertuples()}, separators=(",", ":")),
            "store.source_fp": str(g.source_fp.iloc[0])}


def common_tags(extra: dict | None = None) -> dict:
    return {"rules_sha": frozen.rules_sha(), **store_tags(), **(extra or {})}


def log_table(df: pd.DataFrame, name: str, index=False):
    """A table as a CSV artifact (opens as a table in the MLflow UI as well)."""
    mlflow.log_table(df.reset_index() if index else df, artifact_file=f"{name}.json")
    with tempfile.TemporaryDirectory() as d: p = os.path.join(d, f"{name}.csv"); df.to_csv(p, index=index); mlflow.log_artifact(p, "tables")
