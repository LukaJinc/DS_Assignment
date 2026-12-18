"""Package and register the three models, then promote them only if they pass a gate.   python -m src.pipeline.cli register

 l1_segment_rules  <- the frozen rule table (evidence: the l1-explore-validate run of the same rule set)
 l2_benefit        <- the fitted estimates and bank facts (evidence: the l2-parameters run)
 l3_decision_table <- both of the above plus the risk cut and the evidence groups

Each is logged from code with its input signature, tagged with the evidence run and the store version, and given the alias `candidate`. The gate loads every model
back from the registry, predicts the scoring date's candidates and requires the same table as the in-process pipeline (plus the L3 invariants). Only then does it
get the alias `champion`. A change in the frozen rules, the settings or the fitted estimates makes a new version; the old one stays in the registry."""
import json, tempfile
from pathlib import Path
import mlflow, numpy as np, pandas as pd
from mlflow.models import infer_signature
from src.l1.config import ASOF, ROOT, SEED
from src.l2 import apply as l2
from src.l3.build_all import decide, funnel, segment_flags_from
from src.l3.config import RISK_EXCLUDE, SEGMENTS, V_GATE, GROUPS, CELLS, CONTROL_SHARE, PLAT_CASE
from . import frames, frozen, l2io, tracking
from .blocks import l2_facts
from .config import MODELS

MODEL_FILES = {k: Path(__file__).parent / "models" / f"{v}_model.py" for k, v in MODELS.items()}
L2_COLS = [c["column"] for c in l2_facts.CATALOG]


def latest_run(exp_key: str, tag: dict | None = None, parents_only=False):
    from .config import EXPERIMENTS
    c = mlflow.MlflowClient(); e = c.get_experiment_by_name(EXPERIMENTS[exp_key])
    if e is None: return None
    q = "attributes.status = 'FINISHED'" + "".join(f" and tags.`{k}` = '{v}'" for k, v in (tag or {}).items())
    runs = [r for r in c.search_runs([e.experiment_id], q, order_by=["attributes.start_time DESC"]) if not (parents_only and "mlflow.parentRunId" in r.data.tags)]
    return runs[0] if runs else None


def _ns(df: pd.DataFrame) -> pd.DataFrame:
    """MLflow's schema enforcement hands datetimes back in nanoseconds, the store holds microseconds: the same instants, so compare them in one unit."""
    df = df.reset_index(drop=True).copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]): df[c] = df[c].astype("datetime64[ns]")
    return df


def _requirements() -> list[str]:
    return [l.strip() for l in (ROOT / "requirements-job.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]


def _log(key: str, X: pd.DataFrame, cols: list[str], artifacts: dict, tags: dict) -> mlflow.models.model.ModelInfo:
    with mlflow.start_run(run_name=f"package-{MODELS[key]}"):
        mlflow.set_tags(tracking.common_tags({"model": MODELS[key], **tags})); mlflow.log_params({"risk_exclude": ",".join(RISK_EXCLUDE), "v_gate": V_GATE, "segments": ",".join(SEGMENTS), "seed": SEED})
        return mlflow.pyfunc.log_model(name="model", python_model=str(MODEL_FILES[key]), artifacts=artifacts, code_paths=[str(ROOT / "src")], signature=infer_signature(X[cols]),
                                       input_example=X[cols].head(5), pip_requirements=_requirements(), registered_model_name=MODELS[key])


def run():
    uri = tracking.setup("models"); c = mlflow.MlflowClient(); sha = frozen.rules_sha()
    ev = latest_run("explore_validate", {"rules_sha": sha}, parents_only=True); fit = latest_run("l2")
    if ev is None: raise SystemExit(f"no finished l1-explore-validate run for rules {sha}: run `explore_validate` first")
    if fit is None: raise SystemExit("no finished l2-parameters run: run `l2_fit` first")
    X = frames.scoring_input(ASOF); fdir = mlflow.artifacts.download_artifacts(run_id=fit.info.run_id, artifact_path="fitted"); fitted, F = l2io.load(fdir)
    tmp = Path(tempfile.mkdtemp()); settings = tmp / "settings.json"
    settings.write_text(json.dumps(dict(risk_exclude=list(RISK_EXCLUDE), v_gate=V_GATE, segments=SEGMENTS, top_percent=10, seed=SEED, rules_sha=sha, groups=GROUPS,
                                      pilot=dict(cells={str(k): list(v) for k, v in CELLS.items()}, control_share=CONTROL_SHARE, platinum_case_column=PLAT_CASE)), indent=1))
    rules, selected, reasons = str(frozen.path("rules")), str(frozen.path("selected")), str(frozen.path("reasons")); frozen.verify()
    l1_cols = ["client_id", "as_of_date"] + frames.RULE_COLS; l2_cols = ["client_id", "as_of_date"] + L2_COLS; l3_cols = list(X.columns)
    common = {"evidence_explore_validate_run": ev.info.run_id, "evidence_l2_fit_run": fit.info.run_id}
    specs = {"l1": (l1_cols, dict(rules=rules, settings=str(settings))), "l2": (l2_cols, dict(fitted=fdir)),
             "l3": (l3_cols, dict(rules=rules, selected=selected, fitted=fdir, settings=str(settings), reason_registry=reasons))}
    infos = {k: _log(k, X, cols, art, common) for k, (cols, art) in specs.items()}
    for k, i in infos.items():
        v = i.registered_model_version; n = MODELS[k]
        for t, val in common.items(): c.set_model_version_tag(n, v, t, val)
        c.set_model_version_tag(n, v, "rules_sha", sha); c.set_registered_model_alias(n, "candidate", v); print(f"registered {n} version {v}  (alias candidate)")

    # ---- gate: the registered model, loaded back from the registry, must give the table the in-process pipeline gives -------------------------------------------------------
    S = segment_flags_from(X.set_index("client_id"), frozen.rules(), ASOF); S["n_segments"] = S.sum(axis=1).astype("float64")
    exp = {"l1": S.reset_index(), "l2": l2.apply(X[L2_COLS].set_index(X.client_id), fitted, F=F).reset_index().rename(columns={"index": "client_id"}),
           "l3": decide(X.set_index("client_id")[frames.RULE_COLS], l2.apply(X[L2_COLS].set_index(X.client_id), fitted, F=F), frozen.rules(), frozen.selected(), ASOF).reset_index()}
    for k, (cols, _) in specs.items():
        got = mlflow.pyfunc.load_model(f"models:/{MODELS[k]}@candidate").predict(X[cols])
        pd.testing.assert_frame_equal(_ns(got), _ns(exp[k]), check_dtype=False, check_like=True, rtol=1e-9, atol=0)
        print(f"gate {MODELS[k]}: the registered model reproduces the pipeline table ({len(got):,} rows x {got.shape[1]} columns)")
    t = exp["l3"].set_index("client_id"); f = funnel(t)
    assert (f.clients.diff().dropna() <= 0).all(), "funnel must not grow"; assert t.evidence_group.isin(list(GROUPS)).all() and t.evidence_group.notna().all()
    assert set(t.pilot_cell) <= set(CELLS) | {0} and not t[t.pilot_cell > 0].risk_excluded.any() and (t[t.offer_card == "amex_platinum"].pilot_cell == 1).all()
    assert (t.risk_excluded == t.risk_category.isin(RISK_EXCLUDE)).all() and set(t[t.risk_excluded].evidence_group) <= {"X"}
    for k, i in infos.items(): c.set_registered_model_alias(MODELS[k], "champion", i.registered_model_version); print(f"{MODELS[k]} version {i.registered_model_version} -> alias champion")
    return infos
