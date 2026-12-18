"""Experiment `l1-test-december`: the five frozen segments on the test month 2025-12-01, with the overlap shown next to the validate months.

THIS IS A REPRODUCTION. The test month was opened once, on 2026-12-17, by the research code (EDA/L1_Catalogue.ipynb section 12); this run recomputes the same numbers from the
store with the REGISTERED rules (models:/l1_segment_rules@champion) and compares them with the frozen record. In a new tracking store it is the first opening there.
Nothing is fitted or chosen here. It is the only entrypoint that reads the test labels (frames.test_frame), and a second run for the same frozen rule set is refused.
python -m src.pipeline.cli test_december"""
import numpy as np, pandas as pd
import mlflow
from src.l1.rules import catalogue as C
from src.l1.rules.december import overlap
from src.l3.config import SEGMENTS
from .. import frames, frozen, tracking
from ..config import MODELS
from ..register import latest_run

KIND = "december-reproduction"


def opened(sha):
    return latest_run("test", {"rules_sha": sha, "kind": KIND})


def failed_attempts(sha) -> int:
    """Runs of this rule set that read the test labels but did not finish (a crash after the read still counts as having looked)."""
    from ..config import EXPERIMENTS
    c = mlflow.MlflowClient(); e = c.get_experiment_by_name(EXPERIMENTS["test"])
    return 0 if e is None else len(c.search_runs([e.experiment_id], f"attributes.status != 'FINISHED' and tags.rules_sha = '{sha}' and tags.kind = '{KIND}'"))


def run():
    uri = tracking.setup("test"); sha = frozen.rules_sha(); prev = opened(sha)
    if prev is not None: raise SystemExit(f"the test month was already opened for rules {sha} in this tracking store (run {prev.info.run_id}); it is run once per frozen rule set. Open that run instead.")
    ev = latest_run("explore_validate", {"rules_sha": sha}, parents_only=True)
    if ev is None: raise SystemExit("run `explore_validate` first: the test month is read only after the validate months were examined and the rules registered")
    n_failed = failed_attempts(sha)
    if n_failed: print(f"note: {n_failed} earlier attempt(s) for these rules did not finish after reading the test labels; this is recorded on the run")
    fr = frames.test_frame(); assert (fr.as_of_date == "2025-12-01").all()
    X = frames._num(fr[["client_id", "as_of_date"] + frames.RULE_COLS].copy())
    S = mlflow.pyfunc.load_model(f"models:/{MODELS['l1']}@champion").predict(X); S = {s: S[s].to_numpy(bool) for s in SEGMENTS}
    y = fr.y.to_numpy(float); share, jac, chance, reach, outside, pairs, bt = overlap(S, y, fr.client_id.to_numpy(), SEGMENTS)
    rec = pd.read_csv(frozen.path("december")).set_index("segment"); sel = frozen.selected(); rows = []
    for s in SEGMENTS:
        r = bt.lift(S[s].astype(float)); lo, hi = r["lift_low"], r["lift_high"]; verdict = "DOES NOT HOLD" if not r["lift"] > 1 else ("HOLDS" if lo > 1 else "ABOVE 1, NOT DECIDABLE")
        rows.append(dict(segment=s, members=r["n_selected"], openers_in_segment=r["positives"], openers=int(y.sum()), candidates=len(fr), base_rate=r["base_rate"], lift=r["lift"], low=lo, high=hi, verdict=verdict,
                         validate_lift=sel.validate_lift[s], validate_low=sel.validate_low[s], frozen_record_lift=rec.december_lift[s], diff_vs_frozen_record=abs(r["lift"] - rec.december_lift[s])))
    seg = pd.DataFrame(rows); vshare = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=ev.info.run_id, artifact_path="tables/overlap_share.csv"), index_col=0)
    vreach = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=ev.info.run_id, artifact_path="tables/reach.csv"))
    with mlflow.start_run(run_name=f"december-{sha}") as run:
        mlflow.set_tags(tracking.common_tags({"kind": KIND, "reproduction_of": "the single opening of the test month on 2026-12-17 (EDA/L1_Catalogue.ipynb section 12)",
                                              "validate_run": ev.info.run_id, "earlier_unfinished_attempts": str(n_failed), "rules": f"models:/{MODELS['l1']}@champion", "nothing_fitted": "true"}))
        mlflow.log_params({"test_cutoff": "2025-12-01", "bootstrap_draws": 500, "bootstrap_seed": C.SEED, "segments": ",".join(SEGMENTS)})
        for d in seg.itertuples():
            k = tracking.key(d.segment)
            mlflow.log_metrics({f"{k}.lift": d.lift, f"{k}.lift_low": d.low, f"{k}.lift_high": d.high, f"{k}.members": float(d.members),
                                f"{k}.openers_in_segment": float(d.openers_in_segment), f"{k}.validate_lift": d.validate_lift})
            mlflow.set_tag(f"verdict.{k}", d.verdict)
        mlflow.log_metrics({"candidates": float(len(fr)), "openers": float(y.sum()), "base_rate": float(y.mean()), "reach_union_share_of_rows": float(reach["union_share_of_rows"]),
                            "reach_share_of_openers": float(reach["share_of_openers"]), "reach_union_openers": float(reach["union_openers"]), "validate_reach_share_of_openers": float(vreach.share_of_openers.iloc[0]),
                            "pairs_dependent": float(pairs.dependent.sum()), "pairs_examined": float(len(pairs)), "max_abs_diff_vs_frozen_record": float(seg.diff_vs_frozen_record.max())})
        for name, df, idx in (("segments_december", seg, False), ("overlap_share_december", share, True), ("overlap_share_validate", vshare, True), ("overlap_jaccard_december", jac, True),
                              ("independence_pairs_december", pairs, False), ("outside_others_december", outside, False), ("reach_december", pd.DataFrame([reach]), False), ("reach_validate", vreach, False)):
            tracking.log_table(df, name, index=idx)
        print(f"logged to {uri}: max |difference| vs the frozen record of 2026-12-17 = {seg.diff_vs_frozen_record.max():.2e}  (run {run.info.run_id})"); print(seg[["segment", "members", "openers_in_segment", "lift", "low", "high", "verdict"]].round(2).to_string(index=False))
    return seg
