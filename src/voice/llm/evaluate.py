"""Stage runner: writer + deterministic scorers + judge, all inside MLflow.   python -m src.pipeline.cli voice_text --stage dev|full

What lands in MLflow (experiment voice-text-generation):
  * one trace per script (src/voice/llm/generate.py), with the scorer results attached as Feedback by mlflow.genai.evaluate;
  * one run per stage (params: every LlmConfig field, stage, prompt versions; metrics: per variant rates; artifacts: the per-script CSV, the summary, the figure);
  * the winning variant's prompts get the alias `champion` in the Prompt Registry (analysis.select).
The per-script table (data/outputs / .local/work/voice_text/<stage>/scripts.csv) is the single source of the report's numbers."""
import json
import os
import re
import numpy as np
import pandas as pd
import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer
from src.pipeline import tracking
from . import facts as FT, generate, judge as J, prompts, testset
from .config import LlmConfig, WORK, VARIANTS
from .metrics import constraints

STAGES = {   # which splits, which variants, how many repeats of the writer, which splits the judge scores
    "dev": dict(splits=["dev", "edge"], repeats={"dev": 1, "edge": 1}, judge=["dev"]),
    "full": dict(splits=["dev", "held_out", "edge", "extended"], repeats={"dev": 3, "held_out": 3, "edge": 1, "extended": 1}, judge=["dev", "held_out", "edge", "extended_sample"]),
}
EXTENDED_JUDGED = 6
_RESULTS: dict = {}          # (case_id, variant, repeat) -> result dict, filled by the predict function (the analysis reads this, not MLflow's frame)
_JUDGED: dict = {}


def judge_set(cases: list, kinds: list) -> set:
    ext = sorted([c for c in cases if c["split"] == "extended"], key=lambda c: testset._key(c["client_id"]))[:EXTENDED_JUDGED]
    return {c["case_id"] for c in cases if c["split"] in kinds} | ({c["case_id"] for c in ext} if "extended_sample" in kinds else set())


def make_predict(cases_by_id: dict, cfg: LlmConfig, versions: dict):
    def predict(case_id: str, variant: str, repeat: int):
        r = generate.write_script(cases_by_id[case_id], cfg, variant=variant, repeat=int(repeat), prompt_versions=versions)
        _RESULTS[(case_id, variant, int(repeat))] = r
        return {k: r[k] for k in ("status", "failure", "spoken", "script_raw", "facts_used", "usage")} | {"grounded": None if r["grounding"] is None else r["grounding"]["passed"]}
    return predict


def make_scorers(cases_by_id: dict, cfg: LlmConfig, judged: set):
    @scorer(name="grounding")
    def grounding_scorer(inputs, outputs):
        r = _RESULTS[(inputs["case_id"], inputs["variant"], int(inputs["repeat"]))]["grounding"]
        if r is None: return Feedback(name="grounding", value=None, rationale="no script")
        return Feedback(name="grounding", value="pass" if r["passed"] else "fail", rationale="; ".join(r["untraced"]) or "every number and term traced")

    @scorer(name="constraints")
    def constraints_scorer(inputs, outputs):
        r = _RESULTS[(inputs["case_id"], inputs["variant"], int(inputs["repeat"]))]["constraints"]
        bad = [k for k, ok in r["checks"].items() if not ok]
        return [Feedback(name="constraints_all_pass", value="pass" if r["all_pass"] else "fail", rationale=", ".join(bad) or "all checks pass")]

    @scorer(name="expectation")
    def expectation_scorer(inputs, outputs):
        r = _RESULTS[(inputs["case_id"], inputs["variant"], int(inputs["repeat"]))]["expectation"]
        return Feedback(name="expectation", value="pass" if r["ok"] else "fail", rationale="; ".join(r["failed"]) or "as expected")

    @scorer(name="judge")
    def judge_scorer(inputs, outputs):
        key = (inputs["case_id"], inputs["variant"], int(inputs["repeat"])); res = _RESULTS[key]
        if inputs["case_id"] not in judged or not res["spoken"]: return Feedback(name="judge", value=None, rationale="not judged")
        c = cases_by_id[inputs["case_id"]]; bonus = {"on": True, "off": False}.get(c.get("switch"), cfg.welcome_bonus)
        ft = FT.build(FT.apply_switch(c["pack"], bonus)); r = J.judge_script(ft, res["spoken"], cfg); _JUDGED[key] = r
        if "error" in r: return Feedback(name="judge", value=None, rationale=r["error"])
        return [Feedback(name=f"judge_{d}", value=r[d], rationale=r["rationale"]) for d in J.DIMS] + [Feedback(name="judge_unsupported_claims", value=r["n_unsupported"], rationale="; ".join(r["unsupported"]) or "none")]
    return [grounding_scorer, constraints_scorer, expectation_scorer, judge_scorer]


def run_stage(stage: str, cfg: LlmConfig, variants=VARIANTS, only_cases: list | None = None, tag: str | None = None) -> pd.DataFrame:
    spec = STAGES[stage]; cases = testset.load(); by_id = {c["case_id"]: c for c in cases}
    todo = [c for c in cases if c["split"] in spec["splits"] and (only_cases is None or c["case_id"] in only_cases)]
    versions = prompts.register_all(); judged = judge_set(cases, spec["judge"])
    rows = [{"inputs": {"case_id": c["case_id"], "variant": v, "repeat": r}} for c in todo for v in variants for r in range(spec["repeats"][c["split"]])]
    _RESULTS.clear(); _JUDGED.clear(); os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")   # else evaluate() calls predict_fn once more to test it: one extra paid call per stage
    tracking.setup("voice"); generate.client()          # patch the SDK BEFORE the worker threads start, or the first calls go untraced
    with mlflow.start_run(run_name=f"voice-{stage}{'-' + tag if tag else ''}-bonus-{'on' if cfg.welcome_bonus else 'off'}") as run:
        mlflow.set_tags(tracking.common_tags({"stage": stage, "kind": "voice-text", "welcome_bonus": str(cfg.welcome_bonus).lower(), "variants": ",".join(variants)}))
        mlflow.log_params({**cfg.params(), "stage": stage, "n_rows": len(rows), **{f"prompt_{k}": str(v) for k, v in versions.items()}})
        mlflow.genai.evaluate(data=pd.DataFrame(rows), predict_fn=make_predict(by_id, cfg, versions), scorers=make_scorers(by_id, cfg, judged))
        if not _RESULTS: raise RuntimeError("no script was produced: every call of the writer raised (see the traces of this run for the error)")
        df = results_frame(by_id)
        WORK.mkdir(parents=True, exist_ok=True); out = WORK / stage; out.mkdir(parents=True, exist_ok=True)
        path = out / f"scripts{'_' + tag if tag else ''}.csv"; df.to_csv(path, index=False)
        mlflow.log_artifact(str(path), "tables")
        for v, g in df.groupby("variant"):
            mlflow.log_metrics({f"grounding_fail_rate_{v}": float((g.grounded == False).sum() / max(1, g.grounded.notna().sum())), f"all_pass_rate_{v}": float(g.all_pass.mean()),
                                f"failed_status_rate_{v}": float((g.status == "failed").mean())})
        print(f"stage {stage}: {len(df)} scripts, run {run.info.run_id}, table {path}")
    return df


def results_frame(by_id: dict) -> pd.DataFrame:
    rows = []
    for (cid, v, rep), r in sorted(_RESULTS.items()):
        j = _JUDGED.get((cid, v, rep), {}); g = r["grounding"]; c = r["constraints"]
        rows.append({"case_id": cid, "client_id": r["client_id"], "split": r["split"], "variant": v, "repeat": rep, "status": r["status"], "failure": r["failure"], "spoken": r["spoken"],
                     "script_raw": r["script_raw"], "words": c["words"], "grounded": None if g is None else g["passed"], "n_numbers": None if g is None else g["n_numbers"],
                     "n_untraced": None if g is None else g["n_untraced"], "untraced": None if g is None else "; ".join(g["untraced"]), "all_pass": c["all_pass"],
                     "failed_checks": ",".join(k for k, ok in c["checks"].items() if not ok), "expectation_ok": r["expectation"]["ok"], "expectation_failed": "; ".join(r["expectation"]["failed"]),
                     "in_tokens": r["usage"].get("input"), "out_tokens": r["usage"].get("output"), **{f"judge_{d}": j.get(d) for d in J.DIMS}, "judge_mean": j.get("mean_score"),
                     "judge_n_claims": j.get("n_claims"), "judge_unsupported": j.get("n_unsupported"), "judge_unsupported_text": "; ".join(j.get("unsupported", []))})
    return pd.DataFrame(rows)


def expected_calls(stage: str, variants=VARIANTS, only_cases=None) -> dict:
    """What a stage will cost in model calls, counted before it runs (a case without a pack costs nothing)."""
    spec = STAGES[stage]; cases = testset.load(); todo = [c for c in cases if c["split"] in spec["splits"] and c["pack"].get("llm_input") and (only_cases is None or c["case_id"] in only_cases)]
    writer = sum(spec["repeats"][c["split"]] * len(variants) for c in todo); jset = judge_set(cases, spec["judge"])
    judge = sum(spec["repeats"][c["split"]] * len(variants) for c in todo if c["case_id"] in jset)
    return {"writer": writer, "judge": judge}


def pairwise(df: pd.DataFrame, cfg: LlmConfig, cases: list) -> pd.DataFrame:
    """A/B/C compared on the same client and repeat, each pair in both orders; only consistent verdicts count (the others are ties)."""
    by_id = {c["case_id"]: c for c in cases}; rows = []
    base = df[(df.split.isin(["dev", "held_out"])) & (df.repeat == 0) & (df.status == "script")]
    for cid, g in base.groupby("case_id"):
        c = by_id[cid]; ft = FT.build(FT.apply_switch(c["pack"], {"on": True, "off": False}.get(c.get("switch"), cfg.welcome_bonus))); t = g.set_index("variant").spoken.to_dict()
        for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
            if a in t and b in t: rows.append({"case_id": cid, "client_id": c["client_id"], "split": c["split"], "a": a, "b": b, "winner": J.pair_verdict(ft, t[a], t[b], cfg)})
    return pd.DataFrame(rows)


def retest(df: pd.DataFrame, cfg: LlmConfig, cases: list, n: int = 20) -> pd.DataFrame:
    """The judge cannot run at temperature 0: score the same scripts a second time and report how much the answer moves."""
    by_id = {c["case_id"]: c for c in cases}; d = df[df.judge_mean.notna()].copy()
    d["k"] = [testset._key(f"{a}|{b}|{c}") for a, b, c in zip(d.case_id, d.variant, d.repeat)]; d = d.sort_values("k").head(n); rows = []
    for r in d.itertuples():
        c = by_id[r.case_id]; ft = FT.build(FT.apply_switch(c["pack"], {"on": True, "off": False}.get(c.get("switch"), cfg.welcome_bonus))); j = J.judge_script(ft, r.spoken, cfg)
        if "error" in j: continue
        rows.append({"case_id": r.case_id, "variant": r.variant, "repeat": r.repeat, **{f"{k}_1": getattr(r, f"judge_{k}") for k in J.DIMS}, **{f"{k}_2": j[k] for k in J.DIMS},
                     "unsupported_1": r.judge_unsupported, "unsupported_2": j["n_unsupported"]})
    return pd.DataFrame(rows)
