"""Orchestration.   python -m src.pipeline.cli voice_text --stage dev|full [--welcome-bonus on|off] [--variants A,B,C] [--yes]
                    python -m src.pipeline.cli voice_eval   (analysis, figure, selection, champion alias, finished scripts)

`full` counts its model calls first and refuses to start above 200 unless --yes is given (the user's cost rule). Nothing here is part of bootstrap or the daily DAG."""
import json
import sys
import pandas as pd
import mlflow
from src.pipeline import tracking
from . import analysis, calibrate, evaluate, prompts, testset
from .config import LlmConfig, WORK, SCRIPTS, VARIANTS

CALL_LIMIT = 200


def plan(stage: str, variants) -> dict:
    est = evaluate.expected_calls(stage, variants); total = est["writer"] + est["judge"]
    if stage == "full":
        cases = testset.load(); ids = [c["case_id"] for c in cases if c["split"] in ("held_out", "edge") and c["pack"].get("llm_input")]
        p = evaluate.expected_calls("full", ["Bp"], ids); est["paraphrase"] = p["writer"] + p["judge"]
        est["pairwise"] = 6 * 3 * 2; est["retest"] = 20; total += est["paraphrase"] + est["pairwise"] + est["retest"]
    est["total"] = total
    return est


def run(stage: str, cfg: LlmConfig, variants=VARIANTS, yes=False, only_cases=None):
    est = plan(stage, variants); print("expected model calls:", json.dumps(est))
    if est["total"] > CALL_LIMIT and not yes:
        sys.exit(f"{est['total']} calls is above {CALL_LIMIT}: rerun with --yes once the cost has been approved")
    df = evaluate.run_stage(stage, cfg, variants, only_cases=only_cases)
    if stage != "full": return df
    cases = testset.load(); ids = [c["case_id"] for c in cases if c["split"] in ("held_out", "edge") and c["pack"].get("llm_input")]
    dfp = evaluate.run_stage("full", cfg, ["Bp"], only_cases=ids, tag="paraphrase")
    tracking.setup("voice")
    with mlflow.start_run(run_name="voice-full-extras"):
        mlflow.set_tags({"stage": "full", "kind": "voice-text-extras"}); mlflow.log_params(cfg.params())
        pw = evaluate.pairwise(df, cfg, cases); rt = evaluate.retest(df, cfg, cases)
        out = WORK / "full"; pw.to_csv(out / "pairwise.csv", index=False); rt.to_csv(out / "retest.csv", index=False)
        mlflow.log_artifact(str(out / "pairwise.csv"), "tables"); mlflow.log_artifact(str(out / "retest.csv"), "tables")
    calibrate.make_template(df, cases, cfg)
    return df


def rerun(cfg: LlmConfig, yes=False, tag="r2", paraphrase=True, main=True):
    """Round 2: the held-out, edge and extended cases (and the paraphrase of B on held-out + edge) after the checker and prompt-wording changes of round 1's review.
    Round 1 files stay untouched; pairwise and retest are not repeated."""
    cases = testset.load(); ids = [c["case_id"] for c in cases if c["split"] in ("held_out", "edge", "extended") and c["pack"].get("llm_input")]
    sub = [i for i in ids if next(c for c in cases if c["case_id"] == i)["split"] != "extended"]
    est = {"main": sum(evaluate.expected_calls("full", VARIANTS, ids).values()) if main else 0, "paraphrase": sum(evaluate.expected_calls("full", ["Bp"], sub).values())}; est["paraphrase"] = est["paraphrase"] if paraphrase else 0; est["total"] = est["main"] + est["paraphrase"]
    print("expected model calls:", json.dumps(est))
    if est["total"] > CALL_LIMIT and not yes: sys.exit(f"{est['total']} calls is above {CALL_LIMIT}: rerun with --yes once the cost has been approved")
    if main: evaluate.run_stage("full", cfg, VARIANTS, only_cases=ids, tag=tag)
    if paraphrase: evaluate.run_stage("full", cfg, ["Bp"], only_cases=sub, tag=f"{tag}_paraphrase")


def analyse(cfg: LlmConfig, tag: str = ""):
    """tag '' = round 1 (full stage files); tag 'r2' = the rerun. Round 2 has no pairwise or retest files."""
    sfx = f"_{tag}" if tag else ""; out = WORK / "full"; df = pd.read_csv(out / f"scripts{sfx}.csv"); dfp = pd.read_csv(out / f"scripts{sfx}_paraphrase.csv") if (out / f"scripts{sfx}_paraphrase.csv").exists() else pd.DataFrame()
    df["grounded"] = df.grounded.map({True: True, False: False, "True": True, "False": False}); 
    table = analysis.variant_table(df); rates = analysis.check_rates(df); sel = analysis.select(table)
    sens = analysis.sensitivity(df, dfp) if len(dfp) else None
    pw = pd.read_csv(out / "pairwise.csv") if (not tag and (out / "pairwise.csv").exists()) else pd.DataFrame(); rt = pd.read_csv(out / "retest.csv") if (not tag and (out / "retest.csv").exists()) else pd.DataFrame()
    selftest = __import__("src.voice.llm.metrics.selftest", fromlist=["x"])
    table.to_csv(out / f"summary{sfx}.csv"); rates.to_csv(out / f"check_rates{sfx}.csv"); analysis.pair_table(pw).to_csv(out / f"pairs{sfx}.csv", index=False)
    (out / f"selection{sfx}.json").write_text(json.dumps({"selection": sel, "sensitivity": sens, "retest": analysis.retest_summary(rt)}, indent=1, default=str))
    analysis.figure(table, out / f"figure{sfx}.png")
    lab = LABELING_PATH()
    cal = calibrate.compute(pd.read_csv(lab), df) if lab.exists() and pd.read_csv(lab).relevance.notna().any() else {"status": "uncalibrated: labels_template.csv is not filled in"}
    (out / f"calibration{sfx}.json").write_text(json.dumps(cal, indent=1))
    tracking.setup("voice")
    with mlflow.start_run(run_name=f"voice-analysis{sfx}"):
        mlflow.set_tags({"kind": "voice-text-analysis", "winner": str(sel["winner"]), "judge": cfg.judge_model, "calibration": cal["status"]})
        for v, r in table.iterrows():
            mlflow.log_metrics({f"{v}_{k}": float(r[k]) for k in ("grounding_failures", "all_pass_rate", "judge_mean", "trace_rate") if pd.notna(r[k])})
        for f in (f"summary{sfx}.csv", f"check_rates{sfx}.csv", f"pairs{sfx}.csv", f"selection{sfx}.json", f"calibration{sfx}.json", f"figure{sfx}.png"): mlflow.log_artifact(str(out / f), "analysis")
        if sel["winner"]:
            versions = prompts.register_all()
            mlflow.genai.set_prompt_alias(prompts.NAMES[sel["winner"]], "champion", versions[sel["winner"]])
    if sel["winner"]:
        dev = pd.read_csv(WORK / "dev" / "scripts.csv") if tag and (WORK / "dev" / "scripts.csv").exists() else pd.DataFrame()      # round 2 has no dev rows: take them from the latest dev stage (same prompts)
        write_scripts(pd.concat([df, dev[dev.split == "dev"]]) if len(dev) else df, sel["winner"], cfg)
    print(json.dumps({"selection": sel, "calibration": cal["status"]}, indent=1, default=str)); return table, sel


def LABELING_PATH():
    from .config import LABELING
    return LABELING / "labels_template.csv"


def write_scripts(df: pd.DataFrame, variant: str, cfg: LlmConfig):
    """The finished scripts of the winning variant for the dev and held-out demo clients (repeat 0), labelled with client ids: the deliverable that speech takes next."""
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    for r in df[(df.variant == variant) & (df.repeat == 0) & df.split.isin(["dev", "held_out"]) & (df.status == "script")].itertuples():
        (SCRIPTS / f"{r.client_id}.txt").write_text(r.spoken + "\n")
        (SCRIPTS / f"{r.client_id}.json").write_text(json.dumps({"client_id": int(r.client_id), "case_id": r.case_id, "split": r.split, "variant": variant, "model": cfg.model, "welcome_bonus": cfg.welcome_bonus,
                                                                  "script_with_placeholders": r.script_raw, "spoken": r.spoken, "grounded": bool(r.grounded), "all_checks_pass": bool(r.all_pass)}, indent=1) + "\n")
