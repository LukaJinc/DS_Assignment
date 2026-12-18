"""One entrypoint per step (compose, Airflow and a plain terminal call the same thing):
    python -m src.pipeline.cli etl --backfill | --as-of 2026-02-01[,..]  [--only clean,spine,features,labels] [--blocks profile,..] [--force]
    python -m src.pipeline.cli check_freshness --backfill | --as-of ...      exit code 0 = up to date, 1 = something is stale or missing
    python -m src.pipeline.cli explore_validate | l2_fit | register | score [--as-of D] | test_december     the MLflow steps (see src/pipeline/experiments)
    python -m src.pipeline.cli voice_history [--force]                         replay the saved voice-bot evaluation into MLflow (prompts, rounds, speech); no API key, part of bootstrap
    python -m src.pipeline.cli export_l3 [--as-of D]                           write the scored decision table of the store to the CSV the voice steps read
    python -m src.pipeline.cli voice_text --stage dev|full [--welcome-bonus on|off] [--yes]   write scripts with Claude Sonnet 5.5 and score them (costs API calls; never part of bootstrap)
    python -m src.pipeline.cli voice_eval                                     analysis, figure, selection and the champion alias of the voice prompts
    python -m src.pipeline.cli pilot_assign --pilot-id ID [--as-of D] [--wave W]   decide call / control once per client (append-only; never part of bootstrap or the daily job)
    python -m src.pipeline.cli bootstrap                                      everything above in order: what a reviewer runs"""
import argparse, sys
import pandas as pd
from src.l1.config import CUTOFFS
from . import etl, state


def dates(a):
    if a.backfill: return list(CUTOFFS)
    if a.as_of: return [pd.Timestamp(x) for x in a.as_of.split(",")]
    sys.exit("give --backfill or --as-of YYYY-MM-DD[,YYYY-MM-DD]")


MLFLOW_STEPS = ["explore_validate", "l2_fit", "register", "score", "test_december"]
EXTRA = ["ping", "bootstrap"]


def mlflow_step(name, as_of=None):
    """Imported on demand: the store steps above must not need MLflow."""
    import importlib
    from . import etl
    etl.use_store_as_clean_source()                       # Layer 2 reads the clean tables from the store
    mod = importlib.import_module(f"src.pipeline.experiments.{name}") if name != "register" else importlib.import_module("src.pipeline.register")
    return mod.run(as_of) if name == "score" else mod.run()


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in MLFLOW_STEPS + EXTRA:
        p = sub.add_parser(name)
        if name == "score": p.add_argument("--as-of", default="2026-01-01")
        if name == "bootstrap": p.add_argument("--force", action="store_true", help="rerun steps whose evidence already exists")
    p = sub.add_parser("voice_text"); p.add_argument("--stage", choices=["dev", "full"], required=True); p.add_argument("--welcome-bonus", choices=["on", "off"]); p.add_argument("--variants", default="A,B,C")
    p.add_argument("--cases"); p.add_argument("--yes", action="store_true", help="the model calls of this stage have been approved (needed above 200 calls)")
    p = sub.add_parser("voice_eval"); p.add_argument("--tag", default="", help="r2 = the rerun")
    p = sub.add_parser("voice_rerun"); p.add_argument("--yes", action="store_true"); p.add_argument("--no-paraphrase", action="store_true"); p.add_argument("--only-paraphrase", action="store_true"); p.add_argument("--tag", default="r2")
    p = sub.add_parser("voice_history"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("export_l3"); p.add_argument("--as-of", default="2026-01-01")
    p = sub.add_parser("pilot_assign"); p.add_argument("--pilot-id", required=True); p.add_argument("--as-of", default="2026-01-01"); p.add_argument("--wave")
    for name in ("etl", "check_freshness"):
        p = sub.add_parser(name); p.add_argument("--backfill", action="store_true"); p.add_argument("--as-of")
        if name == "etl": p.add_argument("--only"); p.add_argument("--blocks"); p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("voice_text", "voice_eval", "voice_rerun"):
        from src.voice.llm import run as vrun
        from src.voice.llm.config import LlmConfig
        cfg = LlmConfig.load(welcome_bonus=getattr(a, "welcome_bonus", None))
        if a.cmd == "voice_text": vrun.run(a.stage, cfg, a.variants.split(","), yes=a.yes, only_cases=a.cases.split(",") if a.cases else None)
        elif a.cmd == "voice_rerun": vrun.rerun(cfg, yes=a.yes, tag=a.tag, paraphrase=not a.no_paraphrase, main=not a.only_paraphrase)
        else: vrun.analyse(cfg, a.tag)
        return
    if a.cmd == "voice_history":
        from .experiments import voice_history; voice_history.run(a.force); return
    if a.cmd == "export_l3":
        from . import export; export.run(a.as_of); return
    if a.cmd == "pilot_assign":
        from . import pilot; pilot.run(a.as_of, a.pilot_id, a.wave); return
    if a.cmd in MLFLOW_STEPS: mlflow_step(a.cmd, getattr(a, "as_of", None)); return
    if a.cmd == "ping": from . import tracking; print("MLflow reachable at", tracking.ping()); return
    if a.cmd == "bootstrap": return bootstrap(force=a.force)
    ds = dates(a)
    if a.cmd == "etl":
        c = etl.run(ds, force=a.force, only=a.only.split(",") if a.only else None, blocks=a.blocks.split(",") if a.blocks else None)
    else:
        c = state.check(ds)
    s = state.write_status(c); print(c.status.value_counts().to_string()); print("UP_TO_DATE" if s["up_to_date"] else f"NOT UP TO DATE: {s['stale']}")
    sys.exit(0 if s["up_to_date"] else 1)


def _done(step: str, sha: str, src: str, as_of: str = "2026-01-01"):
    """Evidence that a step already ran for these rules on this data in this tracking store (None = it has not)."""
    from .register import latest_run
    from . import frozen
    if step == "explore_validate": return latest_run("explore_validate", {"rules_sha": sha, "store.source_fp": src}, parents_only=True)
    if step == "l2_fit": return latest_run("l2", {"store.source_fp": src})
    if step == "score":
        import mlflow
        try: v = mlflow.MlflowClient().get_model_version_by_alias("l3_decision_table", "champion").version
        except Exception: return None
        return latest_run("scoring", {"as_of": as_of, "model_version": v, "store.source_fp": src})
    if step == "test_december":
        from .experiments.test_december import opened
        return opened(sha)
    if step == "register":
        import mlflow
        ev, fit = latest_run("explore_validate", {"rules_sha": sha}, parents_only=True), latest_run("l2")
        try: mv = mlflow.MlflowClient().get_model_version_by_alias("l3_decision_table", "champion")
        except Exception: return None
        return mv if ev and fit and mv.tags.get("evidence_explore_validate_run") == ev.info.run_id and mv.tags.get("evidence_l2_fit_run") == fit.info.run_id and mv.tags.get("rules_sha") == sha else None


def bootstrap(force=False):
    """Cold start, safe to repeat: the store, then every experiment and the registered models, in the order they depend on each other. A step whose evidence
    already exists for these frozen rules and this data in this tracking store is skipped (--force reruns it); the test month is never opened twice."""
    from . import frozen, state, tracking
    for step in (["etl", "--backfill"], ["check_freshness", "--backfill"]):
        try: main(step)
        except SystemExit as e:
            if e.code: raise
    print("tracking:", tracking.ping()); sha = frozen.rules_sha(); src = state.source_fingerprint()
    for name in MLFLOW_STEPS:
        found = _done(name, sha, src)
        if found is not None and not (force and name != "test_december"):
            print(f"\n===== {name}: already done for rules {sha} on this data in this store, skipped =====")
            continue
        print(f"\n===== {name} ====="); mlflow_step(name, "2026-01-01")
    print("\n===== voice_history (replay of the saved voice-bot evaluation; no API call) =====")
    try:
        from .experiments import voice_history; voice_history.run(force)
    except Exception as e:                                  # the voice replay must never stop the research part of a bootstrap
        print(f"voice_history failed ({type(e).__name__}: {str(e)[:300]}); the rest of the bootstrap is unaffected. Retry: python -m src.pipeline.cli voice_history")
    print(f"\nbootstrap complete: experiments and models are in {tracking.tracking_uri()}")


if __name__ == "__main__":
    main()
