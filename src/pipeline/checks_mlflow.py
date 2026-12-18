"""Checks of the MLflow side (needs the experiments to have run).   docker compose run --rm job python -m src.pipeline.checks_mlflow
 parity:*      the store-built frames, the scored table and the logged numbers equal the research record (saved membership, saved L3 table, frozen December record)
 registry:*    three models, alias champion, tags that link a version to its evidence runs
 guard:*       one reader of the test labels; the test experiment has exactly one finished run per rule set; the batch-only models refuse partial input"""
import re, sys
from pathlib import Path
import mlflow, numpy as np, pandas as pd
from src.l1.config import ASOF, DATA
from . import frames, frozen, store, tracking
from ._check import compare, registry
from .config import MODELS, EXPERIMENTS
from .register import latest_run

check, RESULTS = registry()
SAVED = DATA / "outputs"
tracking.setup("models")
C = mlflow.MlflowClient()


@check("parity:segment membership from the store frames = saved research membership (150,230 rows, 5 segments)")
def _():
    from src.l3.build_all import segment_flags_from
    fr = frames.labelled_frame(); mem = pd.read_csv(SAVED / "l1" / "catalogue" / "membership_B.csv.gz")
    assert (mem.client_id.to_numpy() == fr.client_id.to_numpy()).all() and (pd.to_datetime(mem.cutoff_date).dt.strftime("%Y-%m-%d").to_numpy() == fr.as_of_date.to_numpy()).all(), "row order"
    S = segment_flags_from(fr.set_index("client_id"), frozen.rules(), fr.as_of_date.to_numpy())
    bad = {s: int((S[s].to_numpy() != (mem[s].to_numpy() > 0)).sum()) for s in S.columns}; assert sum(bad.values()) == 0, bad


@check("parity:l1-explore-validate run reproduces the frozen record (lifts and intervals, explore and validate)")
def _():
    r = latest_run("explore_validate", {"rules_sha": frozen.rules_sha()}, parents_only=True); assert r is not None, "no run"
    assert r.data.metrics["max_abs_diff_vs_frozen"] == 0.0, r.data.metrics["max_abs_diff_vs_frozen"]
    kids = [x for x in C.search_runs([r.info.experiment_id], f"tags.mlflow.parentRunId = '{r.info.run_id}'")]; assert len(kids) == 5, len(kids)
    assert all(len(C.get_metric_history(k.info.run_id, "month_lift")) == 23 for k in kids), "month-by-month series"


@check("parity:scored table in the store = saved research L3 table (all 37 columns, incl. pilot cell, angle and card)")
def _():
    t = store.read("serving/l3_decision_table", ASOF).drop(columns="as_of_date"); saved = pd.read_csv(SAVED / "l3" / "l3_client_table.csv")
    t = t.replace({"segments": {"": np.nan}})           # a client in no segment: '' in the store, empty (read back as missing) in the CSV
    n = compare(t, saved); assert len(t) == 7392, len(t)


@check("parity:test-month run reproduces the frozen December record; every segment HOLDS")
def _():
    r = latest_run("test", {"rules_sha": frozen.rules_sha(), "kind": "december-reproduction"}); assert r is not None, "no run"
    assert r.data.metrics["max_abs_diff_vs_frozen_record"] == 0.0, r.data.metrics
    assert {v for k, v in r.data.tags.items() if k.startswith("verdict.")} == {"HOLDS"}, {k: v for k, v in r.data.tags.items() if k.startswith("verdict.")}


@check("registry: three models, alias champion, each tagged with its evidence runs and the rule-set sha")
def _():
    for n in MODELS.values():
        mv = C.get_model_version_by_alias(n, "champion"); assert mv.tags.get("rules_sha") == frozen.rules_sha() and mv.tags.get("evidence_l2_fit_run") and mv.tags.get("evidence_explore_validate_run"), (n, mv.tags)


@check("guard: the test labels have one reader (frames.test_frame), called from one place (experiments/test_december.py)")
def _():
    root = Path(__file__).parent; files = {str(p.relative_to(root)): p.read_text() for p in root.rglob("*.py") if p.name not in ("checks.py", "checks_mlflow.py", "_check.py")}
    callers = sorted(f for f, s in files.items() if re.search(r"frames\.test_frame\(", s)); assert callers == ["experiments/test_december.py"], callers
    readers = sorted(f for f, s in files.items() if re.search(r"""(_labelled|store\.read)\(\s*["']labels_test["']""", s)); assert readers == ["frames.py"], readers
    assert "frames.labelled_frame" not in files["experiments/test_december.py"], "the test run must not mix in the explore / validate frame"


@check("guard: the test experiment holds exactly one finished run for this rule set")
def _():
    e = C.get_experiment_by_name(EXPERIMENTS["test"]); n = len(C.search_runs([e.experiment_id], f"attributes.status = 'FINISHED' and tags.rules_sha = '{frozen.rules_sha()}'")); assert n == 1, n


@check("guard: the batch-only models refuse more than one date, duplicated clients and rows out of client order")
def _():
    X = frames.scoring_input(ASOF); cols = ["client_id", "as_of_date"] + frames.RULE_COLS
    for key in ("l1", "l3"):
        m = mlflow.pyfunc.load_model(f"models:/{MODELS[key]}@champion"); d = X if key == "l3" else X[cols]
        for what, bad in (("two dates", d.assign(as_of_date=np.where(np.arange(len(d)) % 2, "2026-01-01", "2025-12-01"))), ("duplicate client", pd.concat([d, d.head(1)], ignore_index=True)),
                          ("not in client order", d.iloc[::-1].reset_index(drop=True))):
            try: m.predict(bad); raise AssertionError(f"{key} accepted {what}")
            except AssertionError: raise
            except Exception as e: assert "one as-of date" in str(e) or "ascending client_id" in str(e) or "ascending" in str(e) or "one as-of" in str(e), (key, what, str(e)[:200])


@check("voice history: prompts and champion in the registry; one replayed run per saved round, metrics equal the saved tables, a second replay adds nothing")
def _():
    from .experiments import voice_history as H
    if not H.EVAL.exists(): return "saved voice evaluation not present (nothing to check)"
    import json
    exp = C.get_experiment_by_name(EXPERIMENTS["voice_history"]); assert exp is not None, "no voice-text-history experiment: run voice_history"
    for rid, r in H.ROUNDS.items():
        runs = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.round = '{rid}' and tags.replayed_from_saved_files = 'true'", output_format="list")
        assert len(runs) == 1, (rid, len(runs))
        t = pd.read_csv(H.EVAL / f"summary{r['sfx']}.csv").set_index("variant"); m = runs[0].data.metrics
        for v in t.index:
            for c in ("grounding_failures", "all_pass_rate", "judge_mean"): assert abs(m[f"{v}_{c}"] - float(t.loc[v, c])) < 1e-9, (rid, v, c)
        assert runs[0].data.tags["winner"] == json.loads((H.EVAL / f"selection{r['sfx']}.json").read_text())["selection"]["winner"]
    sp = C.get_experiment_by_name(EXPERIMENTS["speech_history"]); assert sp is not None, "no voice-speech-history experiment"
    sr = mlflow.search_runs([sp.experiment_id], output_format="list"); assert len(sr) == 1, len(sr)
    s = pd.read_csv(H.SPEECH / "summary.csv").set_index("config")
    assert abs(sr[0].data.metrics["kokoro_plain_wer_phone"] - float(s.loc["kokoro_plain", "wer_phone"])) < 1e-9
    win = json.loads((H.EVAL / "selection_r3.json").read_text())["selection"]["winner"]
    champ = mlflow.genai.load_prompt(f"prompts:/voice_script_{win}@champion"); assert champ is not None
    from src.voice.llm import prompts as P
    for k, n in P.NAMES.items():                                      # every prompt records what the code applies around its text, and the settings are the current ones
        t = mlflow.genai.load_prompt(n).tags; assert t.get("settings_sha") == P.settings_tags()["settings_sha"], (n, t.get("settings_sha"))
        assert t.get("word_cap_bonus_off") and t.get("writer_model") and t.get("bonus_rules_sha"), n
    before = len(mlflow.search_runs([exp.experiment_id], output_format="list")); H.run(); after = len(mlflow.search_runs([exp.experiment_id], output_format="list"))
    assert before == after, f"a second replay added {after - before} run(s)"
    return f"{before} replayed runs; champion voice_script_{win}"


@check("pilot: if arms were assigned, every client holds one arm per pilot, 20% control per cell, only call or control")
def _():
    from src.l3.config import CONTROL_SHARE
    from .pilot import NAME
    if not store.exists(NAME): return "no pilot assigned yet (nothing to check)"
    a = store.read(NAME); assert not a.duplicated(["pilot_id", "client_id"]).any(), "a client holds two arms in one pilot"
    for (pid, wave, cell), g in a.groupby(["pilot_id", "wave", "pilot_cell"]):
        assert (g.arm == "control").sum() == int(round(CONTROL_SHARE * len(g))), (pid, wave, cell)
    assert set(a.arm) <= {"call", "control"} and set(a.pilot_cell) <= {1, 2, 3}
    return f"{len(a):,} assigned clients in {a.pilot_id.nunique()} pilot(s)"


if __name__ == "__main__":
    from ._check import report; sys.exit(report(RESULTS))
