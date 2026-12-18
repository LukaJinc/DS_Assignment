"""Replay of the voice-bot evaluation history into MLflow. No API key, no model call, no cost.

`bootstrap` rebuilds layers 1 to 3 from the raw files, but the script writer and the speech comparison were run once, on the author's machine, and
cost API calls. Their results are saved in the repository (outputs/voice/eval, outputs/voice/speech_eval). This step puts them where a reviewer
looks for experiments:

  * the prompts A, B, C, the paraphrase, the judge and the pair judge in the Prompt Registry (idempotent: a new version only when the text changed),
    and the alias `champion` on the winner of the last round (only if nobody set it yet);
  * experiment voice-text-history: one run per round (replay-r1, r2, r3) with the variant table as metrics and the saved files as artifacts, plus a run
    for the judge-against-reviewer comparison;
  * experiment voice-speech-history: one run with the Kokoro / Gemini table and the operational table.

Every run is tagged `replayed_from_saved_files=true` and carries the sha256 of the files it was built from: these are NOT live runs and there are no
traces (a trace cannot be rebuilt from tables). A live rerun (`voice_text`, `voice_eval`, `speech.run`) writes to voice-text-generation and the
speech output folders. Running this step twice changes nothing: a run whose content hash is already in the experiment is skipped.

    python -m src.pipeline.cli voice_history [--force]
"""
import hashlib, json
from pathlib import Path
import mlflow
import pandas as pd
from src.l1.config import ROOT
from .. import tracking

EVAL = ROOT / "outputs" / "voice" / "eval"
SPEECH = ROOT / "outputs" / "voice" / "speech_eval"
LABELS = ROOT / "outputs" / "voice" / "labeling"
REPORT = "reports/voice_text_eval.md"

# What changed between the rounds, as written in the report (sfx = file suffix of the saved tables).
ROUNDS = {
    "r1": dict(sfx="", word_cap=90, prompt_length_target="none", change="first full run (336 model calls); word cap 90",
               extra=["pairwise.csv", "retest.csv", "scripts_paraphrase.csv"]),
    "r2": dict(sfx="_r2", word_cap=90, prompt_length_target="75 (prompt B)", change="checker no longer reads 'it might interest you' as an interest rate; length target added to prompt B",
               extra=["scripts_r2_paraphrase.csv"]),
    "r3": dict(sfx="_r3", word_cap=100, prompt_length_target="85 (prompt B)", change="word cap raised to 100 (115 with the bonus switch on), prompt target 85", extra=[]),
}
CORE = ["summary{s}.csv", "check_rates{s}.csv", "pairs{s}.csv", "selection{s}.json", "calibration{s}.json", "figure{s}.png", "scripts{s}.csv"]
VARIANT_METRICS = ["scripts_grounding", "grounding_failures", "numbers", "numbers_untraced", "trace_rate", "all_pass_rate", "words_mean", "relevance",
                   "personalisation", "clarity", "tone", "judge_mean", "judge_clients"]
SPEECH_METRICS = ["files", "spans", "span_accuracy_phone", "wer_phone", "wer_fullband", "wer_rel_floor", "cer_phone", "wpm", "duration_ratio", "truncated", "clipped", "glitch", "f0_median_hz"]
OPERATIONAL_METRICS = ["renders", "characters", "latency_mean_s", "latency_p95_s", "audio_s", "rtf_mean", "api_calls"]


def _sha(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files): h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _known(exp_key: str, sha: str) -> bool:
    exp = mlflow.get_experiment_by_name(tracking.EXPERIMENTS[exp_key])
    return exp is not None and len(mlflow.search_runs([exp.experiment_id], filter_string=f"tags.content_sha = '{sha}'", max_results=1)) > 0


def _log_files(files: list[Path], folder: str):
    for f in files: mlflow.log_artifact(str(f), folder)


def _metrics(prefix: str, row: pd.Series, cols: list[str]) -> dict:
    return {f"{prefix}_{c}": float(row[c]) for c in cols if c in row.index and pd.notna(row[c])}


def _prompts() -> dict:
    """Registry entries for the six prompts; the champion alias goes on the winner of the last round unless it is already set."""
    from src.voice.llm import prompts
    versions = prompts.register_all("voice prompts (history replay)")
    winner = json.loads((EVAL / "selection_r3.json").read_text())["selection"]["winner"]
    name = prompts.NAMES[winner]
    try: mlflow.genai.load_prompt(f"prompts:/{name}@champion"); had = True
    except Exception: had = False
    if not had: mlflow.genai.set_prompt_alias(name, "champion", versions[winner])
    print(f"  prompts: {len(versions)} in the registry; champion = {name} v{versions[winner]}" + (" (already set, left as it was)" if had else ""))
    return {"versions": versions, "winner": winner}


def _text_rounds(force: bool) -> int:
    tracking.setup("voice_history"); made = 0
    for rid, r in ROUNDS.items():
        files = [EVAL / n.format(s=r["sfx"]) for n in CORE] + [EVAL / n for n in r["extra"]]
        missing = [f.name for f in files if not f.exists()]
        if missing: print(f"  {rid}: saved files missing ({', '.join(missing)}), skipped"); continue
        sha = _sha(files)
        if not force and _known("voice_history", sha): print(f"  {rid}: already replayed (content {sha}), skipped"); continue
        table = pd.read_csv(EVAL / f"summary{r['sfx']}.csv").set_index("variant"); sel = json.loads((EVAL / f"selection{r['sfx']}.json").read_text())["selection"]
        with mlflow.start_run(run_name=f"replay-{rid}"):
            mlflow.set_tags({"kind": "voice-text-history", "replayed_from_saved_files": "true", "content_sha": sha, "round": rid, "winner": str(sel["winner"]),
                             "source": f"outputs/voice/eval ({REPORT})", "writer": "claude-sonnet-5-5", "judge": "claude-opus-5-5", "what_changed": r["change"],
                             "note": "numbers from the saved tables of the author's run; no trace exists for a replayed run"})
            mlflow.log_params({"word_cap": r["word_cap"], "prompt_length_target": r["prompt_length_target"], "variants": ",".join(table.index)})
            for v, row in table.iterrows(): mlflow.log_metrics(_metrics(v, row, VARIANT_METRICS))
            _log_files(files, "analysis")
        made += 1; print(f"  {rid}: replayed ({len(table)} variants, winner {sel['winner']}, content {sha})")
    cal = EVAL / "calibration_agent_labels.json"; labels = LABELS / "labels_expert_agent.csv"
    if cal.exists() and labels.exists():
        files = [cal, labels]; sha = _sha(files)
        if not force and _known("voice_history", sha): print(f"  judge check: already replayed (content {sha}), skipped")
        else:
            d = json.loads(cal.read_text())
            with mlflow.start_run(run_name="replay-judge-vs-reviewer"):
                mlflow.set_tags({"kind": "voice-judge-calibration", "replayed_from_saved_files": "true", "content_sha": sha, "provenance": d["provenance"][:250], "status": d["status"][:250]})
                mlflow.log_metrics({k: float(v) for k, v in d.items() if k.startswith("weighted_kappa") and v is not None} | {"n_scripts": float(d["n"])})
                _log_files(files, "analysis")
            made += 1; print(f"  judge check: replayed (content {sha})")
    return made


def _speech(force: bool) -> int:
    files = [SPEECH / n for n in ("summary.csv", "operational.csv", "selection.json", "scores.csv", "figure.png")]
    missing = [f.name for f in files if not f.exists()]
    if missing: print(f"  speech: saved files missing ({', '.join(missing)}), skipped"); return 0
    tracking.setup("speech_history"); sha = _sha(files)
    if not force and _known("speech_history", sha): print(f"  speech: already replayed (content {sha}), skipped"); return 0
    summ = pd.read_csv(SPEECH / "summary.csv").set_index("config"); ops = pd.read_csv(SPEECH / "operational.csv").set_index("family"); sel = json.loads((SPEECH / "selection.json").read_text())
    with mlflow.start_run(run_name="replay-speech"):
        mlflow.set_tags({"kind": "voice-speech-history", "replayed_from_saved_files": "true", "content_sha": sha, "winner": str(sel["winner"]), "source": "outputs/voice/speech_eval (reports/voice_speech_eval.md)",
                         "matched_items": ",".join(sel.get("matched_items", [])), "note": "rule applied on the four texts both engines have (amended before any score was read); gap is one number span"})
        mlflow.log_params({"engines": "kokoro-82m (af_heart), gemini-3.8-flash-tts (Sulafat)", "phone_chain": "300-3400 Hz, 8 kHz, G.711 mu-law", "asr": "faster-whisper small.en int8 greedy"})
        for c, row in summ.iterrows(): mlflow.log_metrics(_metrics(c, row, SPEECH_METRICS))
        for f, row in ops.iterrows(): mlflow.log_metrics(_metrics(f"ops_{f}", row, OPERATIONAL_METRICS))
        _log_files(files + [SPEECH / "gemini_spread.csv", SPEECH / "docs_provenance.csv"], "analysis")
    print(f"  speech: replayed (winner {sel['winner']}, content {sha})"); return 1


def run(force: bool = False):
    if not EVAL.exists():
        print(f"voice history: {EVAL} not found (the saved evaluation is part of the repository's outputs/ folder): skipped"); return None
    tracking.setup("voice_history")
    print("voice history (replayed from saved files, no API call):")
    info = _prompts(); n = _text_rounds(force) + _speech(force)
    print(f"voice history done: {n} run(s) written in {tracking.tracking_uri()}"); return info
