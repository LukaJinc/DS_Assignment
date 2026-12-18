"""python -m src.voice.speech.run <stage> [--yes] [--only kokoro|gemini|<system>] [--fake] [--asr-model tiny.en]
stages: plan (counts, no render) | render | process | score | quality (optional, SQUIM) | report | listening | all (without quality)
--fake runs the whole chain against the stand-in servers into a separate work folder and writes nothing tracked (a harness test, never a result)."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.voice.speech import cache as K
from src.voice.speech import config as C
from src.voice.speech import listening, render, report, score, texts
from src.voice.speech.metrics import operational


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["plan", "render", "process", "score", "quality", "report", "listening", "all"])
    ap.add_argument("--yes", action="store_true"); ap.add_argument("--only", nargs="*"); ap.add_argument("--items", nargs="*", help="restrict to these item ids, e.g. 47 critical"); ap.add_argument("--fake", action="store_true"); ap.add_argument("--asr-model")
    a = ap.parse_args(argv); cfg = C.load()
    fake = None
    if a.fake:
        from src.voice.speech import fake_tts, kokoro_tts
        import os
        cfg.raw()["paths"]["work"] = "speech_fake"; fake = fake_tts.FakeGemini(); os.environ["GEMINI_BASE_URL"] = fake.url; os.environ["GOOGLE_API_KEY"] = "standin-not-a-key"
        kokoro_tts.PIPELINE_FACTORY = fake_tts.fake_kokoro_factory()
        cfg.raw()["gemini"]["min_interval_s"] = 0.0
    if a.asr_model: cfg.raw()["whisper"]["model"] = a.asr_model
    work = C.work_dir(cfg); cache = K.Cache(work)
    items = texts.load_items(C.repo_path(cfg.paths.scripts))
    if a.items: items = [i for i in items if i["id"] in a.items]
    out_eval = (work / "out") if a.fake else C.repo_path(cfg.paths.eval); out_audio = (work / "out" / "audio") if a.fake else C.repo_path(cfg.paths.audio)
    for d in (out_eval, out_audio): d.mkdir(parents=True, exist_ok=True)
    st = [a.stage] if a.stage != "all" else ["render", "process", "score", "report", "listening"]
    try:
        for s in st:
            if s == "plan": print(json.dumps(render.plan(cfg, items, cache, a.only)))
            elif s == "render": print("render", json.dumps(render.render_all(cfg, items, cache, a.yes, a.only)))
            elif s == "process": print("process", len(render.process_all(cfg, items, cache, work, a.only)), "files")
            elif s == "score": df = score.score_all(cfg, items, work); print("score", len(df), "rows")
            elif s == "quality": print("quality", len(score.quality_all(work)), "files (SQUIM, phone only)")
            elif s == "report": _report(cfg, work, cache, out_eval, out_audio, a.fake)
            elif s == "listening": print("listening key:", listening.build(cfg, work, out_eval / "listening"))
    finally:
        if fake: fake.close()


def _report(cfg, work, cache, out_eval: Path, out_audio: Path, fake: bool):
    df = pd.read_csv(work / "scores.csv")
    if (work / "quality.csv").exists(): df = df.merge(pd.read_csv(work / "quality.csv"), on=["item", "system", "variant"], how="left")
    m = report.matched(df); sel = report.select(m, cfg); summ = report.summary(m); sel["matched_items"] = sorted(m.item.unique().tolist())
    df.to_csv(out_eval / "scores.csv", index=False); summ.to_csv(out_eval / "summary.csv", index=False); report.spread(df).to_csv(out_eval / "gemini_spread.csv", index=False)
    report.summary(df).to_csv(out_eval / "summary_all_items.csv", index=False)
    (out_eval / "selection.json").write_text(json.dumps(sel, indent=2)); report.figure(m, out_eval / "figure.png")
    shutil.copy(work / "transcripts.jsonl", out_eval / "transcripts.jsonl")
    dur = {(r.item, r.system): r.duration_s for r in df[df.variant == "fullband"].itertuples()}
    op = operational.from_log(cache.log_rows(), dur)
    if len(op): op.to_csv(out_eval / "operational.csv", index=False)
    operational.docs_table(cfg).to_csv(out_eval / "docs_provenance.csv", index=False)
    ph = work / "audio" / "phone8k"; fb = work / "audio" / "fullband"
    for f in ph.glob("*.wav"): shutil.copy(f, out_audio / f.name)                                   # phone versions of all renders are tracked
    if sel["winner"]:
        for f in fb.glob("*.wav"):
            system = f.stem.split("_", 1)[1].rsplit("_", 1)[0]
            if (system.startswith("gemini") and sel["winner"] == "gemini") or system == sel["winner"]: shutil.copy(f, out_audio / f.name)   # full-band of the winner only
    print(summ.to_string(index=False)); print(json.dumps(sel, indent=2))


if __name__ == "__main__": main()
