"""Score every rendered file: signal, pacing, pitch, ASR round trip (WER, CER, number spans, phrases, names), predicted quality. One row per (item, system, variant).
Full-band is the ASR floor of the same render: the same words through the same Whisper without the phone line. 'WER relative to the floor' = phone WER - full-band WER."""
import difflib
import json
from pathlib import Path

import pandas as pd

from src.voice.speech import texts as T
from src.voice.speech.metrics import asr, mos, prosody, signal as S


def tail_heard(ref: str, hyp: str, threshold: float, n: int = 6) -> tuple[bool, float]:
    r, h = T.normalise(ref).split(), T.normalise(hyp).split()
    a, b = " ".join(r[-n:]), " ".join(h[-(n + 2):])
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    return ratio >= threshold, round(ratio, 2)


def score_file(path: Path, item: dict, variant: str, cfg, human: dict | None = None) -> tuple[dict, str]:
    ref = T.substitute_name(item["text"]); words = len(T.normalise(ref).split())
    row = {"item": item["id"], "variant": variant, "words": words, **S.measure(path, words, cfg), **prosody.pacing(path, words, cfg), "f0_median_hz": prosody.median_f0(path)}
    hyp = asr.transcribe(path, cfg)
    spans = T.reference_spans(ref); hits = T.span_hits(spans, hyp)
    phrases = T.CRITICAL["phrases"] if item["kind"] == "critical" else {}
    ph = T.phrase_hits(phrases, hyp) if phrases else {}
    names = T.name_hits(T.CRITICAL["names"], hyp) if item["kind"] == "critical" else {}
    ok, ratio = tail_heard(ref, hyp, cfg.decision.tail_ratio)
    row.update({"wer": round(T.wer(ref, hyp), 4), "cer": round(T.cer(ref, hyp), 4), "spans_total": len(spans) + len(ph), "spans_heard": int(sum(hits) + sum(ph.values())),
                "names_total": len(names), "names_heard": sum(v["hit"] for v in names.values()), "tail_heard": ok, "tail_ratio": ratio})
    return row, hyp


def score_all(cfg, items, work: Path, human_dir: Path | None = None) -> pd.DataFrame:
    by_id = {i["id"]: i for i in items}; rows, trans = [], []
    for variant in ("fullband", "phone8k"):
        for p in sorted((work / "audio" / variant).glob("*.wav")):
            item_id, rest = p.stem.split("_", 1); system = rest.rsplit("_", 1)[0]
            if item_id not in by_id: continue
            row, hyp = score_file(p, by_id[item_id], variant, cfg); row["system"] = system; rows.append(row)
            trans.append({"item": item_id, "system": system, "variant": variant, "transcript": hyp})
    df = pd.DataFrame(rows)
    fb = df[df.variant == "fullband"].set_index(["item", "system"])["wer"].rename("wer_floor")
    df = df.join(fb, on=["item", "system"]); df["wer_rel_floor"] = (df["wer"] - df["wer_floor"]).round(4)
    df["family"] = df["system"].map(lambda s: "gemini" if s.startswith("gemini") else s)
    df["truncated"] = (df["duration_ratio"] < 1 - cfg.target.duration_tolerance) | ~df["tail_heard"]
    df["clipped"] = df["clipped_share"] > cfg.decision.clipped_share
    df["glitch"] = df["wer_floor"] > cfg.decision.glitch_wer_fullband
    ev = work.parent.parent.parent / "outputs" if False else None
    work.mkdir(parents=True, exist_ok=True)
    df.to_csv(work / "scores.csv", index=False)
    (work / "transcripts.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in trans))
    return df


def quality_all(work: Path) -> pd.DataFrame:
    """Optional last stage: SQUIM estimates on the phone files, written to quality.csv and joined by the report when present."""
    rows = []
    for p in sorted((work / "audio" / "phone8k").glob("*.wav")):
        item_id, rest = p.stem.split("_", 1); rows.append({"item": item_id, "system": rest.rsplit("_", 1)[0], "variant": "phone8k", **mos.predict(p)})
    df = pd.DataFrame(rows); df.to_csv(work / "quality.csv", index=False); return df
