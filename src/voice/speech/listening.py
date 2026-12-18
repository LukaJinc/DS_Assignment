"""Blind listening pack: phone files of a few items for every configuration, shuffled and renamed S01.., a ratings template, and the key kept in the git-ignored work folder.
Nothing here analyses ratings: that happens only after the user has filled the template."""
import csv
import random
import shutil
from pathlib import Path


def build(cfg, work: Path, out: Path, seed: int = 42) -> Path:
    items = cfg.decision.listening_items; ph = work / "audio" / "phone8k"
    pick = []
    for item in items:
        for system in ("kokoro_plain", "kokoro_tuned", "gemini_r1"):
            f = ph / f"{item}_{system}_phone8k.wav"
            if f.exists(): pick.append((item, system, f))
    random.Random(seed).shuffle(pick); out.mkdir(parents=True, exist_ok=True)
    key = []
    for i, (item, system, f) in enumerate(pick, 1):
        sid = f"S{i:02d}"; shutil.copy(f, out / f"{sid}.wav"); key.append({"id": sid, "item": item, "system": system})
    with open(out / "ratings_template.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["id", "naturalness_1to5", "would_accept_on_bank_call_yes_no", "comment"])
        for k in key: w.writerow([k["id"], "", "", ""])
    kp = work / "listening_key.csv"
    with open(kp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "item", "system"]); w.writeheader(); w.writerows(key)
    return kp
