"""Pacing and pitch. Pauses are silent runs longer than 300 ms between the first and last speech frame. Median f0 (autocorrelation on voiced frames) is only a check of the 'female' target."""
import numpy as np

from src.voice.speech.metrics import signal as S


def pacing(path, words: int, cfg) -> dict:
    x, sr = S.read(path); fs = 0.02
    sil = S.silence_mask(x, sr, cfg.audio.silence_db_below_p95, fs); dur = len(x) / sr
    if (~sil).sum() == 0: return {"wpm": 0.0, "wpm_articulation": 0.0, "pauses": 0, "pause_mean_s": 0.0, "pause_max_s": 0.0, "longest_run_s": 0.0}
    idx = np.where(~sil)[0]; core = sil[idx[0]: idx[-1] + 1]
    pauses, runs, cur_p, cur_r = [], [], 0, 0
    for s in core:
        if s: cur_p += 1; (runs.append(cur_r), None) if cur_r else None; cur_r = 0
        else: cur_r += 1; (pauses.append(cur_p), None) if cur_p else None; cur_p = 0
    if cur_r: runs.append(cur_r)
    pauses = [p * fs for p in pauses if p * fs > cfg.audio.pause_min_s]
    speech_s = (~sil).sum() * fs
    return {"wpm": round(words / dur * 60, 1), "wpm_articulation": round(words / speech_s * 60, 1), "pauses": len(pauses),
            "pause_mean_s": round(float(np.mean(pauses)), 2) if pauses else 0.0, "pause_max_s": round(max(pauses), 2) if pauses else 0.0,
            "longest_run_s": round(max(runs) * fs, 2) if runs else 0.0}


def median_f0(path, lo=70, hi=400) -> float | None:
    x, sr = S.read(path)
    n, hop = int(0.04 * sr), int(0.02 * sr); db = S.frame_db(x, sr, 0.02); thr = np.percentile(db, 95) - 20
    f0s = []
    for i in range(0, len(x) - n, hop):
        k = min(i // hop, len(db) - 1)
        if db[k] < thr: continue
        f = x[i:i + n] - x[i:i + n].mean(); ac = np.correlate(f, f, "full")[n - 1:]
        if ac[0] <= 0: continue
        a, b = int(sr / hi), int(sr / lo); lag = a + int(np.argmax(ac[a:b]))
        if ac[lag] / ac[0] > 0.35: f0s.append(sr / lag)
    return round(float(np.median(f0s)), 1) if len(f0s) >= 10 else None
