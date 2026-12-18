"""Signal checks on one WAV: rate, duration against what the text should take, clipping, silence at both ends, loudness, peak."""
import re
import subprocess

import numpy as np
import soundfile as sf


def read(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return (x.mean(axis=1) if x.ndim > 1 else x), sr


def frame_db(x, sr, frame_s=0.02):
    n = int(sr * frame_s); m = len(x) // n
    rms = np.sqrt((x[:m * n].reshape(m, n) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms)


def silence_mask(x, sr, below_p95_db=28.0, frame_s=0.02):
    """True where a frame is silent: more than `below_p95_db` under the loud frames (95th percentile of frame level)."""
    db = frame_db(x, sr, frame_s)
    return db < (np.percentile(db, 95) - below_p95_db)


def lufs(path) -> float | None:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"\bI:\s+(-?\d+(?:\.\d+)?)\s+LUFS", r.stderr)
    return float(m[-1]) if m else None


def measure(path, text_words: int, cfg) -> dict:
    x, sr = read(path); dur = len(x) / sr
    sil = silence_mask(x, sr, cfg.audio.silence_db_below_p95); fs = 0.02
    lead = trail = 0.0
    if (~sil).any():
        idx = np.where(~sil)[0]; lead, trail = idx[0] * fs, (len(sil) - 1 - idx[-1]) * fs
    expected = text_words / cfg.target.words_per_minute * 60
    ratio = dur / expected if expected else float("nan")
    return {"sample_rate": sr, "duration_s": round(dur, 2), "expected_s": round(expected, 2), "duration_ratio": round(ratio, 3),
            "clipped_share": float((np.abs(x) >= 0.999).mean()), "peak_dbfs": round(float(20 * np.log10(np.abs(x).max() + 1e-9)), 2),
            "lead_silence_s": round(lead, 2), "trail_silence_s": round(trail, 2), "lufs": lufs(path),
            "duration_off": bool(abs(ratio - 1) > cfg.target.duration_tolerance)}
