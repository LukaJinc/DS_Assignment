"""ASR round trip with local faster-whisper. Temperature 0 and no conditioning on previous text, so the same audio always gives the same transcript."""
from pathlib import Path
_M = {}
MODEL_FACTORY = None       # tests / dry runs may put a stand-in here


def model(cfg):
    if MODEL_FACTORY is not None: return MODEL_FACTORY(cfg)
    if "m" not in _M:
        from faster_whisper import WhisperModel
        w = cfg.whisper
        _M["m"] = WhisperModel(w.model, device="cpu", compute_type=w.compute_type, download_root=w.download_root, cpu_threads=w.cpu_threads)
    return _M["m"]


def load_16k(path):
    """WAV -> mono float32 at 16 kHz. Done here instead of letting faster-whisper decode the file, because its decoder needs a newer PyAV than the one installed."""
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32"); x = x if x.ndim == 1 else x.mean(axis=1)
    if sr != 16000: g = gcd(16000, sr); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    return np.ascontiguousarray(x)


def _cache_file(path, cfg):
    import hashlib
    from src.voice.speech import config as C
    w = cfg.whisper; h = hashlib.sha256(Path(path).read_bytes())
    h.update(f"{w.model}|{w.compute_type}|{w.beam_size}".encode())
    d = C.work_dir(cfg) / "asr_cache"; d.mkdir(parents=True, exist_ok=True)
    return d / f"{h.hexdigest()}.txt"


def transcribe(path, cfg) -> str:
    """Cached by the audio bytes and the model settings: a rerun that changes only the metrics never repeats Whisper."""
    f = _cache_file(path, cfg)
    if f.exists(): return f.read_text()
    text = _transcribe(path, cfg); f.write_text(text); return text


def _transcribe(path, cfg) -> str:
    segs, _ = model(cfg).transcribe(load_16k(path), language="en", beam_size=cfg.whisper.beam_size, temperature=0.0, condition_on_previous_text=False, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()
