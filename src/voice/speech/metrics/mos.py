"""Predicted quality, a WEAK signal that never decides anything.
torchaudio SQUIM objective: reference-free estimates of STOI, PESQ and SI-SDR from the audio alone (it is NOT a MOS; the PESQ estimate is the closest to one).
Trained on 16 kHz speech, so 8 kHz phone files are resampled up and may be out of domain. UTMOS is not used: it loads through torch.hub, which runs third-party repository code.
It runs as its own stage (`run quality`, phone files only), never inside scoring. If torchaudio or the SQUIM weights are not available the columns are empty and the reason is stored once."""
_S = {}


def _load():
    if "m" in _S or "err" in _S: return
    try:
        import torchaudio
        _S["m"] = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()
    except Exception as e:                                                  # recorded, not hidden
        _S["err"] = f"{type(e).__name__}: {str(e)[:160]}"


def reason() -> str | None:
    _load(); return _S.get("err")


def predict(path) -> dict:
    _load()
    if "err" in _S: return {"squim_stoi": None, "squim_pesq": None, "squim_si_sdr": None}
    import numpy as np
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    x, sr = sf.read(str(path), dtype="float32")
    t = torch.from_numpy(x if x.ndim == 1 else x.mean(axis=1))[None]
    if sr != 16000: t = torchaudio.functional.resample(t, sr, 16000)
    # 6-second windows, averaged: the model's memory grows quickly with length and a 30 s clip was killed by the container's memory limit
    win = 6 * 16000; parts = [t[:, i:i + win] for i in range(0, t.shape[1], win) if t.shape[1] - i >= 24000]
    parts = parts or [t]; res = []
    for c in parts:
        with torch.no_grad(): res.append([float(v) for v in _S["m"](c)])
    m = np.mean(res, axis=0)
    return {"squim_stoi": round(float(m[0]), 3), "squim_pesq": round(float(m[1]), 2), "squim_si_sdr": round(float(m[2]), 1)}
