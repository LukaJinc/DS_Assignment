"""Audio chain with ffmpeg: loudness to about -16 LUFS, mono, and the phone version (300-3400 Hz band, 8 kHz, G.711 mu-law round trip).
Order for the phone copy: full-band (already loudness-normalised) -> band-limit and resample to 8 kHz -> loudness again at 8 kHz -> mu-law encode -> decode back to 16-bit PCM.
The codec is the last step, so what the ASR and the listener get is what a phone line would deliver."""
import io
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path


def _run(args: list[str]) -> str:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", *args], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError("ffmpeg failed: " + r.stderr[-400:])
    return r.stderr


def wrap_pcm(raw: bytes, rate: int = 24000, channels: int = 1, width: int = 2) -> bytes:
    """Headerless 16-bit little-endian PCM (what audio/l16 returns) -> WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w: w.setnchannels(channels); w.setsampwidth(width); w.setframerate(rate); w.writeframes(raw)
    return buf.getvalue()


def loudnorm(src: Path, dst: Path, cfg, rate: int | None = None) -> dict:
    """Two-pass loudnorm (measure, then apply linearly). Output mono 16-bit PCM at `rate` (loudnorm itself resamples to 192 kHz, so -ar is always set)."""
    a = cfg.audio
    pre = f"loudnorm=I={a.target_lufs}:TP={a.true_peak_db}:LRA={a.loudness_range}"
    err = _run(["-i", str(src), "-af", pre + ":print_format=json", "-f", "null", "-"])
    m = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S).group(0))
    meas = (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    if rate is None:
        import soundfile as sf
        rate = sf.info(str(src)).samplerate
    _run(["-i", str(src), "-af", pre + meas, "-ar", str(rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
    return {"input_lufs": float(m["input_i"]), "input_tp": float(m["input_tp"])}


def phone(src: Path, dst: Path, cfg) -> None:
    ph = cfg.audio.phone
    with tempfile.TemporaryDirectory() as td:
        a, b, c = Path(td) / "a.wav", Path(td) / "b.wav", Path(td) / "c.wav"
        _run(["-i", str(src), "-af", f"highpass=f={ph.highpass_hz},lowpass=f={ph.lowpass_hz},aresample={ph.sample_rate}", "-ac", "1", "-c:a", "pcm_s16le", str(a)])
        loudnorm(a, b, cfg, rate=ph.sample_rate)
        _run(["-i", str(b), "-ar", str(ph.sample_rate), "-ac", "1", "-c:a", ph.codec, str(c)])           # G.711 mu-law encode
        _run(["-i", str(c), "-ar", str(ph.sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])     # and back to PCM


def to_mono_wav(raw_wav: Path, dst: Path) -> None:
    """Engine output (RIFF at its own rate) -> mono 16-bit PCM at the same rate, before loudness normalisation."""
    _run(["-i", str(raw_wav), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
