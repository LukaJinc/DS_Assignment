"""Kokoro-82M, local. No request leaves the machine, so there is no key, quota or latency from a network; the weights are downloaded once from Hugging Face.
Usage follows the model card: KPipeline(lang_code='a'), pipeline(text, voice=..., speed=..., split_pattern=...) yields (graphemes, phonemes, audio) chunks at 24 kHz."""
import io
import re
import time

_PIPE = {}
PIPELINE_FACTORY = None          # tests put a stand-in here (checks.py); real runs leave it None


def _pipeline(cfg):
    if PIPELINE_FACTORY is not None: return PIPELINE_FACTORY(cfg)
    if "p" not in _PIPE:
        from kokoro import KPipeline
        _PIPE["p"] = KPipeline(lang_code=cfg.kokoro.lang_code)
    return _PIPE["p"]


def apply_lexicon(text: str, lexicon: dict) -> str:
    """Model-card syntax for a forced pronunciation: [word](/phonemes/). Whole words only; 'lari' also when capitalised at a sentence start."""
    for word, ph in lexicon.items():
        text = re.sub(rf"\b({re.escape(word)})\b", lambda m: f"[{m.group(1)}](/{ph}/)", text, flags=re.I if word.islower() else 0)
    return text


def settings(cfg, tuned: bool) -> dict:
    k = cfg.kokoro
    return {"speed": k.speed, "lang": k.lang_code, "split": k.split_pattern, "lexicon": dict(k.tuned_lexicon.raw()) if tuned else None}


def render(text: str, cfg, tuned: bool = False) -> tuple[bytes, dict]:
    """-> (WAV bytes, mono 16-bit at 24 kHz; meta with latency and characters)."""
    import numpy as np
    import soundfile as sf
    k = cfg.kokoro
    spoken = apply_lexicon(text, k.tuned_lexicon.raw()) if tuned else text
    t0 = time.time(); chunks = []
    for _gs, _ps, audio in _pipeline(cfg)(spoken, voice=k.voice, speed=k.speed, split_pattern=k.split_pattern):
        chunks.append(np.asarray(audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio, dtype="float32"))
    if not chunks: raise RuntimeError("kokoro returned no audio")
    wav = np.concatenate(chunks); buf = io.BytesIO()
    sf.write(buf, wav, k.sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), {"latency_s": round(time.time() - t0, 3), "characters": len(text), "sent_text": spoken}
