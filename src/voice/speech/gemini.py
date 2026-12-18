"""Gemini TTS over plain REST (Interactions API of the current speech page, read 2026-12-18).
POST {endpoint}  header x-goog-api-key  body: model, input[user_input text + speech_metadata style annotation], response_format audio, generation_config.speech_config[{voice}].
The audio is base64 in steps[].content[] (type audio). Default unary output is WAV (RIFF, 24 kHz, mono, 16-bit); with mime_type audio/l16 it is headerless PCM, wrapped here."""
import base64
import os
import re
import time

import requests

from src.voice.speech import audio as au
from src.voice.speech import config as C


class RenderError(RuntimeError):
    pass


class DailyQuotaError(RenderError):
    """A per-day cap was reached (the free tier of gemini-3.8-flash-tts allows 10 requests a day, stated only in the 429 body). Retrying is pointless until the quota resets."""


def _url(cfg) -> str:
    base = os.environ.get("GEMINI_BASE_URL", "").strip()
    ep = cfg.gemini.endpoint
    return (base.rstrip("/") + "/v1beta/interactions") if base else ep


def settings(cfg) -> dict:
    g = cfg.gemini
    return {"style": g.style, "mime_type": g.mime_type, "sample_rate": g.sample_rate, "status": g.model_status}


def body(text: str, cfg) -> dict:
    g = cfg.gemini
    fmt = {"type": "audio"}
    if g.mime_type != "audio/wav": fmt.update({"mime_type": g.mime_type, "sample_rate": g.sample_rate})
    return {"model": g.model,
            "input": [{"type": "user_input", "content": [{"type": "text", "text": text, "annotations": [{"type": "speech_metadata", "style": g.style}]}]}],
            "response_format": fmt,
            "generation_config": {"speech_config": [{"voice": g.voice}]}}


def extract_audio(resp: dict, cfg) -> bytes:
    """The last audio item of the last model_output step, base64-decoded; wrapped to WAV when the model returned raw PCM."""
    data = None
    for step in resp.get("steps", []):
        if step.get("type") != "model_output": continue
        for c in step.get("content", []):
            if c.get("type") == "audio" and c.get("data"): data = c["data"]
    if data is None: raise RenderError("response has no audio (the model may have answered with text)")
    raw = base64.b64decode(data)
    return raw if raw[:4] == b"RIFF" else au.wrap_pcm(raw, rate=cfg.gemini.sample_rate)


def render(text: str, cfg) -> tuple[bytes, dict]:
    g = cfg.gemini; headers = {"x-goog-api-key": C.key("GOOGLE_API_KEY"), "content-type": "application/json"}
    t0 = time.time()
    for attempt in range(g.max_retries + 1):
        r = requests.post(_url(cfg), headers=headers, json=body(text, cfg), timeout=180)
        if r.status_code == 200: break
        if r.status_code == 429 and re.search(r"per day", _message(r), re.I): raise DailyQuotaError(f"HTTP 429: {_message(r)}")
        if r.status_code in (429, 500, 502, 503, 504) and attempt < g.max_retries:
            time.sleep(min(60, 4 * 2 ** attempt)); continue
        raise RenderError(f"HTTP {r.status_code}: {_message(r)}")
    audio = extract_audio(r.json(), cfg)
    return audio, {"latency_s": round(time.time() - t0, 3), "characters": len(text), "attempts": attempt + 1}


def _message(r) -> str:
    try: return str(r.json().get("error", {}).get("message", r.text))[:300]
    except Exception: return r.text[:300]
