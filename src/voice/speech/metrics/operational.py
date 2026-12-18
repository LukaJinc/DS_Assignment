"""Operational facts: measured latency and real-time factor from the request log, character counts, a cost estimate, and the dated vendor notes from config.yaml (with what was verbatim, summarised or not found)."""
import numpy as np
import pandas as pd


def from_log(rows: list[dict], durations: dict) -> pd.DataFrame:
    """rows = request_log entries; durations = {(item, system): seconds of audio}. One line per system family, real renders only."""
    d = pd.DataFrame([r for r in rows if not r.get("cache_hit")])
    if d.empty: return pd.DataFrame()
    d["family"] = d["system"].str.split("_").str[0]
    d["audio_s"] = [durations.get((r.item, r.system), np.nan) for r in d.itertuples()]
    d["rtf"] = d["latency_s"] / d["audio_s"]
    g = d.groupby("family").agg(renders=("item", "size"), characters=("characters", "sum"), latency_mean_s=("latency_s", "mean"), latency_p95_s=("latency_s", lambda s: s.quantile(.95)),
                                audio_s=("audio_s", "sum"), rtf_mean=("rtf", "mean"), api_calls=("api_call", "sum")).round(3)
    return g.reset_index()


def gemini_cost_usd(characters: int, audio_seconds: float) -> float:
    """From the SUMMARISED pricing page (not verbatim): 3.8 Flash TTS standard, text input $0.50 and audio output $9.00 per million tokens through 2026-12-31; audio output = 25 tokens per second;
    text tokens approximated as characters / 4. Free tier means the real bill for this comparison is zero; this is what the same volume would cost on the paid tier."""
    return round(characters / 4 / 1e6 * 0.50 + audio_seconds * 25 / 1e6 * 9.00, 6)


def docs_table(cfg) -> pd.DataFrame:
    return pd.DataFrame(cfg.docs)
