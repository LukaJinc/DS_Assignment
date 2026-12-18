"""Tables, selection by the pre-registered rule, figure."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def matched(df: pd.DataFrame) -> pd.DataFrame:
    """AMENDMENT 2026-12-18 (made before any score was read): Gemini's free tier allowed only 10 requests a day, so it has no render of some texts. The rule is applied on the texts that
    EVERY configuration has, so no configuration is judged on an easier set. Texts only some configurations have are reported separately (summary_all_items)."""
    fams = df.family.unique(); per = df.groupby("item").family.nunique()
    return df[df.item.isin(per[per == len(fams)].index)]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    ph, fb = df[df.variant == "phone8k"], df[df.variant == "fullband"]
    rows = []
    for fam, g in ph.groupby("family"):
        f = fb[fb.family == fam]
        tot, heard = g.spans_total.sum(), g.spans_heard.sum()
        rows.append({"config": fam, "files": len(g), "span_accuracy_phone": round(heard / tot, 3) if tot else np.nan, "spans": int(tot), "wer_phone": round(g.wer.mean(), 3),
                     "wer_fullband": round(f.wer.mean(), 3), "wer_rel_floor": round(g.wer_rel_floor.mean(), 3), "cer_phone": round(g.cer.mean(), 3),
                     "name_hits": f"{int(g.names_heard.sum())}/{int(g.names_total.sum())}", "wpm": round(g.wpm.mean(), 1), "duration_ratio": round(g.duration_ratio.mean(), 2),
                     "truncated": int(f.truncated.sum()), "clipped": int(f.clipped.sum()), "glitch": int(f.glitch.sum()), "f0_median_hz": round(f.f0_median_hz.median(), 0),
                     "squim_pesq": round(g.squim_pesq.mean(), 2) if "squim_pesq" in g and g.squim_pesq.notna().any() else None})
    return pd.DataFrame(rows)


def spread(df: pd.DataFrame) -> pd.DataFrame:
    """Run-to-run variation of the repeated Gemini renders: per item, standard deviation of duration and range of WER (full-band and phone)."""
    g = df[(df.family == "gemini")]
    out = g.groupby(["item", "variant"]).agg(repeats=("system", "nunique"), duration_sd_s=("duration_s", "std"), wer_min=("wer", "min"), wer_max=("wer", "max"),
                                             any_truncated=("truncated", "any")).reset_index()
    out["wer_range"] = (out.wer_max - out.wer_min).round(3); out["duration_sd_s"] = out.duration_sd_s.round(2)
    return out


def select(df: pd.DataFrame, cfg) -> dict:
    """Eligible: no truncated, clipped, glitchy or off-duration full-band render, and for Gemini none among its repeats. Then the highest phone number-span accuracy;
    accuracies within `span_tie` are a tie, broken by lower WER relative to the floor, then by smaller run-to-run spread (Gemini only has one; a local model is deterministic, spread 0)."""
    s = summary(df).set_index("config"); fb = df[df.variant == "fullband"]; why, ok = {}, []
    for c in s.index:
        g = fb[fb.family == c]
        bad = [n for n, m in (("truncated", g.truncated.any()), ("clipped", g.clipped.any()), ("glitch", g.glitch.any()), ("duration off", g.duration_off.any())) if m]
        why[c] = bad
        if not bad: ok.append(c)
    sp = spread(df); gem_spread = float(sp[sp.variant == "phone8k"].wer_range.mean()) if len(sp) else 0.0
    if not ok: return {"winner": None, "eligible": [], "why_not": why, "note": "no configuration passes the signal checks"}
    best = s.loc[ok, "span_accuracy_phone"].max(); tied = [c for c in ok if best - s.loc[c, "span_accuracy_phone"] <= cfg.decision.span_tie]
    key = lambda c: (s.loc[c, "wer_rel_floor"], gem_spread if c == "gemini" else 0.0)
    winner = sorted(tied, key=key)[0]
    return {"winner": winner, "eligible": ok, "tied_on_spans": tied, "why_not": why, "span_accuracy": {c: float(s.loc[c, "span_accuracy_phone"]) for c in s.index}, "gemini_wer_range": gem_spread}


def figure(df: pd.DataFrame, path: Path) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary(df); x = np.arange(len(s)); w = 0.36; n = df.item.nunique()
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=160)
    ax.bar(x - w / 2, s.wer_fullband * 100, w, color="#257de0", label="full-band (ASR floor)"); ax.bar(x + w / 2, s.wer_phone * 100, w, color="#f47230", label="phone, 8 kHz mu-law")
    for i, r in s.iterrows():
        ax.text(i - w / 2, r.wer_fullband * 100, f"{r.wer_fullband * 100:.1f}%", ha="center", va="bottom", fontsize=8); ax.text(i + w / 2, r.wer_phone * 100, f"{r.wer_phone * 100:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n({int(f)} files)" for c, f in zip(s.config, s.files)]); ax.set_ylabel("word error rate, Whisper round trip (%)")
    ax.set_title(f"Intelligibility on the {n} texts every configuration has"); ax.set_ylim(0, max(s.wer_phone.max(), s.wer_fullband.max()) * 100 * 1.25); ax.legend(frameon=False)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
