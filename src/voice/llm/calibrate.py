"""Judge calibration against the user's own labels.

make_template(df): ~20 scripts, stratified by variant, written to outputs/voice/labeling/labels_template.csv WITHOUT any judge output, so the labels are made blind.
compute(labels, df): once the file is filled in: Cohen's kappa on 'has an unsupported statement' (yes/no), quadratic-weighted kappa on each 1-5 score, and the judge's false-negative
rate on unsupported statements (scripts the user marked unsupported that the judge passed). Hand-written: no scikit-learn in the job image."""
import numpy as np
import pandas as pd
import re
from . import facts as FT, prompts, testset
from .config import LABELING

DIMS = ["relevance", "personalisation", "clarity", "tone"]
PER_VARIANT = {"A": 7, "B": 7, "C": 6}


def _sentences(t: str) -> list:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def make_template(df: pd.DataFrame, cases: list, cfg, path=None) -> pd.DataFrame:
    by_id = {c["case_id"]: c for c in cases}; rows = []
    pool = df[(df.status == "script") & df.split.isin(["held_out", "extended", "edge"]) & df.judge_mean.notna()].copy()
    pool["k"] = [testset._key(f"label|{a}|{b}|{c}") for a, b, c in zip(pool.case_id, pool.variant, pool.repeat)]
    for v, n in PER_VARIANT.items():
        for r in pool[pool.variant == v].sort_values("k").head(n).itertuples():
            c = by_id[r.case_id]; ft = FT.build(FT.apply_switch(c["pack"], {"on": True, "off": False}.get(c.get("switch"), cfg.welcome_bonus)))
            rows.append({"script_id": f"{r.case_id}|{r.variant}|{r.repeat}", "variant": r.variant, "client_id": r.client_id,
                         "allowed_facts": prompts.facts_table(ft).replace("\n", " // "), "client_reasons": prompts.reasons_table(ft).replace("\n", " // "),
                         "script_numbered": " ".join(f"[{i + 1}] {s}" for i, s in enumerate(_sentences(r.spoken))),
                         "unsupported_sentence_numbers": "", "relevance": "", "personalisation": "", "clarity": "", "tone": "", "notes": ""})
    out = pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)             # shuffled: the order does not reveal the variant
    LABELING.mkdir(parents=True, exist_ok=True); out.to_csv(path or LABELING / "labels_template.csv", index=False)
    return out


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b); cats = sorted(set(a) | set(b)); po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def weighted_kappa(a, b, k: int = 5) -> float:
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1; O = np.zeros((k, k))
    for i, j in zip(a, b): O[i, j] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]); E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() else 1.0


def compute(labels: pd.DataFrame, df: pd.DataFrame) -> dict:
    """labels: the filled template. df: the per-script table with the judge's output."""
    df = df.assign(script_id=df.case_id + "|" + df.variant + "|" + df.repeat.astype(str)).set_index("script_id")
    L = labels.dropna(subset=["relevance"]).copy()
    if L.empty: return {"status": "uncalibrated: no labels filled in"}
    L["user_unsupported"] = L.unsupported_sentence_numbers.fillna("").astype(str).str.strip().ne("")
    j = df.loc[L.script_id]; L["judge_unsupported"] = (j.judge_unsupported.to_numpy() > 0)
    out = {"n": len(L), "kappa_unsupported": cohen_kappa(L.user_unsupported, L.judge_unsupported)}
    pos = L[L.user_unsupported]; out["false_negative_rate"] = float((~pos.judge_unsupported).mean()) if len(pos) else None; out["n_user_unsupported"] = int(len(pos))
    for d in DIMS: out[f"weighted_kappa_{d}"] = weighted_kappa(L[d].astype(int), j[f"judge_{d}"].astype(int))
    out["status"] = "calibrated on %d scripts" % len(L)
    return out
