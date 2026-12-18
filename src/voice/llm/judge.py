"""Metric 3: the judge (claude-opus-5-5, a different model from the writer). One call per script, structured output, no sampling parameters (not accepted by these models).
Because the judge cannot be run at temperature 0, its noise is measured instead of assumed away: pairwise verdicts are asked in both orders and kept only when consistent,
and a test-retest sample is scored twice."""
from . import facts as FT, prompts
from .config import LlmConfig
from .generate import ask
import json

DIMS = ("relevance", "personalisation", "clarity", "tone")


def judge_script(ft: dict, spoken: str, cfg: LlmConfig) -> dict:
    s, u = prompts.judge_messages(ft, spoken)
    got = ask(cfg.judge_model, "medium", 4000, s, u, prompts.JUDGE_SCHEMA)
    if got["stop_reason"] in ("refusal", "max_tokens"): return {"error": got["stop_reason"]}
    try: r = json.loads(got["text"])
    except json.JSONDecodeError: return {"error": "unparsable"}
    claims = r.get("claims", []); bad = [c for c in claims if c.get("verdict") == "unsupported"]
    r["n_claims"] = len(claims); r["n_unsupported"] = len(bad); r["unsupported"] = [c["text"] for c in bad]
    for d in DIMS: r[d] = max(1, min(5, int(r[d])))
    r["mean_score"] = sum(r[d] for d in DIMS) / len(DIMS)
    return r


def judge_pair(ft: dict, x: str, y: str, cfg: LlmConfig) -> str:
    """Winner 'X', 'Y' or 'tie' for the order given."""
    s, u = prompts.pair_messages(ft, x, y)
    got = ask(cfg.judge_model, "medium", 2000, s, u, prompts.PAIR_SCHEMA)
    try: return json.loads(got["text"]).get("winner", "tie")
    except json.JSONDecodeError: return "tie"


def pair_verdict(ft: dict, a: str, b: str, cfg: LlmConfig) -> str:
    """Asks in both orders; returns 'a', 'b' or 'tie' (a tie also when the two answers disagree: only consistent verdicts count)."""
    w1 = judge_pair(ft, a, b, cfg); w2 = judge_pair(ft, b, a, cfg)
    first = {"X": "a", "Y": "b", "tie": "tie"}[w1]; second = {"X": "b", "Y": "a", "tie": "tie"}[w2]
    return first if first == second else "tie"
