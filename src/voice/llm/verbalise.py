"""Placeholders to spoken words, deterministically. The writer puts [F3] where a fact belongs; this renders it. Numbers are therefore never typed by the model (variants B and C)."""
import re
PLACEHOLDER = re.compile(r"\[\s*(F\d+)\s*\]", re.I)
ANY_BRACKET = re.compile(r"\[[^\]]*\]")


def render(script: str, ft: dict) -> tuple:
    """Returns (spoken text, ids that were used, brackets left unresolved)."""
    spoken = {x["id"]: x["spoken"] for x in ft["facts"]}; used = []
    def sub(m):
        i = m.group(1).upper()
        if i in spoken: used.append(i); return spoken[i]
        return m.group(0)
    out = PLACEHOLDER.sub(sub, script)
    left = ANY_BRACKET.findall(out)
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)       # a fact at the start of a sentence
    return out, used, left
