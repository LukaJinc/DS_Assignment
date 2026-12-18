"""The frozen rule definitions (tracked in registry/frozen). Reading them checks the sha256 recorded when they were frozen, so a rule cannot change without
a deliberate re-freeze:   python -m src.pipeline.frozen --freeze   (a human decision; a changed hash = a new registered model version)."""
import hashlib, json, sys
import pandas as pd
from .config import FROZEN

FILES = dict(rules="11_l1_rule_table.csv", selected="14_selected_segments.csv", reasons="9_reason_registry.csv", december="15_december_record.csv")
MANIFEST = FROZEN / "MANIFEST.json"


def _sha(name: str) -> str: return hashlib.sha256((FROZEN / FILES[name]).read_bytes()).hexdigest()


def verify() -> dict:
    m = json.loads(MANIFEST.read_text()); bad = [k for k in FILES if m["files"].get(k) != _sha(k)]
    if bad: raise RuntimeError(f"frozen file(s) changed since they were frozen: {bad}. Re-freeze deliberately with --freeze if that is intended.")
    return m


def rules_sha() -> str:
    """One short hash for the rule set (rule table + selected segments): the version of the rules."""
    m = verify(); return hashlib.sha256((m["files"]["rules"] + m["files"]["selected"]).encode()).hexdigest()[:12]


def rules() -> pd.DataFrame: verify(); return pd.read_csv(FROZEN / FILES["rules"]).drop_duplicates("rule_id").set_index("rule_id")
def selected() -> pd.DataFrame: verify(); return pd.read_csv(FROZEN / FILES["selected"]).set_index("segment")
def reasons() -> pd.DataFrame: verify(); return pd.read_csv(FROZEN / FILES["reasons"])
def path(name: str): return FROZEN / FILES[name]


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        MANIFEST.write_text(json.dumps(dict(files={k: _sha(k) for k in FILES}), indent=2)); print("frozen:", MANIFEST.read_text())
    else: print("rules_sha", rules_sha())
