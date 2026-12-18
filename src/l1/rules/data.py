"""The only door to the data for rule work. It never returns the test fold.

The rule builder uses explore_frame (discovery fold). The evaluator uses frame() for validate, and pool_frame() for grouped CV.
Every frame carries the profile block (the baselines need tenure and tier), the recent-joiner flag and the outcome columns y, y_gold, y_platinum."""
import pandas as pd
from ..config import CC
from ..load import load_master

JOINER = "recent_joiner_90d"


def frame(blocks, scheme, roles, segments=(JOINER,)):
    roles = [roles] if isinstance(roles, str) else list(roles)
    if "test" in roles: raise PermissionError("the test fold is not opened in rule work: it is run once, later, on frozen rules")
    blocks = list(dict.fromkeys(["profile", *blocks]))
    d = load_master(blocks=blocks, scheme=scheme, roles=roles, segments=list(segments))
    d["y"] = d.target.isin(CC).astype(int); d["y_gold"] = d.target_gold; d["y_platinum"] = d.target_platinum
    return d


def explore_frame(blocks, scheme, **kw): return frame(blocks, scheme, "explore", **kw)
def validate_frame(blocks, scheme, **kw): return frame(blocks, scheme, "validate", **kw)
def pool_frame(blocks, scheme, **kw): return frame(blocks, scheme, ["explore", "validate"], **kw)


def inmonth_frame(roles):
    """In-month joiner events (src/l1/inmonth.py): one row per client, lag k and trigger. Only labelled explore / validate rows; never unused or test-month rows."""
    from ..config import OUT
    roles = [roles] if isinstance(roles, str) else list(roles)
    if not set(roles) <= {"explore", "validate"}: raise PermissionError("in-month work reads explore and validate rows only")
    d = pd.read_csv(OUT / "inmonth" / "joiner_events.csv", parse_dates=["first_product_date", "trigger_date"])
    d = d[d.role.isin(roles) & d.label_complete].copy()
    for c in ("y", "y_gold", "y_platinum"): d[c] = d[c].astype(int)
    d["cutoff_date"] = d.trigger_date; return d.reset_index(drop=True)
