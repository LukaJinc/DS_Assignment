"""Assemble the 'master table' on demand: spine + label + chosen feature blocks + split role + cv_group (+ segment flags).

    from src.l1.load import load_master
    df = load_master(blocks=["profile", "product_events"], scheme="B_time_blocks", roles=["explore"], segments=["recent_joiner_90d"])

The test fold is never returned unless roles contains 'test' AND allow_test=True (use once, after the rules are frozen)."""
import pandas as pd
from .config import DIRS, KEYS

DEFAULT_ROLES = ["development", "explore", "validate", "scoring"]


def _read(path, cutoffs):
    d = pd.read_csv(path, parse_dates=["cutoff_date"]); return d[d.cutoff_date.isin(cutoffs)]


def load_master(blocks=None, scheme="A_sep_nov_dev", roles=None, population_only=True, segments=(), with_label=True, allow_test=False):
    roles = list(roles or DEFAULT_ROLES)
    if "test" in roles and not allow_test: raise PermissionError("the test fold is used once, after the rules are frozen: pass allow_test=True")
    tr = pd.read_csv(DIRS["splits"] / f"time_roles_{scheme}.csv", parse_dates=["cutoff_date"]); tr = tr[tr.role.isin(roles)]
    cutoffs = set(tr.cutoff_date)
    df = _read(DIRS["spine"] / "spine.csv", cutoffs).merge(tr, on="cutoff_date")
    if population_only: df = df[df.in_population]
    if with_label:
        lab = [_read(DIRS["labels"] / "label_next_month.csv", cutoffs)]
        if "test" in roles: lab.append(_read(DIRS["labels"] / "label_next_month_TEST.csv", cutoffs))
        df = df.merge(pd.concat(lab).drop(columns="label_end"), on=KEYS, how="left")
    for b in (blocks or []):
        df = df.merge(_read(DIRS["features"] / f"{b}.csv", cutoffs), on=KEYS, how="left")      # empty (not zero) where a block is not available
    df = df.merge(pd.read_csv(DIRS["splits"] / "cv_group.csv"), on="client_id", how="left")
    for s in segments:
        m = _read(DIRS["segments"] / f"{s}.csv", cutoffs).assign(**{f"seg_{s}": True})
        df = df.merge(m, on=KEYS, how="left"); df[f"seg_{s}"] = df[f"seg_{s}"].eq(True)
    return df.reset_index(drop=True)
