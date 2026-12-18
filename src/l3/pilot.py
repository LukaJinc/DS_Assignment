"""Pilot arms: who is called and who is the no-call control.   `assign(cells, pilot_id, wave)` is a pure function; the pipeline stores its result in an append-only table.

Rules (user, 2026-12-18): every cell has its own control of CONTROL_SHARE (20%); cells are never pooled; a client is assigned once and keeps the arm for the whole pilot.
Inside a cell the clients are put in the order of a hash of (pilot id, seed, client id) and the first 20% become control, so the share is exact per cell and wave,
the draw does not depend on the order of the rows, and anybody can reproduce it. Later waves add only clients who are not yet assigned, each wave with its own exact split.
Only clients whose arm is 'call' go on to the text-writing step; a control client gets nothing."""
import hashlib
import pandas as pd
from src.l1.config import SEED
from .config import CONTROL_SHARE

COLUMNS = ["pilot_id", "wave", "client_id", "pilot_cell", "pilot_angle", "offer_card", "arm", "seed", "control_share"]


def _rank_key(pilot_id: str, seed: int, client_id) -> int:
    return int(hashlib.sha256(f"{pilot_id}|{seed}|{client_id}".encode()).hexdigest()[:16], 16)


def assign(table: pd.DataFrame, pilot_id: str, wave: str, already=(), seed: int = SEED, share: float = CONTROL_SHARE) -> pd.DataFrame:
    """table: the layer 3 decision table (index client_id, columns pilot_cell, pilot_angle, offer_card). `already`: client ids that hold an arm from an earlier wave of this pilot.
    Returns one row per newly assigned client."""
    t = table[(table.pilot_cell > 0) & ~table.index.isin(list(already))]
    parts = []
    for cell, g in t.groupby("pilot_cell"):
        order = sorted(g.index, key=lambda c: _rank_key(pilot_id, seed, c))
        n_control = int(round(share * len(order))); arm = {c: ("control" if i < n_control else "call") for i, c in enumerate(order)}
        d = g[["pilot_cell", "pilot_angle", "offer_card"]].copy(); d["arm"] = pd.Series(arm); parts.append(d)
    if not parts: return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(parts).reset_index().rename(columns={"index": "client_id"})
    out.insert(0, "pilot_id", pilot_id); out.insert(1, "wave", wave); out["seed"] = seed; out["control_share"] = share
    return out.sort_values("client_id").reset_index(drop=True)[COLUMNS]
