"""Hand-off from the scored store to the voice bot.

`score` leaves the decision table in the Delta store (serving/l3_decision_table, one partition per as-of date). The voice steps read a CSV
(src.voice.config.L3_TABLE, the same file the research code `src.l3.build_all` writes). This writes that CSV from the store, so a reviewer who ran
`bootstrap` does not need the research outputs under data/outputs/.

    python -m src.pipeline.cli export_l3 [--as-of 2026-01-01]
"""
import pandas as pd
from src.voice.config import L3_TABLE
from . import store


def run(as_of: str = "2026-01-01") -> str:
    if not store.exists("serving/l3_decision_table") or not store.count("serving/l3_decision_table", as_of):
        raise SystemExit(f"no scored table for {store.iso(as_of)}: run `score` (or `bootstrap`) first")
    t = store.read("serving/l3_decision_table", as_of).drop(columns="as_of_date").set_index("client_id")
    L3_TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(L3_TABLE)
    print(f"{len(t)} clients, {t.shape[1]} columns -> {L3_TABLE}")
    return str(L3_TABLE)
