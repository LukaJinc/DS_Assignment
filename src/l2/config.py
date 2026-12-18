"""Paths and constants for Layer 2. Anything that is a bank fact comes from facts.py (fact sheet + loyalty table), never typed here."""
import os
from pathlib import Path
import pandas as pd
from src.l1.config import ROOT, DATA, ASOF, SEED

WORK = Path(os.environ.get("RECSYS_WORK", DATA / "outputs"))      # writable output root (data/ is read-only in the container)
OUT = WORK / "l2"
try: OUT.mkdir(parents=True, exist_ok=True)
except OSError: pass                                              # read-only checkout: nothing is written until a writer asks for it

WINDOW_START = pd.Timestamp("2025-07-01")        # first transaction date in the data
V_GRID = (0.005, 0.01, 0.02)                     # assumed GEL per point: the data never says (sensitivity, not a fact)
SHIFT_GRID = (0.3, 0.8)                          # other shares of spend moved to the amex, next to the observed one
RETENTION_FROM = pd.Timestamp("2023-01-01")      # cards opened before this are left out of the retention curves (older behaviour)
