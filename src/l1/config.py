"""Paths and constants shared by every Layer 1 module. No logic here."""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RECSYS_DATA", ROOT / "data"))          # the assignment's raw files; RECSYS_DATA points a plain (no Docker) run at another folder
OUT = DATA / "outputs" / "l1"                       # git-ignored by the user's decision
DIRS = {k: OUT / k for k in ("clean", "spine", "labels", "features", "segments", "splits")}

ASOF = pd.Timestamp("2026-01-01")                   # decision date; data ends 2025-12-31
KEYS = ["client_id", "cutoff_date"]
# Monthly cutoffs. 2025-12-01 is the test fold (label known, never used before rules are frozen); 2026-01-01 is the scoring date (no label).
CUTOFFS = list(pd.date_range("2024-01-01", "2025-12-01", freq="MS")) + [ASOF]
TEST_CUTOFF = pd.Timestamp("2025-12-01")
LABELLED = [c for c in CUTOFFS if c < ASOF and c != TEST_CUTOFF]          # 2024-01 .. 2025-11

CC = ["amex_gold", "amex_platinum"]                 # the credit cards we offer (Visa = debit)
DEBIT = ["visa_classic", "visa_gold"]
NON_AMEX = ["savings_account", "personal_loan", "visa_classic", "visa_gold", "premium_subscription"]
TYPE = {"savings_account": "savings", "personal_loan": "loan", "visa_classic": "visa", "visa_gold": "visa", "premium_subscription": "premium"}
BIG = ["travel & vacations", "electronics", "home & decor"]
RISK = {"very_low": 0, "low": 1, "medium": 2, "high": 3, "very_high": 4}
LOOKBACK = 60                                       # transaction look-back in days
SEED = 42
