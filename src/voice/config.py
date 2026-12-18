"""Voice bot settings. Policy choices only; nothing here is fitted to outcomes."""
import os
from pathlib import Path
from src.l1.config import DATA, ASOF

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("RECSYS_WORK", DATA / "outputs")) / "voice"          # every pack of a run (git-ignored with data/)
DEMO = REPO / "outputs" / "voice" / "demo"                                      # the demo clients' packs: a submittable deliverable (tracked)
try: OUT.mkdir(parents=True, exist_ok=True)
except OSError: pass

FACT_SHEET = DATA / "Credit_Card_Fact_Sheet.xlsx"
POINTS = DATA / "base_loyalty_points.csv"
L3_TABLE = Path(os.environ.get("RECSYS_WORK", DATA / "outputs")) / "l3" / "l3_client_table.csv"

SCHEMA = "factpack/1"

# Undecided (user, 2026-12-17): may the script mention the welcome bonus? The fact sheet allows it, but early closers look like use-then-close. While undecided the pack
# does not contain the welcome offer at all, so the language model cannot mention it. To test it later it should be a second factor of the pilot (reports/pilot_design.md).
MENTION_WELCOME_BONUS = False

# What a client fact may say. One closed list, keyed by the reason it supports; every sentence is a plain data fact (no amount, no date, no judgement about the client).
REASON_FACTS = {
    "premium": "you have our premium subscription",
    "newcomer": "you joined the bank recently",                  # tenure is only known to +-1 month (decision C1), so no number of months is ever given
    "debit_use": "you pay with your debit card with us",         # layer 3 cells require debit spend in the look-back window; no amount is given
}
ANGLE_REASON = {"premium_platinum": "premium", "newcomer_gold": "newcomer", "steady_spend_gold": "debit_use"}   # the angle's main fact (src/l3/config.py CELLS)

# Project rules that the fact sheet does not state but the sources force (CLAUDE.md section 5): the pack carries them next to the sheet's own list.
ALSO_NEVER = [
    "Any number of days for the grace period (the fact sheet does not give one).",
    "What a bonus point is worth in GEL (no value is given anywhere).",
    "Any reward value of a merchant offer (units are not specified).",
    "Any statement about the client's income, risk, balances, spending amounts, age or city.",
    "Any card other than the offered one.",
]
