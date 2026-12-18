"""Layer 3 settings. Every setting is a policy choice made by the user (or a stated default), not something fitted to outcomes."""
import os
from pathlib import Path
from src.l1.config import DATA, ASOF, SEED

OUT = Path(os.environ.get("RECSYS_WORK", DATA / "outputs")) / "l3"
try: OUT.mkdir(parents=True, exist_ok=True)
except OSError: pass                                              # read-only checkout: nothing is written until a writer asks for it

RISK_EXCLUDE = ("high", "very_high")    # user decision 2026-12-18: the bank's risk appetite; costs 9.6% of openers (src/l3/risk_check.py)
V_GATE = "0.01"                         # assumed GEL per point used for the points label (the value of a point is not in the data; L2 shows 0.005 / 0.01 / 0.02)
SEGMENTS = ["P4", "P1@10", "N1@10", "L3@10", "C2@10"]   # the five segments chosen for testing in layer 1 (reports/l1_rules/14_selected_segments.csv)

GROUPS = {   # evidence groups, strongest first. They describe where the levels agree; they are not a ranking, a call list or a volume.
    "A": "in a segment, points clear in every reading, premium (longer retention)",
    "B": "in a segment, points clear in every reading, not premium (shorter retention)",
    "C": "in a segment, points not clear in every reading",
    "D": "in a segment, layer 2 cannot size it (no debit spend, or joined inside the window)",
    "E": "not in any of the five segments",
    "X": "excluded by the risk cut",
}

# --- pilot design (user decisions 2026-12-18) ---------------------------------------------------------------------------------------------------
# The angle of the call decides the card: premium subscribers hear the Platinum angle, everyone else the Gold one. Each client sits in exactly one cell, tested in
# this order; every cell has its own randomised no-call control (CONTROL_SHARE of the cell). Cells are never pooled. Nothing here is fitted to outcomes.
CONTROL_SHARE = 0.2
PLAT_CASE = "case_plat_over_gold_v0.005"      # layer 2: Platinum's extra points pay its extra 20 GEL fee, at the lowest assumed value per point (the strictest reading)
CELLS = {      # cell -> (angle, card offered, who)
    1: ("premium_platinum", "amex_platinum", "in the premium segment, has debit spend, Platinum's extra points pay its extra fee in every reading"),
    2: ("newcomer_gold", "amex_gold", "tenure 6 months or less, in a segment, has debit spend, Gold points clear in all or some readings"),
    3: ("steady_spend_gold", "amex_gold", "tenure over 6 months, in a segment, has debit spend, Gold points clear in every reading, not in cell 1"),
}
NO_PILOT = ("none", "none")                    # angle and card of a client who is not in any cell (no call is planned for them)
