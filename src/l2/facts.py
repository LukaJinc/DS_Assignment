"""Bank facts read from the fact sheet and the loyalty table, so no number is typed twice.
Points have no GEL value anywhere in the sources; callers must treat the value of a point as an assumption (config.V_GRID)."""
import re
import pandas as pd
from .config import DATA

CARDS = ["visa_classic", "visa_gold", "amex_gold", "amex_platinum"]


def load_facts() -> dict:
    x = pd.read_excel(DATA / "Credit_Card_Fact_Sheet.xlsx", sheet_name="Product terms", header=None).iloc[2:]
    x.columns = x.iloc[0]; x = x.iloc[1:].set_index("Item")
    num = lambda pat, s: int(re.search(pat, s).group(1).replace(",", ""))
    fee_after_y1 = {c: num(r"(\d+) GEL per year afterwards", x.loc["Annual fee", c]) for c in CARDS}
    welcome_pts = {c: num(r"([\d,]+) bonus points", x.loc["Welcome offer", c]) for c in CARDS}
    max_limit = {c: num(r"Up to ([\d,]+) GEL", x.loc["Maximum credit limit", c]) for c in CARDS}
    b = pd.read_csv(DATA / "base_loyalty_points.csv")
    rate = {(r.card_type, r.client_tier): r.points_per_gel for r in b.itertuples()}
    return dict(fee=fee_after_y1, welcome=welcome_pts, limit=max_limit, rate=rate)
