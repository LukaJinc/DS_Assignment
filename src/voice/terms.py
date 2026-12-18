"""The fact sheet and the points table, read verbatim. No term is typed anywhere else, so a changed sheet changes the packs and nothing else."""
import hashlib
import pandas as pd
from .config import FACT_SHEET, POINTS


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def card_terms() -> dict:
    """{card key: {item: text exactly as listed}} from the sheet 'Product terms'."""
    x = pd.read_excel(FACT_SHEET, sheet_name="Product terms", header=None).iloc[2:]
    x.columns = list(x.iloc[0]); x = x.iloc[1:].set_index("Item")
    return {c: {i: str(x.loc[i, c]) for i in x.index} for c in x.columns}


def rule_list(sheet: str) -> list:
    """The rows under the heading of one of the sheets 'May say', 'Must not say', 'Required in every call' (first two rows are the title and a header)."""
    x = pd.read_excel(FACT_SHEET, sheet_name=sheet, header=None)[0].iloc[3:]
    return [str(v) for v in x.dropna()]


def points_per_gel() -> dict:
    return {(r.card_type, r.client_tier): float(r.points_per_gel) for r in pd.read_csv(POINTS).itertuples()}
