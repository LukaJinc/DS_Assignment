"""The clean source: four tables built once from the raw files and saved under data/outputs/l1/clean/.

Principles (the evidence for each decision is in EDA/L1_Data_Cleaning.ipynb, which reads DECISIONS below):
  * The raw files are never modified and raw values are never overwritten (amounts, dates, income stay as recorded).
  * Rows are dropped only when they are errors: an impossible date range (P1) or an exact copy of another row (P2, T1).
    Everything else is kept and FLAGGED, so a feature logic can choose what to use without going back to the raw files.
  * Rules that depend on the cutoff (closures not yet known, tenure, outlier cap) live in asof.py, not in these files.

Files: clients_clean, products_clean, transactions_clean, merchants_clean, plus _decisions and _row_waterfall.
Loaders: load_clients, load_products, load_merchants, load_transactions(kind="debit", before=ASOF)."""
import numpy as np, pandas as pd
from .config import DATA, DIRS, ASOF, CC, DEBIT

# --- decision register ------------------------------------------------------------------------------------------------------------
# One row per decision. `where` = the code that implements it. Every id must have a check named "clean:<id>" in checks.py.
# Counts are deliberately NOT stored here: the notebook recomputes them from the raw files, so a number cannot go stale.
DECISIONS = [
    dict(id="P1", table="products", issue="end date before start date", handling="drop the row (impossible dates)", kind="drop", where="clean.clean_products"),
    dict(id="P2", table="products", issue="exact duplicate bookings (same client, product, start, end)", handling="keep the first copy", kind="drop", where="clean.clean_products"),
    dict(id="P3", table="products", issue="same client, product and start but a different end (two product ids)", handling="keep both, flag same_start_other_end", kind="flag", where="clean.clean_products"),
    dict(id="P4", table="products", issue="product that starts and ends on the same day", handling="keep, flag zero_length", kind="flag", where="clean.clean_products"),
    dict(id="P5", table="products", issue="closures dated after the as-of date (status says closed)", handling="keep the end date, flag ends_after_asof; asof.visible() hides closures not yet known at a cutoff", kind="as-of", where="clean.clean_products, asof.visible"),
    dict(id="P6", table="products", issue="product_category contradicts product_name", handling="trust product_name (recorded limit: the evidence favours the category on these 5 rows); flag category_mismatch; status and product_category are not carried into the clean file", kind="flag", where="clean.clean_products"),
    dict(id="P7", table="products", issue="'first product' flags (of its kind, ever, first non-amex)", handling="derived per row from start dates strictly before it (same-day ties are both first)", kind="derived", where="clean.add_flags"),
    dict(id="P8", table="clients", issue="clients with no product at all", handling="keep, flag no_products", kind="flag", where="clean.clean_clients"),
    dict(id="T1", table="transactions", issue="exact duplicate transaction", handling="drop the second copy (key: client, merchant, card, date, amount)", kind="drop", where="clean.clean_transactions"),
    dict(id="T2", table="transactions", issue="which card a transaction used", handling="map product_id to product_name through the UNcleaned products so no row loses its card; card_type = debit / amex / non_card", kind="flag", where="clean.clean_transactions"),
    dict(id="T3", table="transactions", issue="transactions dated on or after the as-of date", handling="keep, flag is_after_asof; the default loader stops before the as-of date", kind="flag", where="clean.clean_transactions, clean.load_transactions"),
    dict(id="T4", table="transactions", issue="debit transactions dated after the card's end date", handling="keep (posting delay), record days_after_card_end; never used to prove a card is held", kind="flag", where="clean.clean_transactions"),
    dict(id="T5", table="transactions", issue="negative amounts (refunds)", handling="keep, flag is_refund; features net them in spend and leave them out of counts", kind="flag", where="clean.clean_transactions, features/behaviour.py"),
    dict(id="T6", table="transactions", issue="amounts below 1 GEL in absolute value", handling="keep, flag is_tiny (transport fares are real purchases)", kind="flag", where="clean.clean_transactions"),
    dict(id="T7", table="transactions", issue="no transactions on the last day of each month", handling="no adjustment: every 60-day window has the same number of observed days", kind="no action", where="features/behaviour.py (lookback_days_available)"),
    dict(id="T8", table="transactions", issue="heavy-tailed amounts", handling="keep raw amount; features cap each purchase at the 99th percentile of its merchant category, recomputed per cutoff from earlier rows", kind="as-of", where="asof.category_caps, asof.cap_amounts"),
    dict(id="C1", table="clients", issue="tenure_months is measured at the as-of date", handling="rebuild tenure at each cutoff; <= 0 means not yet a client", kind="as-of", where="asof.tenure_at"),
    dict(id="C2", table="clients", issue="tenure longer than adult life (and, for a few, longer than age)", handling="keep, flag tenure_gt_adult_life / tenure_gt_age; never read as 'years as an adult client'", kind="flag", where="clean.clean_clients"),
    dict(id="C3", table="clients", issue="client_tier is partly a consequence of opening a card", handling="not used; premium is rebuilt at each cutoff from subscription events", kind="no action", where="features/profile.py (premium_at_cutoff)"),
    dict(id="C4", table="clients", issue="age, city, income and risk are undated snapshots", handling="used at every cutoff and labelled 'snapshot' in the feature catalogue (a stated limit)", kind="no action", where="features/profile.py, features/_catalog.csv"),
    dict(id="C5", table="clients", issue="clients with no transactions; clients whose spend is far above income", handling="keep, flag no_transactions / spend_gt_10x_income (descriptive, as of the as-of date; not a cutoff feature)", kind="flag", where="clean.clean_clients"),
    dict(id="M1", table="merchants", issue="merchant table validity", handling="validate (unique ids, no missing values, every transaction has a merchant); no change", kind="validate", where="clean.clean_merchants"),
]

CATEGORY_OF = {"amex_gold": "credit card", "amex_platinum": "credit card", "visa_classic": "debit card", "visa_gold": "debit card",
               "personal_loan": "loan", "savings_account": "savings", "premium_subscription": "subscription"}
TX_KEY = ["client_id", "merchant_id", "product_id", "date", "amount"]         # decision T1
PROD_KEY = ["client_id", "product_name", "start", "end"]                       # decision P2


def _read_products_raw() -> pd.DataFrame:
    p = pd.read_csv(DATA / "products_hist.csv")
    p["start"] = pd.to_datetime(p.start_date, format="%m/%d/%Y"); p["end"] = pd.to_datetime(p.end_date, format="%m/%d/%Y")
    return p


def add_flags(p: pd.DataFrame) -> pd.DataFrame:
    """Decision P7. 'First' = no product of that kind started strictly before this one (same-day ties are both first),
    so a flag only depends on rows that started on or before this row and cannot leak the future."""
    p = p.drop(columns=[c for c in ("is_amex", "first_of_kind", "first_ever", "first_non_amex") if c in p.columns])
    p["is_amex"] = p.product_name.isin(CC)
    p["first_of_kind"] = p.start == p.groupby(["client_id", "product_name"]).start.transform("min")
    p["first_ever"] = p.start == p.groupby("client_id").start.transform("min")           # amex counts as a product here
    first_na = p[~p.is_amex].groupby("client_id").start.min()
    p["first_non_amex"] = ~p.is_amex & (p.start == p.client_id.map(first_na))            # the client's first non-amex product
    return p


def clean_products(steps: list | None = None) -> pd.DataFrame:
    """P1 drop end<start, P2 drop exact duplicates, then flags P3 to P7. Raw dates are kept as recorded."""
    steps = [] if steps is None else steps
    p = _read_products_raw(); steps.append(("products", "raw rows", 0, len(p)))
    bad = p.end < p.start; p = p[~bad]; steps.append(("products", "P1 end before start", int(bad.sum()), len(p)))
    dup = p.duplicated(PROD_KEY); p = p[~dup]; steps.append(("products", "P2 exact duplicate bookings", int(dup.sum()), len(p)))
    p = p.reset_index(drop=True)
    p["zero_length"] = p.start == p.end                                                                      # P4
    p["ends_after_asof"] = p.end >= ASOF                                                                     # P5
    p["category_mismatch"] = p.product_category != p.product_name.map(CATEGORY_OF)                           # P6
    p["same_start_other_end"] = p.duplicated(["client_id", "product_name", "start"], keep=False)             # P3
    p = p[["client_id", "product_id", "product_name", "start", "end", "zero_length", "ends_after_asof", "category_mismatch", "same_start_other_end"]]
    return add_flags(p)


def clean_merchants() -> pd.DataFrame:
    """M1: validation only."""
    m = pd.read_csv(DATA / "merchants.csv")
    assert not m.merchant_id.duplicated().any() and not m.isna().any().any(), "merchants.csv is not a clean dimension table"
    return m


def clean_transactions(steps: list | None = None) -> pd.DataFrame:
    """T1 drop the exact duplicate; T2 card_type; flags T3 to T6. All cards and all dates are kept; load_transactions() selects."""
    steps = [] if steps is None else steps
    raw_p = _read_products_raw().set_index("product_id")                  # UNcleaned products: a card id is never lost to P1/P2 (T2)
    t = pd.read_csv(DATA / "transactions.csv"); t["date"] = pd.to_datetime(t.transaction_date, format="%m/%d/%Y"); steps.append(("transactions", "raw rows", 0, len(t)))
    dup = t.duplicated(TX_KEY); t = t[~dup]; steps.append(("transactions", "T1 exact duplicate", int(dup.sum()), len(t)))
    n = len(t); t = t.merge(clean_merchants(), on="merchant_id", how="left"); assert len(t) == n and t.merchant_category.notna().all()
    t["product_name"] = t.product_id.map(raw_p.product_name)
    t["card_type"] = np.select([t.product_name.isin(DEBIT), t.product_name.isin(CC)], ["debit", "amex"], "non_card")        # T2
    t["is_after_asof"] = t.date >= ASOF                                                                                   # T3
    days = (t.date - t.product_id.map(raw_p.end)).dt.days; t["days_after_card_end"] = days.where(days > 0).astype("Int64")   # T4
    t["is_refund"] = t.amount < 0                                                                                         # T5
    t["is_tiny"] = t.amount.abs() < 1                                                                                     # T6
    return t[["transaction_id", "client_id", "date", "amount", "merchant_id", "merchant_category", "product_id", "product_name", "card_type",
              "is_after_asof", "days_after_card_end", "is_refund", "is_tiny"]].reset_index(drop=True)


def clean_clients(prod: pd.DataFrame, txn: pd.DataFrame) -> pd.DataFrame:
    """C2, C5, P8 flags. Raw columns are unchanged. The spend flag is a description of the whole file up to the as-of date, not a cutoff feature."""
    c = pd.read_csv(DATA / "clients.csv")
    c["tenure_gt_adult_life"] = c.tenure_months / 12 > c.age - 18                                                         # C2
    c["tenure_gt_age"] = c.tenure_months / 12 > c.age
    c["no_products"] = ~c.client_id.isin(prod.client_id)                                                                  # P8
    c["no_transactions"] = ~c.client_id.isin(txn.client_id)                                                               # C5
    d = txn[(txn.card_type == "debit") & ~txn.is_after_asof]; months = ((d.date.max() - d.date.min()).days + 1) / 30.4375
    monthly = d[d.amount > 0].groupby("client_id").amount.sum() / months
    c["spend_gt_10x_income"] = c.client_id.map(monthly).fillna(0) > 10 * c.income_monthly
    return c


def build_clean() -> dict:
    DIRS["clean"].mkdir(parents=True, exist_ok=True); steps = []
    m = clean_merchants(); p = clean_products(steps); t = clean_transactions(steps); c = clean_clients(p, t)
    m_n = len(m); steps.append(("merchants", "raw rows", 0, m_n)); steps.append(("clients", "raw rows", 0, len(c)))
    for name, df in [("clients_clean", c), ("products_clean", p), ("transactions_clean", t), ("merchants_clean", m)]:
        df.to_csv(DIRS["clean"] / f"{name}.csv", index=False)
    pd.DataFrame(steps, columns=["table", "step", "rows_removed", "rows_remaining"]).to_csv(DIRS["clean"] / "_row_waterfall.csv", index=False)
    pd.DataFrame(DECISIONS).to_csv(DIRS["clean"] / "_decisions.csv", index=False)
    old = DIRS["clean"] / "transactions_debit_clean.csv"                                                                   # retired: one source only
    if old.exists(): old.unlink()
    return {"clients_clean": len(c), "products_clean": len(p), "transactions_clean": len(t), "merchants_clean": m_n}


SOURCE = None        # optional reader(name) -> DataFrame for 'clients' / 'products' / 'transactions' / 'merchants'; src.pipeline sets it to read the Delta store


def use_source(reader=None):
    """Make the loaders below read from `reader` (the feature store) instead of the CSV files; use_source(None) restores the files."""
    global SOURCE; SOURCE = reader


def load_clients() -> pd.DataFrame:
    if SOURCE is not None: return SOURCE("clients")
    return pd.read_csv(DIRS["clean"] / "clients_clean.csv")


def load_products() -> pd.DataFrame:
    if SOURCE is not None: return SOURCE("products")
    return pd.read_csv(DIRS["clean"] / "products_clean.csv", parse_dates=["start", "end"])


def load_merchants() -> pd.DataFrame:
    if SOURCE is not None: return SOURCE("merchants")
    return pd.read_csv(DIRS["clean"] / "merchants_clean.csv")


def load_transactions(kind: str = "debit", before=ASOF) -> pd.DataFrame:
    """kind: 'debit' (default: amex rows are the label itself and loan/savings ids are not cards), 'amex', 'non_card' or 'all'.
    before: keep rows dated before this date (default the as-of date); None keeps every row."""
    t = SOURCE("transactions") if SOURCE is not None else pd.read_csv(DIRS["clean"] / "transactions_clean.csv", parse_dates=["date"])
    if kind != "all": t = t[t.card_type == kind]
    if before is not None: t = t[t.date < pd.Timestamp(before)]
    return t.reset_index(drop=True)
