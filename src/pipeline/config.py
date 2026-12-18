"""Paths and the as-of dates the store holds. No logic here."""
import os
from pathlib import Path
import pandas as pd
from src.l1.config import ROOT, DATA, CUTOFFS, LABELLED, TEST_CUTOFF, ASOF   # noqa: F401

STORE = Path(os.environ.get("RECSYS_STORE", ROOT / ".local" / "store"))   # Delta tables live here (git-ignored, a docker volume in compose)
BLOCKS = ["profile", "lifecycle", "holdings_ext"]                          # the Layer 1 feature blocks the five frozen rules read
L2_BLOCKS = ["l2_facts"]                                                    # Layer 2 facts (src/pipeline/blocks); exist from L2_FROM
L2_FROM = pd.Timestamp("2025-10-01")
RAW = ["clients.csv", "products_hist.csv", "transactions.csv", "merchants.csv"]
EXTRA_RAW = ["Credit_Card_Fact_Sheet.xlsx", "base_loyalty_points.csv", "loyalty_offers.csv"]    # read by Layer 2 only
CLEAN_TABLES = ["clients", "products", "transactions", "merchants"]
ALL = "ALL"                                                                 # as_of_date value for tables that are not per-date

# --- roles of the monthly cutoffs (scheme B_time_blocks of the research: reports/l1_rules, data/outputs/l1/splits) ---------------------------------
ROLES = {"explore": (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-06-01")), "validate": (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-11-01"))}
# 2025-12-01 is the test month (labels_test, read by one entrypoint only); 2026-01-01 is the scoring date (no label).

# --- MLflow: everything a reviewer may want to change is an environment variable ---------------------------------------------------------------------
PREFIX = os.environ.get("RECSYS_EXPERIMENT_PREFIX", "")                 # e.g. "reviewer-" to keep experiments apart on a shared server
EXPERIMENTS = {k: PREFIX + v for k, v in dict(explore_validate="l1-explore-validate", l2="l2-parameters", scoring="l3-scoring", test="l1-test-december", models="recsys-models", voice="voice-text-generation", voice_history="voice-text-history", speech_history="voice-speech-history").items()}
MODELS = dict(l1="l1_segment_rules", l2="l2_benefit", l3="l3_decision_table")
FROZEN = ROOT / "registry" / "frozen"                                    # tracked: the rule table, the selected segments, the reason registry
DEFAULT_TRACKING_URI = "sqlite:///" + str(STORE.parent / "mlflow" / "mlflow.db")   # no server needed for a plain `python -m` run
