"""Build the Layer 1 tables.   python -m src.l1.build_all [--only clean,spine,labels,features,catalog,splits,segments] [--blocks product_events]
Order matters: clean -> spine -> labels -> features -> catalog -> splits -> segments (segments read the features)."""
import argparse, time
import pandas as pd
from . import clean, population, labels, features, splits, segments
from .config import DIRS

STAGES = ["clean", "spine", "labels", "features", "catalog", "splits", "segments"]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=",".join(STAGES)); ap.add_argument("--blocks", default=",".join(features.BLOCKS))
    a = ap.parse_args(argv); todo = a.only.split(","); blocks = a.blocks.split(",")
    def step(name, fn):
        t0 = time.time(); r = fn(); print(f"[{name}] {r if not hasattr(r, 'shape') else r.shape}  ({time.time() - t0:.0f}s)")
    if "clean" in todo: step("clean", clean.build_clean)
    ctx = population.load_context()
    if "spine" in todo: step("spine", lambda: population.save_spine(population.build_spine(ctx)) or pd.read_csv(DIRS["spine"] / "spine.csv", usecols=["client_id"]))
    if "labels" in todo: step("labels", lambda: labels.build_labels(ctx))
    if "features" in todo:
        for b in blocks: step(f"features/{b}", lambda b=b: (lambda d: (features.save_block(b, d), d)[1])(features.build_block(b, ctx)))
    if "catalog" in todo: step("catalog", features.build_catalog)
    if "splits" in todo:
        sp = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"]); lb = pd.read_csv(DIRS["labels"] / "label_next_month.csv", parse_dates=["cutoff_date"])
        step("splits", lambda: splits.build_splits(ctx.clients, lb, sp))
    if "segments" in todo: step("segments", segments.build_segments)


if __name__ == "__main__":
    main()
