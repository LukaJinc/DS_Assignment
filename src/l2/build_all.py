"""Build every Layer 2 table: `python -m src.l2.build_all` (about 2 minutes). Outputs go to data/outputs/l2/ (git-ignored).

Layer 2 is independent of Layer 1 (no candidate list, labels, segments, features) and of Layer 3 (no ranking, no call decision, no priority).
l2_client_table.csv = one row per client who holds no amex at the as-of date, with FACTS and REASONS:
  - annual spend (two annualisations for clients who joined inside the window) and the points an amex would add under two readings (moved / added),
    the break-even value per point, and whether the card pays its fee under ALL readings, SOME or NONE at each assumed value per point;
  - whether Platinum's extra points pay its extra 20 GEL under all readings (a points statement; the card default stays Gold: no evidence picks Platinum);
  - months an amex stays open in its first year, from the 2025 cohort (planning case) and from all cards 2023-2025 (optimistic), by premium-at-as-of x risk;
  - expected extra spend in the first year (established clients only: that is who the uplift was measured on), with the interval from the uplift estimate;
  - amex-only offers at merchants the client uses.
"""
import numpy as np, pandas as pd
from . import apply as apply_mod, card_choice, offers, points, retention, uplift
from .config import OUT


def main():
    fitted = apply_mod.fit(); prm = fitted["params"]; prm.to_csv(OUT / "points_parameters.csv", index=False)
    facts = points.build_facts(); pts = points.apply_parameters(facts, prm)
    points.summary(pts).to_csv(OUT / "points_summary.csv", index=False); points.cases(pts).to_csv(OUT / "points_cases.csv", index=False)
    points.thresholds(pts).to_csv(OUT / "points_thresholds.csv", index=False)

    a = fitted["cards"]; retention.retention_table(a).to_csv(OUT / "retention_km.csv", index=False)
    fitted["cells"].to_csv(OUT / "retention_cells.csv", index=False)
    by_year, by_q, by_m = retention.cohort_tables(a)
    by_year.to_csv(OUT / "retention_by_year.csv", index=False); by_q.to_csv(OUT / "retention_early_closure.csv", index=False); by_m.to_csv(OUT / "retention_closure_months.csv", index=False)

    O, C = fitted["O"], fitted["C"]; uplift.bin_means(O, C).to_csv(OUT / "uplift_bins.csv", index=False)
    fitted["uplift"].set_index("metric").to_csv(OUT / "uplift_summary.csv")

    h = card_choice.holders(); card_choice.evaluate(h).to_csv(OUT / "card_choice_auc.csv", index=False)
    card_choice.by_score(h).to_csv(OUT / "card_choice_by_score.csv", index=False); card_choice.limit_check().to_csv(OUT / "limit_check.csv", index=False)
    card_choice.retention_within_premium().to_csv(OUT / "card_choice_retention.csv", index=False)

    ex = offers.exposure(); ex.to_csv(OUT / "offer_exposure.csv"); offers.steering().to_csv(OUT / "offer_steering.csv", index=False)

    t = apply_mod.apply(facts.join(ex), fitted)
    t.to_csv(OUT / "l2_client_table.csv")
    return t


if __name__ == "__main__":
    t = main(); print("rows", len(t), "columns", t.shape[1])
