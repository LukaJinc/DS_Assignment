"""Label tables, kept apart from the features. Origin: first built in an earlier notebook (archived); logic unchanged and checked against an independent recompute from the raw files.

label_next_month: which amex card the client opens in the calendar month after the cutoff.
The test cutoff (2025-12-01) is written to a separate file that load_master opens only with allow_test=True.
The scoring cutoff (2026-01-01) has no label and no rows."""
import pandas as pd
from .config import ASOF, CC, CUTOFFS, DIRS, LABELLED, TEST_CUTOFF
from .population import Context


def label(t, ctx: Context) -> pd.DataFrame:
    t = pd.Timestamp(t); end = t + pd.offsets.MonthBegin(1)
    out = pd.DataFrame(index=ctx.clients.client_id); out["label_end"] = end
    o = ctx.prod[ctx.prod.product_name.isin(CC) & (ctx.prod.start >= t) & (ctx.prod.start < end)].drop_duplicates("client_id").set_index("client_id")
    out["target"] = o.product_name.reindex(out.index).fillna("none"); out["days_to_open"] = (o.start - t).dt.days.reindex(out.index)
    out["target_gold"] = (out.target == "amex_gold").astype(int); out["target_platinum"] = (out.target == "amex_platinum").astype(int)
    out.insert(0, "cutoff_date", t)
    return out.reset_index()


def build_labels(ctx: Context):
    DIRS["labels"].mkdir(parents=True, exist_ok=True)
    main = pd.concat([label(t, ctx) for t in LABELLED], ignore_index=True)
    test = label(TEST_CUTOFF, ctx)
    main.to_csv(DIRS["labels"] / "label_next_month.csv", index=False); test.to_csv(DIRS["labels"] / "label_next_month_TEST.csv", index=False)
    return {"label_next_month": len(main), "label_next_month_TEST": len(test)}
