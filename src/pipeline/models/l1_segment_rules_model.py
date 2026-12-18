"""l1_segment_rules: the five frozen layer 1 segments.

Input   one row per CANDIDATE of ONE as-of date, in client_id order: client_id, as_of_date and the rule features
        (tenure_at_cutoff, open_any_365d, loan_age_days_oldest, income_monthly, premium_at_cutoff).
Output  client_id + one boolean column per segment + n_segments.
BATCH SCORER ONLY: a ranking segment is the top 10% of the whole candidate list, so scoring a row on its own, or a part of the list, gives a different answer.
That is why predict() refuses more than one date, unsorted or duplicated clients. Do not serve it row by row (mlflow models serve)."""
import json
import mlflow, pandas as pd


class L1SegmentRules(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.rules = pd.read_csv(context.artifacts["rules"]).drop_duplicates("rule_id").set_index("rule_id")
        self.settings = json.load(open(context.artifacts["settings"]))

    def predict(self, context, model_input, params=None):
        from src.l3.build_all import segment_flags_from
        d = model_input
        if d.as_of_date.nunique() != 1: raise ValueError("one as-of date per call: a ranking segment is the top 10% of ONE date's candidate list")
        if not d.client_id.is_monotonic_increasing or d.client_id.duplicated().any(): raise ValueError("rows must be one per client, in ascending client_id order (the tie-break is positional)")
        S = segment_flags_from(d.set_index("client_id"), self.rules, pd.Timestamp(d.as_of_date.iloc[0]))
        S["n_segments"] = S.sum(axis=1).astype("float64")
        return S.reset_index()


mlflow.models.set_model(L1SegmentRules())
