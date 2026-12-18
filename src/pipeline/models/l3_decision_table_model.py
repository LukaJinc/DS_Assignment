"""l3_decision_table: the L3 decision table for one as-of date. Composes the five segments (l1_segment_rules), the layer 2 client table (l2_benefit), the risk cut
and the evidence group. Nothing is fitted here and no outcome is read; the risk cut and the gate value per point are policy settings (settings.json).

Input   candidates of ONE as-of date, client_id order: client_id, as_of_date, risk_category, the rule features and the l2_facts columns (src.pipeline.frames.scoring_input).
Output  one row per candidate: segment flags, n_segments, the layer 2 reasons, risk_excluded, evidence_group (A..E, X) and its label, and the pilot cell, angle and offered card
        (pilot_cell 1..3 or 0, pilot_angle, offer_card). Same columns as data/outputs/l3/l3_client_table.csv.
Who is called and who is control is NOT a model output: it is decided once per client and stored by `cli pilot_assign` (src/pipeline/pilot.py), so a daily re-score cannot change it.
It also carries what the later voice-bot step needs: the card terms (fitted/facts.json) and the reason registry (reason_registry.csv).
BATCH SCORER ONLY, for the same reason as l1_segment_rules."""
import json
import mlflow, pandas as pd


class L3DecisionTable(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.pipeline import l2io
        self.rules = pd.read_csv(context.artifacts["rules"]).drop_duplicates("rule_id").set_index("rule_id"); self.selected = pd.read_csv(context.artifacts["selected"]).set_index("segment")
        self.fitted, self.facts = l2io.load(context.artifacts["fitted"]); self.settings = json.load(open(context.artifacts["settings"]))

    def predict(self, context, model_input, params=None):
        from src.l2 import apply as l2
        from src.l3.build_all import decide
        from src.pipeline.blocks import l2_facts
        from src.pipeline.frames import RULE_COLS
        d = model_input
        if d.as_of_date.nunique() != 1: raise ValueError("one as-of date per call")
        if not d.client_id.is_monotonic_increasing or d.client_id.duplicated().any(): raise ValueError("rows must be one per client, in ascending client_id order")
        d = d.set_index("client_id"); asof = pd.Timestamp(d.as_of_date.iloc[0])
        L2t = l2.apply(d[[c["column"] for c in l2_facts.CATALOG]], self.fitted, F=self.facts)
        return decide(d[RULE_COLS], L2t, self.rules, self.selected, asof).reset_index()


mlflow.models.set_model(L3DecisionTable())
