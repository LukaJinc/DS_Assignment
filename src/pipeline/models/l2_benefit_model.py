"""l2_benefit: Layer 2 facts + the fitted estimates -> the Layer 2 client table (points under two readings, whether the card pays its fee, months open in the first
year, expected extra spend, offers). The estimates and the bank facts travel in the artifact folder `fitted/` (made by the l2_fit run).
Input: one row per client with the l2_facts columns. Row by row is fine: nothing here depends on the other rows."""
import mlflow, pandas as pd


class L2Benefit(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.pipeline import l2io
        self.fitted, self.facts = l2io.load(context.artifacts["fitted"])

    def predict(self, context, model_input, params=None):
        from src.l2 import apply as l2
        return l2.apply(model_input.drop(columns=["as_of_date"], errors="ignore"), self.fitted, F=self.facts).reset_index()


mlflow.models.set_model(L2Benefit())
