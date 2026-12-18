"""MLflow models (pyfunc, logged from code). Each *_model.py defines a PythonModel and registers it with mlflow.models.set_model; the logic is the research code
(src.l3.build_all, src.l2.apply), imported when the model predicts, so the model file itself stays small."""
