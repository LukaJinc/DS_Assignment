"""Save / load the fitted Layer 2 estimates (and the bank facts they were fitted with) as a plain folder, so a registered model carries them as an artifact
and never reads the raw fact sheet or the clean tables at prediction time."""
import json
from pathlib import Path
import pandas as pd

FILES = dict(params="params.csv", cells="cells.csv", uplift="uplift.csv")


def facts_to_json(F: dict) -> dict:
    return dict(fee=F["fee"], welcome=F["welcome"], limit=F["limit"], rate=[[c, t, v] for (c, t), v in F["rate"].items()])


def facts_from_json(d: dict) -> dict:
    return dict(fee=d["fee"], welcome=d["welcome"], limit=d["limit"], rate={(c, t): v for c, t, v in d["rate"]})


def save(folder, fitted: dict, F: dict) -> Path:
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for k, f in FILES.items(): fitted[k].to_csv(folder / f, index=False)
    (folder / "facts.json").write_text(json.dumps(facts_to_json(F), indent=1)); return folder


def load(folder) -> tuple[dict, dict]:
    folder = Path(folder); fitted = {k: pd.read_csv(folder / f) for k, f in FILES.items()}
    return fitted, facts_from_json(json.loads((folder / "facts.json").read_text()))
