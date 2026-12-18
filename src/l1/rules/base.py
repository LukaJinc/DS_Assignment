"""What a rule is, and how rules are frozen and counted.

A Rule has two small functions so thresholds can be learned again inside every cross-validation fold:
    fit(train_df)         -> params (a plain dict of numbers/strings: thresholds, chosen columns, tree dump)
    apply(df, params)     -> per-row 0/1 selection (kind 'select') or per-row score (kind 'score')
    scope(df)             -> which rows the rule is about (new-client track, established track); evaluation happens inside that scope only
The rule builder fits on the explore fold only, then freezes the params to data/outputs/l1/rules/<notebook>_frozen.json together with how many
rules and threshold variants were examined (the multiple-comparison count). The evaluator reads that file and nothing else."""
import hashlib, json, datetime as dt
from dataclasses import dataclass, field
from typing import Callable
import pandas as pd
from ..config import OUT

RULES_DIR = OUT / "rules"
RESULTS = RULES_DIR / "rule_results.csv"


@dataclass
class Rule:
    rule_id: str
    description: str
    columns: list                  # feature columns the rule reads
    track: str                     # 'new-client', 'established' or 'all'
    kind: str                      # 'select' or 'score'
    fit: Callable
    apply: Callable
    exploratory: bool = False      # True if it was added after the rule list was fixed (kept for the catalogue code)
    scope: Callable = None         # df -> bool mask of the rows the rule is about (its track); None = every candidate row. Lift is measured inside the scope.
    family: str = ""               # rules that are threshold variants of one idea share a family name


def _digest(body): return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def freeze(notebook, scheme, blocks, rules, params, n_examined, note=""):
    """Write the frozen rule file. params: {rule_id: fitted params}. n_examined: every rule x threshold variant looked at on explore."""
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    body = dict(notebook=notebook, scheme=scheme, blocks=list(blocks), created=dt.datetime.now().isoformat(timespec="seconds"), n_examined=int(n_examined), note=note,
                rules=[dict(rule_id=r.rule_id, description=r.description, columns=r.columns, track=r.track, kind=r.kind, family=r.family, exploratory=r.exploratory, params=params[r.rule_id]) for r in rules])
    body["sha256"] = _digest({k: v for k, v in body.items() if k != "created"})
    (RULES_DIR / f"{notebook}_frozen.json").write_text(json.dumps(body, indent=1, default=str)); return body["sha256"]


def load_frozen(notebook):
    body = json.loads((RULES_DIR / f"{notebook}_frozen.json").read_text()); h = body.pop("sha256")
    if _digest({k: v for k, v in body.items() if k != "created"}) != h: raise ValueError(f"{notebook}: the frozen file was changed after it was written")
    body["sha256"] = h; return body


def write_results(notebook, rows):
    """One file per notebook key (<key>_results.csv) so evaluators can run side by side; rule_results.csv is the concatenation of all of them."""
    RULES_DIR.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).assign(notebook=notebook).to_csv(RULES_DIR / f"{notebook}_results.csv", index=False)
    combine_results()


# Keys from the later follow-up analyses (the retired rule-search notebooks are in archive/): their rows stay in <key>_results.csv and
# are not added to rule_results.csv, which keeps the counts of the first search (587 variants, 315 decidable cells).
FOLLOW_UP_KEYS = {"8_savings_closure", "9_ideas_B", "9_ideas_C", "11_catalogue"}


def combine_results():
    parts = [pd.read_csv(p) for p in sorted(RULES_DIR.glob("*_results.csv"))
             if p.name != RESULTS.name and p.name.removesuffix("_results.csv") not in FOLLOW_UP_KEYS]    # rule_results.csv itself also matches the glob
    if parts:
        d = pd.concat(parts, ignore_index=True); d["fold"] = d.fold.str.replace(r"^(validate:\d{4}-\d{2})-\d{2}$", r"\1", regex=True)   # one label per validate month
        d.to_csv(RESULTS, index=False)


def in_scope(rule, df):
    """Rows of df the rule is about (all rows if it has no scope)."""
    return df[rule.scope(df)] if rule.scope is not None else df
