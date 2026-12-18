"""Layer 3 checks: `python -m src.l3.checks` (run build_all first)."""
import re
from pathlib import Path
import numpy as np, pandas as pd
from src.l1.config import DIRS, ASOF
from src.l1.rules.catalogue import REPORTS
from . import build_all as B
from . import pilot as P
from .config import OUT, RISK_EXCLUDE, SEGMENTS, GROUPS, CELLS, CONTROL_SHARE

RESULTS = []


def check(name):
    def deco(f):
        try: f(); RESULTS.append((name, True, ""))
        except AssertionError as e: RESULTS.append((name, False, str(e)))
        return f
    return deco


T = pd.read_csv(OUT / "l3_client_table.csv", index_col=0)
CODE = "\n".join(p.read_text() for p in Path(__file__).parent.glob("*.py") if p.name not in ("checks.py", "risk_check.py", "join_probe.py"))


@check("no outcome is read and the test month is not opened: no labels, targets or allow_test in the layer 3 build")
def _():
    assert not re.search(r"label_next_month|allow_test|\.target|\"target\"|TEST_CUTOFF|december", CODE, re.I), "outcome or test reference found"


@check("nothing is fitted: no optimiser, regression or fit call in the layer 3 build")
def _():
    assert not re.search(r"minimize|Logistic|\.fit\(|polyfit|lstsq", CODE)


@check("population: one row per layer 1 candidate at the scoring date, unique, no lapsed client")
def _():
    sp = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"]); sp = sp[sp.cutoff_date == ASOF]
    cand = set(sp[sp.status == "candidate"].client_id); lap = set(sp[sp.status == "lapsed_amex"].client_id)
    assert set(T.index) == cand and T.index.is_unique and not (set(T.index) & lap), (len(T), len(cand))


@check("segments: sizes are 10% of the candidate list for rankings, the premium group is exactly the premium holders")
def _():
    n = len(T)
    for s in SEGMENTS:
        if s == "P4": assert (T["seg_P4"] == (T.premium == 1)).all()
        else: assert T[f"seg_{s}"].sum() == int(round(n * 0.10)), (s, T[f"seg_{s}"].sum())


@check("segments: the same function reproduces the saved 2025-11-01 membership (group exact; rankings equal size and identical apart from clients tied at the cut)")
def _():
    cut = pd.Timestamp("2025-11-01"); rules = pd.read_csv(REPORTS / "11_l1_rule_table.csv").drop_duplicates("rule_id").set_index("rule_id")
    sp = pd.read_csv(DIRS["spine"] / "spine.csv", parse_dates=["cutoff_date"]); idx = pd.Index(sp[(sp.cutoff_date == cut) & (sp.status == "candidate")].client_id.values, name="client_id")
    ours = B.segment_flags(idx, rules, cut)
    mem = pd.read_csv(DIRS["catalogue"] / "membership_B.csv.gz" if "catalogue" in DIRS else "data/outputs/l1/catalogue/membership_B.csv.gz", parse_dates=["cutoff_date"])
    mem = mem[mem.cutoff_date == cut].set_index("client_id").reindex(idx)
    feats = B._feature_frame(sorted({rules.loc[s.split("@")[0], "feature"] for s in SEGMENTS}), cut).reindex(idx)
    for s in SEGMENTS:
        saved = mem[s].to_numpy() > 0; mine = ours[s].to_numpy()
        if s == "P4": assert (saved == mine).all(), "P4 differs"; continue
        assert saved.sum() == mine.sum(), (s, saved.sum(), mine.sum())
        r = rules.loc[s.split("@")[0]]; x = (r.direction * feats[r.feature]).fillna(-np.inf).to_numpy(); thr = np.sort(x)[::-1][mine.sum() - 1]
        strict = x > thr
        assert strict[saved].sum() == strict.sum() and strict[mine].sum() == strict.sum(), f"{s}: a client strictly inside the cut is missing"


@check("risk cut: exactly the high and very_high clients are group X, and no other group contains one")
def _():
    ex = T.risk_category.isin(RISK_EXCLUDE)
    assert ((T.evidence_group == "X") == ex).all() and T.risk_excluded.equals(ex)


@check("evidence groups: exhaustive, exclusive and each follows its rule")
def _():
    assert set(T.evidence_group) <= set(GROUPS) and T.evidence_group.notna().all()
    e = T[T.evidence_group.isin(list("ABCD"))]
    assert (e.n_segments > 0).all() and (~e.risk_excluded).all()
    a, b, c, d = (T[T.evidence_group == k] for k in "ABCD")
    assert (a.premium == 1).all() and (b.premium == 0).all() and (a.points_label == "all").all() and (b.points_label == "all").all() and (c.points_label != "all").all()
    assert (~d.l2_can_size).all() and a.l2_can_size.all() and b.l2_can_size.all() and c.l2_can_size.all()
    assert ((T.evidence_group == "E") == ((T.n_segments == 0) & ~T.risk_excluded)).all()


@check("funnel: each step is no larger than the one before and the last step equals groups A and B")
def _():
    f = pd.read_csv(OUT / "funnel.csv").clients.tolist()
    assert all(f[i] >= f[i + 1] for i in range(len(f) - 1)) and f[-1] == int(T.evidence_group.isin(["A", "B"]).sum()) and f[0] == len(T)


@check("join: every candidate has a layer 2 row (spend flag known) and the default card is Gold for everyone")
def _():
    assert T.has_spend.notna().all() and (T.default_card == "amex_gold").all()


@check("pilot cells: exclusive, each client fits the first cell it qualifies for, nobody risk-excluded or without spend or segment is in one")
def _():
    ok = ~T.risk_excluded & (T.n_segments > 0) & T.has_spend
    c1 = ok & (T.seg_P4 == 1) & (T["case_plat_over_gold_v0.005"] == "all")
    c2 = ok & ~c1 & T.short_history & T.points_label.isin(["all", "some"])
    c3 = ok & ~c1 & ~c2 & ~T.short_history & (T.points_label == "all")
    want = np.select([c1, c2, c3], [1, 2, 3], default=0)
    assert (T.pilot_cell.to_numpy() == want).all(), "cell differs from the stated rule"
    assert not T[T.pilot_cell > 0].risk_excluded.any() and T[T.pilot_cell > 0].has_spend.all() and (T[T.pilot_cell > 0].n_segments > 0).all()
    assert set(T.pilot_cell) <= {0, 1, 2, 3}


@check("pilot angle decides the card: Platinum only in cell 1 (premium), Gold in cells 2 and 3, none outside; the table's default card is not the offer")
def _():
    for c, (angle, card, _w) in CELLS.items():
        d = T[T.pilot_cell == c]; assert len(d) > 0 and (d.pilot_angle == angle).all() and (d.offer_card == card).all(), c
    assert (T[T.pilot_cell == 0][["pilot_angle", "offer_card"]] == "none").all().all()
    assert (T[T.pilot_cell == 1].premium == 1).all() and (T[T.offer_card == "amex_platinum"].pilot_cell == 1).all()


@check("pilot arms: exactly 20% control in every cell, same result on a second run and on shuffled rows, nobody outside a cell is assigned")
def _():
    a = P.assign(T, "check", "w1"); b = P.assign(T.sample(frac=1, random_state=3), "check", "w1")
    assert a.equals(b), "the draw depends on row order or is not reproducible"
    assert set(a.pilot_cell) == {1, 2, 3} and a.client_id.is_unique and len(a) == int((T.pilot_cell > 0).sum())
    for c, g in a.groupby("pilot_cell"): assert (g.arm == "control").sum() == int(round(CONTROL_SHARE * len(g))), c
    assert not P.assign(T, "other", "w1").equals(a), "a different pilot id must give a different draw"


@check("pilot arms: assigned once - a later wave skips clients that already hold an arm, and each wave splits its own new clients exactly")
def _():
    a = P.assign(T, "check", "w1")
    later = P.assign(T, "check", "w2", already=a.client_id.iloc[: len(a) // 2])
    assert not set(later.client_id) & set(a.client_id.iloc[: len(a) // 2]), "a client was assigned twice"
    assert len(later) == len(a) - len(a) // 2
    for c, g in later.groupby("pilot_cell"): assert (g.arm == "control").sum() == int(round(CONTROL_SHARE * len(g))), c


if __name__ == "__main__":
    for n, ok, m in RESULTS: print("PASS" if ok else "FAIL", n, m)
    print(f"{sum(o for _, o, _ in RESULTS)}/{len(RESULTS)} pass")
