"""The demo clients (assignment: 5 to 10 clients chosen from self-defined segments). Chosen by a fixed rule from the decision table only; no outcome is read.

Six clients from the pilot cells, each of them in the call arm of a demo draw (src/l3/pilot.assign, pilot id 'demo': a stand-in for the real pilot assignment):
  cell 1 premium_platinum    : the two lowest client ids;
  cell 2 newcomer_gold       : the lowest premium and the lowest non-premium client (the premium rate of points differs: 1.8 vs 1.5 for Gold);
  cell 3 steady_spend_gold   : the two lowest client ids (no premium client lands in this cell: premium clients with debit spend go to cell 1 or a Platinum-less cell 2).
Two edge cases that must get NO text: a newcomer in a segment without debit spend (nothing to base a reason on) and a client cut by the risk rule although in a segment."""
import pandas as pd
from src.l3 import pilot

DEMO_PILOT = "demo"


def pick(table: pd.DataFrame) -> list:
    arms = pilot.assign(table, DEMO_PILOT, "w1"); call = set(arms[arms.arm == "call"].client_id)
    t = table.sort_index(); chosen = []
    c1 = t[(t.pilot_cell == 1) & t.index.isin(call)]; chosen += list(c1.index[:2])
    c2 = t[(t.pilot_cell == 2) & t.index.isin(call)]; chosen += [c2[c2.premium == 1].index[0], c2[c2.premium == 0].index[0]]
    c3 = t[(t.pilot_cell == 3) & t.index.isin(call)]; chosen += list(c3.index[:2])
    newcomer_no_spend = t[(t.pilot_cell == 0) & t.short_history & ~t.has_spend & ~t.risk_excluded & (t.n_segments > 0)]
    risk_cut = t[(t.pilot_cell == 0) & t.risk_excluded & (t.n_segments > 0)]
    chosen += [newcomer_no_spend.index[0], risk_cut.index[0]]
    return [int(c) for c in chosen]
