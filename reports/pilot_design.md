# Pilot design

What the call-and-control pilot looks like, and what the voice-bot step may start from. Decisions are from 2026-12-18. Nothing here is fitted to outcomes.

## What is tested
Does calling a client change whether they open an Amex Gold or Platinum within 90 days? Layer 1 shows who is likely to open (propensity), not who a call persuades, so only
a randomised no-call control can answer this.

## Cells and angles
The angle of the call decides the card. Each client sits in exactly one cell and is tested for cell 1, then 2, then 3. Cells are never pooled: each has its own control.

| Cell | Angle | Card | Who | Clients at 2026-01-01 |
|---|---|---|---|---|
| 1 | premium_platinum | amex_platinum | in the premium segment, has debit spend, Platinum's extra points pay its extra fee in every reading (lowest assumed value per point) | 600 |
| 2 | newcomer_gold | amex_gold | tenure 6 months or less, in a segment, has debit spend, Gold points clear in all or some readings | 368 |
| 3 | steady_spend_gold | amex_gold | tenure over 6 months, in a segment, has debit spend, Gold points clear in every reading, not in cell 1 | 468 |

Not in a cell, so no call is planned: clients cut by the risk rule (high and very high), clients in none of the five segments, clients with no debit spend, and older clients whose points clear in only some readings.
Rules: `src/l3/config.py` (CELLS), applied by `assign_cell` in `src/l3/build_all.py`; columns `pilot_cell`, `pilot_angle`, `offer_card` of the Layer 3 decision table (registered model `l3_decision_table`).

## Control and assignment
- 20% of every cell is control (no call), the other 80% is called. The share is exact per cell and wave.
- Inside a cell, clients are ordered by a hash of (pilot id, seed, client id); the first 20% are control. The draw does not depend on row order and anyone can reproduce it (`src/l3/pilot.py`).
- A client is assigned once and keeps the arm for the whole pilot. Assignments are appended to the store table `pilot/assignment` and never changed; a later wave adds only clients not yet assigned, each wave split exactly.
- Starting a pilot is a separate command, `python -m src.pipeline.cli pilot_assign --pilot-id <id>`. It is not part of `bootstrap` or the daily job, so a daily re-score cannot move anyone.
- Outcome: opens an Amex within 30, 60 and 90 days of the call date; for control the same dates. Also read: 90-day retention of opened cards (the welcome-bonus question) and opt-out or complaint rate.

## What the text-writing step reads
Only rows of `pilot/assignment` with arm = `call`. Each client's text is written from the facts in the decision table for the angle and card of that client (points rate, limit and fee from the fact sheet,
plus the data facts behind the reason). Control clients get no text and no call.

## Size needed per cell
To detect a doubling of the opening rate (80% power, 5% significance), rough, with base rates taken from this data set. The bank's own base rates must replace them before the sizes are fixed;
a lower base rate needs a bigger cell.

| Cell | Opening rate assumed | Control needed | Cell size needed (80 / 20) | This data set |
|---|---|---|---|---|
| 1 | 3.4% | about 650 | about 3,300 | 600 |
| 2 | 6% | about 350 | about 1,800 | 368 |
| 3 | 3% | about 750 | about 3,700 | 468 |

The 10,000-client file is a sample, so it cannot power the pilot (it would detect only effects of about 2.4 to 2.5 times the base rate); it supports the design and the sizing. The bank needs about
5 to 8 times these cell sizes, and the newcomer cell also fills over time as new clients join.

## Still open
- Whether the script may mention the welcome bonus (the fact sheet allows it; early closers look like use-then-close). Do not mix it into this pilot's angles; test it later as a second factor, because it multiplies the arms.
- Why 2025 cards closed early: the data has no closure reasons.
- Script language, LLM and speech engine; volume and budget; win-back of lapsed clients (they are not candidates here).
