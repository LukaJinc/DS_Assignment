# Voice bot, step 1: the fact pack

The fact pack is the only thing the script-writing step may see about a client and a card. Code: `src/voice/` (`terms.py` reads the fact sheet, `factpack.py` builds, `demo.py` picks the demo clients, `checks.py` 14 checks).
Run: `python -m src.voice.build_all` then `python -m src.voice.checks`. Decided 2026-12-18; nothing here reads an outcome.

## Why a separate pack
The grading rule is that a script may not state any term that is absent from the fact sheet or the data. A prompt that says "do not mention income" is a request; a pack that does not contain income is a guarantee.
So the pack is built from an allowlist, never by dropping columns from the decision table, and the later steps (prompt, model call, script checker) read the pack only.

## What a record holds
| Part | Content | Shown to the language model |
|---|---|---|
| `meta` | client id, cell, angle, card, arm, status, reason, fact-sheet hash, settings | no (labelling and audit) |
| `llm_input.card` | name, network, maximum limit, annual fee, how to apply: the sheet's words for the offered card only; points per GEL for this client's tier (premium or standard) from the points table | yes |
| `llm_input.reasons` | one or two plain data facts: the angle's fact (premium subscription / joined recently / pays with the debit card) and, for a premium client in a Gold cell, the premium fact | yes |
| `llm_input.must_include`, `may_say`, `must_not_say` | the three lists of the fact sheet, word for word | yes |
| `llm_input.also_never` | project rules the sheet does not state: no grace-period days, no GEL value of a point, no reward values of offers, nothing about income, risk, balances, spending amounts, age or city, no other card | yes |
| `llm_input.allowed_numbers` | every number in the card terms; the later script checker lets only these (and number words for them) through | yes |

Clients with no cell or in the control arm get a record with `meta` only (reason: risk cut, no segment, no debit spend, or not in the call arm): no text is ever written for them.

## Decisions
- **Angle decides the card and the reason** (user, 2026-12-18): premium goes with Platinum, a newcomer and a steady spender with Gold.
- **No layer 2 number is spoken.** Points clear the fee only under an assumed value per point, and the sheet gives points no value, so the pack carries the rate and the limit, not "your points would pay the fee". Layer 2 decided who is in a cell; it does not write the call.
- **Welcome bonus is out of the pack** (`MENTION_WELCOME_BONUS = False`) until the user decides; with the setting off the language model cannot see it. A check switches it on and compares with the sheet.
- **Interest rate, minimum payment and cash fee are not in the pack.** They are listed terms but not benefits, and an outbound pitch that quotes them invites a personal-rate statement the sheet forbids.
- **Tenure is never a number** ("joined the bank recently"): it is known to plus or minus a month (decision C1).
- **Debit use**: "you pay with your debit card with us" is true for every cell client (the cells require debit spend); no amount or frequency is given.
- **Offers are not used** (units unspecified, not in the fact sheet).

## Demo clients (8)
Rule in `src/voice/demo.py`, from the table only, each in the call arm of a demo draw (pilot id `demo`, a stand-in for the real assignment):

| Clients | Why |
|---|---|
| 47, 60 (cell 1) | the two lowest ids: premium, Platinum, premium rate 2.4 |
| 530, 41 (cell 2) | the lowest premium and the lowest non-premium newcomer: Gold at 1.8 and at 1.5 points per GEL |
| 11, 26 (cell 3) | the two lowest ids: steady spenders, Gold at 1.5 (no premium client falls in this cell) |
| 71 | newcomer in a segment without debit spend: nothing to base a reason on, no text |
| 121 | in a segment but cut by the risk rule: no text |

Files: `outputs/voice/demo/<client_id>.json` (tracked). All packs of a run: `data/outputs/voice/factpacks.jsonl`.

## What the checks prove (each was mutation-tested)
Allowlisted keys only; no client, risk, income, segment or layer 2 content in the model input; the card terms equal the sheet for the offered card and carry nothing of the other card; the points rate equals the points table for the client's tier; the angle decides card and reason; welcome offer absent (and equal to the sheet when on); the three sheet lists verbatim; the allowed numbers equal the numbers in the terms; only the call arm gets a pack; identical bytes on a rebuild and on a shuffled table; no-call reasons follow the table; the demo set is as described.

## Next
1. Prompt (`prompts/`): role and channel, hard rules from the pack, style (short, spoken, numbers as words), structured output (script and the facts used).
2. Language and speech engine (open: English or Georgian), LLM and key handling (environment variable, never in the repository).
3. Script checker in code: numbers against `allowed_numbers`, forbidden phrases, required elements, length; regenerate or fall back to a template.
4. Pipeline step "text generation and evaluation" in MLflow (see the notes in `data/notes.txt`), reading the call arm of `pilot/assignment`.
