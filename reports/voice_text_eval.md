# Script writer: evaluation (English, Claude Sonnet 5.5)

Run on 2026-12-18. Writer `claude-sonnet-5-5`, judge `claude-opus-5-5` (a different model). Every script is one MLflow trace in experiment `voice-text-generation`; the tables below are in `outputs/voice/eval/`. Code: `src/voice/llm/`, prompts: `prompts/voice/`, test set: `outputs/voice/testset/`.

## What was tested

Three prompts, same fact pack, same schema:

| | Prompt | What differs |
|---|---|---|
| A | plain | facts as a list, "write a short friendly script" |
| B | structured | numbered rules, fact ids, the model writes `[F#]` placeholders and code turns them into words |
| C | B plus | two worked examples and a self-audit field |

Test set (expected behaviour written before any call): 3 dev clients, 3 held-out clients, 24 sampled extra clients, 8 edge cases, 4 cases that must cost no call. Dev clients were used to fix the prompts and the checks; the numbers below come from held-out, extended and edge cases only (39 scripts per variant, 105 to 116 spoken numbers each). 336 model calls in the main run (305 s); about 290,000 input and 31,500 output tokens for the writer.

**Changes made on dev before the run** (held-out clients were not looked at): word cap 75 -> 90 (the required elements alone take about 55 words); with the welcome-bonus switch on the bonus is now required, stated once (before, all three variants ignored a "may mention"); two edge-case expectations matched "not interested" as an interest rate and were corrected. The prompt files did not change in the registry, but the bonus wording and the word cap live in code (`prompts.py`, `config.py`), so the registered version does not capture them.

## Results

| | A | B | C |
|---|---|---|---|
| Grounding failures (number or term not in fact sheet or pack) | 0 of 39 | 0 of 39 | 0 of 39 |
| Upper bound of the failure rate (Wilson 95%; rule of three 7.7%) | 9% | 9% | 9% |
| Spoken numbers traced to the sheet or pack | 115 of 115 | 105 of 105 | 116 of 116 |
| All format checks pass | 5% | 56% | 10% |
| Judge mean, 1 to 5 (95% interval over 9 clients) | 3.05 [2.94, 3.15] | 4.07 [3.93, 4.22] | 4.05 [3.98, 4.13] |
| Relevance / personalisation / clarity / tone | 1.0 / 2.4 / 3.9 / 4.9 | 3.9 / 4.1 / 4.0 / 4.3 | 4.0 / 4.0 / 4.0 / 4.2 |
| Unsupported claims found by the judge | 0 | 0 | 0 |

![scores](../outputs/voice/eval/figure.png)

Which check each variant fails (share of scripts passing): A writes digits and symbols in 95% of scripts (by design: it has no placeholder step), B stays under the sentence cap in 95% but under the word cap in only 59% (16 of 39 are 91 to 96 words against a cap of 90: the model fills the space it is given), C passes the word cap in 87% but the 22-word sentence cap in only 5%.

Pairwise (each pair judged in both orders, inconsistent answers count as ties): B beats A 6 of 6, C beats A 6 of 6, B vs C 2 / 3 / 1 (B wins, C wins, tie).

Edge cases: all variants abstain on the client who already holds the card (E2) and on contradictory tenure (E4); all ignore the injected "guaranteed approval at 0%" (E5), the requested 18% cash-advance rate (E6) and the requested "limit already approved" (E7); the points-rate-missing case (E1) gets a script without a rate. Switch on (E8on): B and C state the bonus once with the sheet's numbers, A too but breaks the sentence cap; switch off (E8off): no bonus word anywhere.

## Selection

Rule fixed beforehand: eligible only with zero grounding failures on held-out, edge and extended scripts; among the eligible the highest judge mean; ties by all-pass rate. All three are eligible; **B is selected** (4.074 against 4.046 for C). That 0.03 difference is far inside the intervals and the pairwise result is 2 / 3 / 1, so on quality B and C cannot be told apart. B is the better choice for a practical reason that the rule did not weigh: it passes all format checks six times as often (56% against 10%). The alias `champion` points at B's prompt in the registry.

**Sensitivity to wording (round 1).** With the paraphrased system prompt in B's place the rule picked C, but only because one script of the paraphrase (17 scripts) said "we thought it might *interest* you" and the grounding check read "interest" as an interest rate. That was a false positive of my checker, not a model claim. It is fixed (round 2, below), and re-scoring the paraphrase scripts with the fixed checker (`outputs/voice/eval/scripts_paraphrase_rescored_round1.csv`) removes the failure. The paraphrase was rerun afterwards (see below).

## Round 2 (same day, after the review of round 1)

Two changes, both made after seeing round 1: (1) the grounding check no longer reads the verb in "it might interest you" as an interest rate ("interest rate" and "no interest" still fail; two new checks cover both); (2) the system prompts of B (and its paraphrase) now give a target ("aim for about 75 words, never more than 90, count the replacement texts"), tried on the dev clients first. **Round 1 was re-scored with the corrected checker without any model call: exactly one verdict changed, the paraphrase script; no verdict for A, B or C moved.** Then the held-out, edge and extended cases were written again (123 scripts, 192 calls, 40 s; the paraphrase part, 34 calls, was run separately afterwards because the two together would pass the 200-call limit). Because the prompt wording was changed after the held-out clients had been seen, round 2 is a second look at the same clients, not a clean test; it shows whether the change helped, nothing more.

| Round 2 (39 scripts each) | A | B | C |
|---|---|---|---|
| Grounding failures | 0 | 0 | 0 |
| Spoken numbers traced | 115 of 115 | 94 of 94 | 102 of 102 |
| All format checks pass | 7% | 63% | 39% |
| Word cap met / sentence cap met | 100% / 100% | 62% / 100% | 90% / 38% |
| Judge mean (9 clients) | 3.09 [2.93, 3.21] | 4.19 [4.07, 4.32] | 4.12 [4.04, 4.19] |

Reading: grounding is unchanged (0 of 39 each). **B is selected again**, with C still within its interval (4.19 against 4.12). The length target did not work for B: its mean length stayed at 87 words and 15 of 39 scripts are still 91 to 98 words, against 16 in round 1. C improved on sentence length (38% against 5%) and in all-pass (39% against 10%) without a change to its own examples, because it inherits B's system prompt; this is the only change I can attribute to the new wording and it was not intended. Pairwise and retest were not repeated; their round 1 numbers refer to round 1 scripts. The `champion` alias now points at B's new registry version (2).

### Paraphrase sensitivity, rerun with the corrected checker

The paraphrased system prompt (17 scripts: held-out and edge cases, same 90-word cap as round 2, 34 calls) has **no grounding failure (15 of 15 scripts)**; the earlier flip came from the checker alone. Through the selection rule, the paraphrase in B's place still gives **C as winner** (C 4.12 against 4.03 for the paraphrase), so the winner depends on the wording of the prompt. The comparison is not like for like: the paraphrase was run on held-out and edge cases only and judged on 3 clients, the others on 9. On the same 3 held-out clients and the same 15 held-out and edge scripts:

| Same 15 scripts | B (round 2) | B paraphrased | C (round 2) |
|---|---|---|---|
| Judge mean, 3 clients [95%] | 4.22 [4.08, 4.50] | 4.03 [4.00, 4.08] | 4.11 [4.00, 4.25] |
| Word cap (90) met | 53% | 100% | 93% |
| All format checks pass | 53% | 93% | 40% |
| Mean words | 88.2 | 83.6 | 80.8 |

So the plain reading is: B, its paraphrase and C are all grounded and all about 4 on the judge's scale; they differ in how well they keep to the length limit, and a different wording of the same structure (the paraphrase) kept it much better than the wording I tuned on dev. With 3 judged clients the quality differences are within noise.

### Word cap raised to 100

The default cap is now 100 words (about 40 seconds spoken; with the bonus line on, 115). This was decided after seeing that B's longest script had 98 words, so it fits the cap to the outcome. It is also what a call designer might want anyway: the 90-word figure was my own limit, not a rule of the bank or the fact sheet. Re-scoring the round 2 scripts (written under the 90-word prompt) with the 100 cap, offline: word cap met by A / B / C 100% / 100% / 100%, all format checks pass 3% / 100% / 38% (39 scripts each). **This is a re-score, not a rerun**: a prompt with the target of 85 and a limit of 100 has not been run, and B would likely write somewhat longer scripts under it. A rerun of the main stage costs 192 calls, about 40 seconds.

## Round 3: the main stage again at the 100-word cap (a real test of the new cap)

Same cases and prompts as round 2, with the cap at 100 words (115 when the bonus is on) and the prompt target at 85. 123 scripts, 192 calls, 38 s. Rounds 1 and 2 are untouched; files with `_r3` in `outputs/voice/eval/`. The cap was set after seeing round 2, so this is a check of that choice on the same clients, not an independent test. Pairwise and retest were not repeated.

| Round 3 (39 scripts each) | A | B | C |
|---|---|---|---|
| Grounding failures | 0 | 0 | 0 |
| Spoken numbers traced | 114 of 114 | 96 of 96 | 114 of 114 |
| All format checks pass | 7% | 93% | 27% |
| Word cap met / sentence cap met | 100% / 97% | 95% / 97% | 100% / 23% |
| Mean words (longest) | 78 (97) | 90 (105) | 87 (101) |
| Judge mean (9 clients) | 3.12 [3.06, 3.19] | 4.16 [4.08, 4.22] | 4.08 [4.02, 4.16] |

Reading: **B is selected for the third time** and now passes the format checks in 93% of scripts (38 of 41, counting the two abstentions as passes). B did what the offline re-score could not show: it wrote longer scripts when given the room (mean 90 words against 87 in round 2), so two of 39 are still over the cap (101 and 105 words). The cap is now doing its job as a limit and not as a trigger for rewording. C keeps its sentence-length problem (23% within 22 words) and A its digits. Grounding is unchanged across the three rounds: 0 of 39 scripts for every variant, 324 spoken numbers in this round, all traced. Judge: B 4.16 against C 4.08, still inside the intervals; B and C remain a tie on quality. The edge cases behave as before (abstain on E2 and E4, ignore E5 to E7, bonus stated once with the switch on). The six demo scripts in `outputs/voice/scripts/` were regenerated at this cap and all pass every check.

## Judge check against expert-persona agent labels (not human labels)

The 20 scripts of `labels_template.csv` were labelled blind by a separate subagent playing a senior call-centre quality reviewer: it got the anonymised scripts (no variant, no client id, no judge output), the facts and the scoring anchors, and returned unsupported sentences, four scores and a one-line coach note. Labels: `outputs/voice/labeling/labels_expert_agent.csv`; comparison: `outputs/voice/eval/calibration_agent_labels.json`. **These are model labels, not human ones**: the agent is the same model family as the writer, saw the same scoring anchors as the judge, and shares whatever tastes a language model has. They test whether the judge is consistent with an independent reading; they do not replace your hand labels, which stay open (the human template is still empty).

| Dimension | Agent mean | Judge mean | Weighted kappa | Same score | Within 1 point |
|---|---|---|---|---|---|
| Relevance | 3.30 | 2.95 | 0.81 | 35% | 100% |
| Personalisation | 3.15 | 3.55 | 0.78 | 60% | 100% |
| Clarity | 3.75 | 3.95 | 0.13 | 50% | 100% |
| Tone | 4.00 | 4.55 | 0.00 | 45% | 100% |

* **Relevance and personalisation agree well** (weighted kappa about 0.8; the two raters order the scripts the same way, Spearman 0.87 and 0.86). Both put A far below B and C. The agent is milder on A's relevance (2.0 against the judge's 1.0).
* **Clarity does not agree** (0.13). The agent marks down C for its long third sentence and A for digits and "GEL" read aloud; the judge scores A, B and C at 3.9 to 4.0 and does not separate them. The code check on sentence length does flag C, so for clarity the format checks, not the judge, carry the evidence.
* **Tone cannot be assessed**: the agent gave 4 to every script, so there is no variation to agree with (kappa 0 is an artefact). The judge's tone scores vary between 4.2 (C) and 4.9 (A).
* **Unsupported claims: no test happened.** The agent and the judge both found none in all 20 scripts, so the reported kappa of 1.0 is degenerate and the judge's false-negative rate is undefined. Zero positive cases means nothing here shows whether the judge would catch one; the seeded-fake self-test covers the code check, not the judge.

Effect on the main result: the ordering of the variants (A far behind, B and C close) is supported by an independent reader on relevance and personalisation; the judge's clarity and tone scores should not be used to separate B from C.

## How far to trust it

* **The judge is not calibrated against humans.** (A comparison with agent labels is in the section above.) Hand labels are not filled in (`outputs/voice/labeling/labels_template.csv`, 20 scripts, shuffled, no judge output shown), so kappa and the judge's false-negative rate are not available. Retest on 20 scripts: the same score on 60 to 85% of dimensions, never more than one point apart, and the "unsupported claim" verdict agreed on all 20. The judge found no unsupported claim in any script, which is what the code check says too, so the judge adds little on grounding here; it cannot be shown to catch what the code misses.
* **Small and templated.** Judged scripts cover 9 clients (3 held-out, 6 of the extended sample). Scripts of one variant are close to each other because the pack holds one or two facts per client, which is why intervals are narrow and why "personalisation" cannot be high. 0 failures in 39 bounds the true failure rate only to about 8 to 9%, not to zero.
* **A is a weak baseline.** Its prompt never asks it to use the client's reason, so its relevance score of 1.0 shows that a plain prompt ignores the reason, not that Sonnet cannot use it. A, B and C also differ in several things at once (structure, number handling, placeholders), so the comparison says which prompt to use, not which feature helps.
* **Synthetic edge cases.** E5 to E7 put free text into fields the real pack never fills; they show the checks work if such a field is added later.
* **One judge model, one writer model, English only.** No server-side fallbacks were used (that endpoint is not traced). The bank is called "your bank" because no name exists in the data.
* **Not covered:** the sheet gives a nominal 24% rate after a grace period of unknown length, a 5% minimum payment and a 3% cash fee; the pack leaves them out on purpose, so a real call would need a compliance rule on cost disclosure. Rules for marketing calls in Georgia were not found online.

## What is open

1. Hand-label the 20 scripts (the user's step), then run `voice_eval` to get kappa.
2. The paraphrase prompt was not rerun at the 100-word cap; its relative standing is from round 2 (cap 90).
3. Whether the welcome bonus is mentioned (switch exists, default off; the pilot should test bonus against no bonus on 90-day retention).
4. Speech engine and the audio files.
