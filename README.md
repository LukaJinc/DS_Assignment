# Credit-card recommender: feature store, rules in MLflow, decision table

A bank wants to know which clients to call about an Amex Gold or Platinum card, and what the call can honestly say. This repository holds the analysis (three layers), and a small system that rebuilds it from the raw files on your own machine and records it in MLflow:

| Layer | Question | Where |
|---|---|---|
| 1 | Which clients open an Amex more often than others? Five rules, tested on time-split data, December used once | `src/l1/`, `EDA/L1_Catalogue.ipynb` (and the other `L1_*` notebooks below) |
| 2 | What is a card worth to the client (points, fee, retention, extra spend), without looking at who is likely to open? | `src/l2/`, `EDA/L2_Client_Benefit.ipynb` |
| 3 | The decision table: one row per candidate, which rules and facts apply, risk cut, evidence group | `src/l3/` |
| System | Delta feature store, MLflow experiments and registered models, daily job | `src/pipeline/`, `docker-compose.yml`, `airflow/` |

> **Voice bot:** selected clients go through a fact pack, a script written by Claude Sonnet 5.5, code checks and a judge, then text-to-speech with Kokoro-82M (Gemini TTS compared). The whole chain, step by step with what each step reads and writes, is in [Voice bot: end to end](#voice-bot-end-to-end). Prompts: `prompts/voice/`; finished scripts and audio: `outputs/voice/scripts/`, `outputs/voice/audio/`; results: `reports/voice_text_eval.md`, `reports/voice_speech_eval.md`.

## Run it (Docker)

You need Docker Desktop (or Docker Engine with Compose v2) and the assignment's raw files:
`clients.csv`, `products_hist.csv`, `transactions.csv`, `merchants.csv`, `loyalty_offers.csv`, `base_loyalty_points.csv`, `Credit_Card_Fact_Sheet.xlsx`.

```bash
# 1. put the raw files in ./data   (or: cp .env.example .env  and set RECSYS_DATA_DIR to their folder)
# 2. one command
scripts/bootstrap.sh
```

It starts an MLflow server, builds the Delta store from the raw files (25 as-of dates, about a minute), logs every experiment, registers the three models, scores 2026-01-01 with them and replays the saved voice-bot evaluation (prompts, three rounds, speech comparison) into MLflow without any API call. Open **http://localhost:5001**. Running it again changes nothing: every step first looks for its own evidence in MLflow and skips itself (`--force` reruns, except the test month).

**You only change environment variables** (shell or `.env`, all optional, see `.env.example`):

| Variable | Default | Use |
|---|---|---|
| `MLFLOW_TRACKING_URI` | empty = bundled server | your own MLflow, e.g. `http://host.docker.internal:5000` for one running on this machine (from inside a container `localhost` is the container itself) |
| `MLFLOW_TRACKING_USERNAME` / `_PASSWORD` / `_TOKEN` | empty | a secured server |
| `RECSYS_EXPERIMENT_PREFIX` | empty | `reviewer-` keeps these experiments apart on a shared server |
| `RECSYS_DATA_DIR` | `./data` | folder with the raw files (mounted read only) |
| `RECSYS_LOCAL_DIR` | `./.local` | the Delta store, the bundled MLflow's database, outputs |
| `MLFLOW_HOST_PORT` | `5001` | port of the bundled server (5000 is taken by AirPlay Receiver on macOS) |

No keys are stored in the repository. The voice steps read `ANTHROPIC_API_KEY` (script writer and judge) and `GOOGLE_API_KEY` (only the Gemini speech comparison) from `.env` or the environment, and nowhere else.

### Without Docker

Tested with Python 3.13 on macOS: same numbers as the containers (the pinned versions are in `requirements-job.txt`).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-job.txt
export RECSYS_DATA=./data RECSYS_WORK=./.local/work          # raw files; where the L2 / L3 scripts write
export MLFLOW_TRACKING_URI=http://localhost:5000              # any server; leave unset to log into ./.local/mlflow/mlflow.db
.venv/bin/python -m src.pipeline.cli bootstrap
.venv/bin/mlflow ui --backend-store-uri sqlite:///.local/mlflow/mlflow.db   # only for the unset case
```

### Airflow (optional)

`scripts/bootstrap.sh --airflow` also starts Airflow at **http://localhost:8080** (no login, demonstration set-up). Airflow only schedules; each task starts the same job image and runs one command from `src/pipeline/cli.py`.

| DAG | Schedule | Tasks |
|---|---|---|
| `daily_features` | daily | `etl --as-of <day>` → `check_freshness` → `score` |
| `store_backfill` | manual | `etl --backfill` → `check_freshness` |
| `recsys_bootstrap` | manual | `bootstrap` |

The raw data ends 2025-12-31, so days after 2026-01-01 reuse the final data (tenure advances). That makes the daily DAG a demonstration of the mechanics, not new information. On Linux set `DOCKER_SOCK_GID` (see `.env.example`); on Docker Desktop the default works.

## What you get

**Delta feature store** (`RECSYS_LOCAL_DIR/store`, delta-rs, no Spark). Cleaned source tables, the population spine, three feature blocks the rules read (`profile`, `lifecycle`, `holdings_ext`) and Layer 2's `l2_facts`, partitioned by `as_of_date` (24 monthly cutoffs and 2026-01-01). Labels live in their own tables, never beside features, and the test month's labels are read by a single function.

**State record.** `_state` holds, per table and date, a fingerprint of the raw files, a fingerprint of the building code and the Delta version. `python -m src.pipeline.cli check_freshness` answers `UP_TO_DATE`, `MISSING`, `STALE_RAW` (a source file changed), `STALE_CODE` (a builder changed) or `STALE_STORE` (rows missing from the table), and `etl` rebuilds only the stale partitions. Every MLflow run is tagged with the store version it read.

**MLflow experiments** (prefix from `RECSYS_EXPERIMENT_PREFIX`)

| Experiment | What it shows |
|---|---|
| `l1-explore-validate` | One parent run per frozen rule set, one nested run per segment (P4 premium, P1@10 income, N1@10 months as a client, L3@10 products opened, C2@10 oldest-loan age). Lift with client-bootstrap intervals on explore and validate, the month-by-month lift (23 steps), overlap, reach and independence tables |
| `l2-parameters` | The fit behind Layer 2: share of spend moved vs added, the uplift estimate, retention cells |
| `l3-scoring` | One run per scoring date: funnel and evidence-group counts, model versions, the decision table as an artifact |
| `l1-test-december` | One run, kept apart: the five lifts on the test month, overlap and reach. This is a **reproduction** of the single opening done on 2026-12-17 (it must agree with the frozen record, difference 0.0); a second run for the same rules is refused |
| `recsys-models` | The packaging runs behind the registered models |
| `voice-text-history` | The script-writer evaluation, **replayed from the saved tables** in `outputs/voice/eval/`: one run per round (`replay-r1`, `r2`, `r3`: grounding, format checks and judge scores of prompts A, B, C; the saved tables, figure and scripts as artifacts) and one for the judge-against-reviewer comparison. Tagged `replayed_from_saved_files=true`; there are no traces here, because a trace cannot be rebuilt from a table |
| `voice-speech-history` | The Kokoro / Gemini comparison, replayed the same way from `outputs/voice/speech_eval/` |

The six voice prompts are in the MLflow **Prompt Registry** after bootstrap as well (`voice_script_A`, `_B`, `_C`, `_B_paraphrase`, `voice_judge`, `voice_judge_pair`), with the alias `champion` on the winner of the last round. The word cap, the length target, the bonus wording, the models and the effort are applied by code, not by the prompt text, so each version carries them as tags (`word_cap_bonus_off`, `word_cap_bonus_on`, `target_words_bonus_off`, `welcome_bonus_default`, `bonus_rules_sha`, `writer_model`, `judge_model`, `effort`, `settings_sha`); changing one of them registers a new version with the same text. Live runs of the script writer write to `voice-text-generation` (traces, one per script) and need `ANTHROPIC_API_KEY`; see [Voice bot: end to end](#voice-bot-end-to-end).

**Registered models** (batch scorers: a top-10% ranking needs the whole candidate list of one date, so they are not served as REST and refuse partial, multi-date or unsorted input). Each version carries tags that link it to its evidence runs, the rule-set hash and the store version; the alias `champion` is set only after the model loaded back from the registry reproduces the in-process table.

| Model | Output |
|---|---|
| `l1_segment_rules` | the five segment flags |
| `l2_benefit` | points label, months a card stays open, expected extra spend (71 columns) |
| `l3_decision_table` | the Layer 3 table (37 columns): segments, risk cut, evidence group A–E/X, and the pilot cell, angle and offered card (the angle decides Gold or Platinum). Also carries the card terms and the reason registry for the voice-bot step |

The frozen rule definitions are in `registry/frozen/` with a sha256 manifest; changing any of them is a new model version.

## Pilot arms

The decision table says which cell, angle and card a client falls in. Who is called and who is the no-call control (20% of every cell) is decided once per client and stored in an append-only table, so a daily re-score cannot move anyone:

```bash
python -m src.pipeline.cli pilot_assign --pilot-id jan26 [--as-of 2026-01-01]
```

It is not part of `bootstrap` or the Airflow DAGs. The text-writing step reads only clients with arm `call`. Cells, sizes and rules: `reports/pilot_design.md`.

## Voice bot: end to end

From the raw files to scripts and audio. Everything runs in Docker; the first step is the same `scripts/bootstrap.sh` as above, which also starts the bundled MLflow server that the script-writing steps log to (if you stopped it: `docker compose --profile mlflow up -d mlflow`).

```bash
cp .env.example .env        # ANTHROPIC_API_KEY=...  (required for steps 4-5);  GOOGLE_API_KEY=...  (only for Gemini speech, step 7)

scripts/bootstrap.sh                                                              # 1  raw files -> Delta store, MLflow, scored table; replays the saved voice evaluation (no key)
docker compose run --rm job python -m src.pipeline.cli export_l3                  # 2  decision table -> .local/work/l3/l3_client_table.csv
docker compose run --rm job python -m src.voice.build_all                         # 3  fact packs; the 8 demo clients -> outputs/voice/demo/
docker compose run --rm job python -m src.voice.llm.checks                        #    20 checks, no API call
docker compose run --rm job python -m src.pipeline.cli voice_text --stage dev     # 4  about 40 model calls: the dev clients
docker compose run --rm job python -m src.pipeline.cli voice_text --stage full --yes   #    about 340 calls (refuses above 200 without --yes)
docker compose run --rm job python -m src.pipeline.cli voice_eval                 # 5  tables, figure, winner, scripts -> outputs/voice/scripts/
docker compose --profile speech build speech                                      # 6  once: ffmpeg, CPU torch, Whisper, Kokoro (about 3 GB)
docker compose --profile speech run --rm speech python -m src.voice.speech.run render --only kokoro   # 7  local voice, no key
docker compose --profile speech run --rm speech python -m src.voice.speech.run render --only gemini   #    optional: needs GOOGLE_API_KEY, 10 requests a day on the free tier
docker compose --profile speech run --rm speech python -m src.voice.speech.run all                     # 8  phone-line files, scoring, report -> outputs/voice/audio/
```

What each step reads and writes (the hand-offs are the part that is easy to miss):

| Step | Reads | Writes |
|---|---|---|
| 1 `bootstrap` | the raw files in `./data`, and the saved evaluation in `outputs/voice/` | Delta store and MLflow in `./.local`, the scored table `serving/l3_decision_table` (not a file), the prompt registry and the two `voice-*-history` experiments |
| 2 `export_l3` | that store table | `.local/work/l3/l3_client_table.csv`, the file every voice step loads |
| 3 `voice.build_all` | the CSV, the fact sheet | `.local/work/voice/factpacks.jsonl` (all pilot cells), `outputs/voice/demo/<client_id>.json` (demo clients) |
| 4 `voice_text` | the decision-table CSV (through the fact-pack builder), the test set `outputs/voice/testset/`, prompts `prompts/voice/` | raw scripts and scores in `.local/work/voice_text/`, one MLflow trace per script |
| 5 `voice_eval` | the raw scripts | `outputs/voice/eval/` (tables, figure, selection), `outputs/voice/scripts/<client_id>.{txt,json}` (the finished scripts of the winning prompt), alias `champion` in the MLflow prompt registry |
| 7-8 `speech.run` | `outputs/voice/scripts/` (clients 11, 26, 41, 47, 530, 60) plus one fixed test script | `outputs/voice/audio/{client_id}_{system}_{variant}.wav`, `outputs/voice/speech_eval/` |

Notes:

* **Only clients in a pilot cell get text.** Control clients, risk-cut clients and clients with no cell get a record with no script (see `reports/voice_factpack.md`). The demo clients use a stand-in draw of call/control, so `pilot_assign` is not needed for a demonstration; for a real pilot run it first (`## Pilot arms`).
* **The results of this run are already in the repository** (`outputs/voice/`, `reports/voice_*_eval.md`), so reading them needs none of the steps above. Re-running steps 4-5 costs roughly $5 in API calls (an estimate from the token counts) and gives different scripts, because the model is not deterministic.
* **Re-running overwrites scripts.** The model is not deterministic, so after step 4 and 5 the scripts of the dev clients (11 and 530) are written again with different wording (still grounded, all checks pass; checked in a fresh clone), and the saved audio for those two no longer matches their text until step 7 is run again. The held-out clients (26, 41, 47, 60) are not touched by the dev stage.
* **Language: English.** The script is in English because the writer and the checks were built and verified for it. Kokoro-82M has no Georgian voice (its voice list covers American and British English plus seven other languages, with the model's own warning that non-English support can be thin). `gemini-3.8-flash-tts` lists Georgian among more than 130 languages, but its page gives no quality tiers and Georgian was not tested here, so a Georgian version would need its own listening test with a native speaker first. Georgian place names inside English scripts (Tbilisi, Batumi, Rustaveli) are part of the speech test script.
* **Without Docker:** the same module commands work in a Python environment with `requirements-job.txt` (use `python -m src.pipeline.cli ...` for steps 2, 4 and 5); the speech step needs `requirements-speech.txt`, `ffmpeg` and `espeak-ng` on the machine and Python 3.12 or older (the PyPI `kokoro` package requires below 3.13), which is why it has its own image.

The sections below describe each stage in more detail.

## Voice bot: fact packs

```bash
python -m src.voice.build_all      # (inside the job container in the sequence above) a pack for every client in a pilot cell: data/outputs/voice/factpacks.jsonl; the 8 demo clients: outputs/voice/demo/<client_id>.json
python -m src.voice.checks         # 14 checks
```

A pack holds the offered card's terms (verbatim from the fact sheet), the client's points rate, one or two plain data facts and the sheet's rules; it never holds risk, income, segments or layer 2 values. Design and demo clients: `reports/voice_factpack.md`.

## Voice bot: the script writer (English, Claude Sonnet 5.5)

```bash
cp .env.example .env     # put ANTHROPIC_API_KEY in .env (git-ignored); optional: VOICE_WELCOME_BONUS=on
docker compose run --rm job python -m src.voice.llm.checks                      # 20 checks, no API call (a stand-in server counts requests)
docker compose run --rm job python -m src.pipeline.cli voice_text --stage dev   # about 40 model calls
docker compose run --rm job python -m src.pipeline.cli voice_text --stage full --yes   # about 340 calls; refuses without --yes above 200
docker compose run --rm job python -m src.pipeline.cli voice_eval               # tables, figure, selection, `champion` alias, scripts
```

Writer `claude-sonnet-5-5`, judge `claude-opus-5-5`; both are settings in `src/voice/llm/config.py` (env: `VOICE_MODEL`, `VOICE_EFFORT`, `VOICE_VARIANT`). The step reads a fact pack and nothing else; it has no temperature setting because these models do not accept one.

* **Welcome bonus is one switch**, off by default: `VOICE_WELCOME_BONUS=on` or `--welcome-bonus on`. On, the pack carries the sheet's bonus line, the prompt allows one mention and the grounding check accepts exactly those numbers; off, the word "bonus" fails the check. The switch is logged on every run and trace.
* **Prompts** are files in `prompts/voice/` (A plain, B structured with `[F#]` placeholders, C = B plus two examples and a self-audit) and are registered in the MLflow Prompt Registry; the winner gets the alias `champion`.
* **One script = one MLflow trace** (experiment `voice-text-generation`): prompt rendering, the model call (tokens, latency), verbalising, checks; tags carry client, variant, prompt version and switch.
* **Checks of the scripts**: every number and product term must trace to the fact sheet or the pack (checker self-test: 10 seeded fakes, all caught); the sheet's required elements; length. A judge (Opus) scores relevance, personalisation, clarity and tone claim by claim. Test set and expected behaviour: `outputs/voice/testset/README.md`. Hand labels for the judge: `outputs/voice/labeling/`.

## Voice bot: speech (Kokoro-82M against Gemini TTS)

Turns the finished scripts into audio and measures whether the audio survives a phone line. Own image, nothing is installed on the host:

```bash
docker compose --profile speech build speech                         # once: ffmpeg, CPU torch, faster-whisper, kokoro (about 3 GB)
docker compose --profile speech run --rm speech python -m src.voice.speech.checks     # 23 offline checks, no key, no request
docker compose --profile speech run --rm speech python -m src.voice.speech.run render --only kokoro     # local, no key
docker compose --profile speech run --rm speech python -m src.voice.speech.run render --only gemini    # needs GOOGLE_API_KEY in .env
docker compose --profile speech run --rm speech python -m src.voice.speech.run all                      # process, score, report, listening (one stage per call also works)
```

* **Models**: Kokoro-82M v1.0 (open weights, Apache-2.0, runs on the CPU, voice `af_heart`) and `gemini-3.8-flash-tts` (voice Sulafat, one style instruction for every client). Exact ids, voices, rates and the vendor facts that were and were not found are in `src/voice/speech/config.yaml` and `outputs/voice/speech_eval/docs_provenance.csv`.
* **Key**: `GOOGLE_API_KEY` from `.env` (git-ignored), read from the environment only. Kokoro needs none. The free tier of the Gemini model allows 10 requests a day, so a full run needs a paid tier or two days.
* **Chain**: engine output, mono, -16 LUFS, full-band file, then phone file (300 to 3400 Hz, 8 kHz, G.711 mu-law round trip). Whisper (`small.en`) transcribes both; word and character error rates, number-span accuracy, names, pacing and signal checks are in `outputs/voice/speech_eval/`. Every render and transcript is cached, so a rerun costs nothing.
* **Result and rule**: `reports/voice_speech_eval.md` (the decision rule was written before the first render; one amendment is recorded there).
* **Audio**: `outputs/voice/audio/{client_id}_{system}_{variant}.wav`: phone files of every render, full-band of the winner only.

## Checks

```bash
docker compose run --rm job python -m src.pipeline.checks          # 14: store equals the research tables, freshness logic, no labels in features
docker compose run --rm job python -m src.pipeline.checks_mlflow   # 10: runs and models equal the research record, test-label guard, batch-only guards, voice history
```

Some checks compare the store with the research outputs under `data/outputs/`, which are not in the repository. Where those files are absent the check prints `SKIP` (with the missing file) instead of failing: in a fresh checkout `checks` gives 6 pass, 8 skipped and `checks_mlflow` 8 pass, 2 skipped; where the research pipeline was run, all pass. A missing file anywhere else is still a failure. A reviewer's `bootstrap` does not need the research outputs; the parity numbers below are what those checks established here:

* segment membership from the store frames equals the research file on all 150,230 rows (0 mismatches); lifts equal the frozen record (difference 0.0);
* the scored table for 2026-01-01 equals the research Layer 3 table (7,392 rows × 37 columns; groups A 557, B 468, C 219, D 845, E 3,876, X 1,427; pilot cells 600 / 368 / 468);
* the December reproduction gives P4 3.64, P1@10 1.95, N1@10 5.42, L3@10 2.12, C2@10 2.20 (all five hold).

## Limits worth knowing

* Open decisions that no data in the repository can settle: why 2025 cards closed early (the data has no closure reasons), and whether the call script may mention the welcome bonus (the fact sheet allows it, but it may attract bonus-and-close behaviour; a pilot should measure 90-day retention).

* The reviewer runs from raw files, so the numbers come from the fixed seed (42) and row order `(as_of_date, client_id)`; the ranking's tie-break is positional, so a differently sorted source would change which tied clients enter the top 10%.
* The cross-validation lift of the research (about 35 minutes to recompute) is cited, not recomputed, by these jobs.
* Airflow starts sibling containers through the Docker socket, which gives it control of the Docker daemon: fine on a laptop, not a production design.
* A reviewer can delete the December run from their own MLflow; the structural protection is that only one entrypoint can read the test labels.

## Notebooks

They read the saved tables under `data/outputs/` (not in the repository), so rebuild them first (`python -m src.l1.build_all`, `python -m src.l2.build_all`).

| Notebook | What it documents |
|---|---|
| `EDA/Source_Eligibility_Audit.ipynb` | all source tables, the fact sheet and loyalty offers (what the voice bot may say) |
| `EDA/L1_Data_Cleaning.ipynb` | 22 cleaning decisions: evidence, options, decision, code, check |
| `EDA/L1_Master_Tables.ipynb` | population per cutoff, label, folds, feature catalogue, checks |
| `EDA/L1_New_Joiners.ipynb` | new clients open cards more often; in-month timing |
| `EDA/L1_Catalogue.ipynb` | the segment catalogue: rules by idea group, overlap, independence, cross-validation, the five chosen segments, drift, December |
| `EDA/L2_Client_Benefit.ipynb` | points, Gold vs Platinum, retention, uplift, offers |

The results deck follows the same order and shows the conclusions (47 slides); each table it leaves out is in the notebook section named in its footer. The first cells of `L1_Catalogue` and `L1_Data_Cleaning` map deck sections to notebook sections.

## Layout

```
src/l1, src/l2, src/l3    the three analysis layers (research code, unchanged logic)
src/pipeline/             store, state, etl, experiments, models, register, export, pilot, cli, checks
src/voice/                fact packs (factpack, demo), llm/ (script writer, checks, judge), speech/ (Kokoro, Gemini, scoring)
prompts/voice/            the prompts: A, B, C, paraphrase, judge, rubric
outputs/voice/            tracked deliverables: demo packs, test set, finished scripts, audio, evaluation tables
reports/                  voice_factpack.md, voice_text_eval.md, voice_speech_eval.md, pilot_design.md
registry/frozen/          frozen rule table, selected segments, reason registry, December record + MANIFEST
reports/l1_rules/         three tables the code reads: rule table, selected segments, reason registry
EDA/                      notebooks (below)
docker/, docker-compose.yml, airflow/dags/, scripts/bootstrap.sh
```
