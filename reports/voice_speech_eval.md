# Voice bot, step 3: speech. Kokoro-82M against Gemini TTS

Status: **done on a reduced Gemini set (2026-12-18).** Everything down to "Decision rule" was written before any real audio existed; "Amendment" and "Results" after. Kokoro rendered all 7 texts; Gemini only 10 of the 21 planned renders because its free tier allows 10 requests a day (see Amendment).

## What is compared

The finished scripts of step 2 (clients 11, 26, 41, 47, 530, 60: prompt B, grounded, all checks passed) plus one fixed test script that packs the things a bank call must get right: amounts in lari, a percentage, a date, and Georgian place and merchant names (Tbilisi, Batumi, Rustaveli, Nikora). The test script is a pronunciation test and is never sent to a client.

| Configuration | What it is | Renders |
|---|---|---|
| `kokoro_plain` | Kokoro-82M (v1.0), voice `af_heart`, American English female, plain text | 1 per script (deterministic) |
| `kokoro_tuned` | the same, with hand-written phoneme overrides for *lari*, Tbilisi, Batumi, Kutaisi, Rustaveli (model-card syntax `[word](/phonemes/)`) | 1 per script |
| `gemini` | `gemini-3.8-flash-tts`, voice `Sulafat`, plain text, ONE style instruction for every client ("calm, friendly, professional bank assistant; speak slightly slower on numbers") | 3 per script (`gemini_r1..r3`) to measure run-to-run variation |

The user replaced Azure AI Speech by Kokoro-82M on 2026-12-18, so the comparison is a local open-weights model against a hosted one. There is therefore no SSML and no Azure quota. The "tuned" arm still answers the question the SSML arm would have answered: can a pronunciation override repair the foreign names?

Planned: 7 texts x (2 + 3) = 35 renders, of which 21 are Gemini API calls (limit before asking: 100). Done: 14 Kokoro + 10 Gemini = 24. Kokoro runs on the laptop: no key, no quota, and the text never leaves the machine.

## Voices and what the documentation does and does not say

Read on 2026-12-18 from the vendors' pages (provenance of every item, including what was only seen in a summary of a truncated page, is in `outputs/voice/speech_eval/docs_provenance.csv`).

* **Kokoro-82M**: Apache-2.0 weights and code; 82 million parameters; v1.0 published 2025-01-27; 24 kHz output. `af_heart` has the top overall grade (A) among the American English female voices on the model's own voice page; the grade reflects the quality and quantity of its training data, not a listening test. Trained "exclusively on permissive/non-copyrighted audio data" (model card). Documented limits: works best on 100 to 200 tokens, weak under 10 to 20, rushes above 400. English out-of-dictionary words fall back to espeak-ng.
* **Gemini TTS**: model `gemini-3.8-flash-tts`, labelled "New" on the models page (the docs do **not** say Preview or Stable for it; the older `gemini-3.1-flash-tts-preview` is labelled Preview). The current speech page uses the Interactions API, not `generateContent`. Style is not part of the text: it is a `speech_metadata` annotation. The docs list 30 voices with a one-word character each (Sulafat: "Warm") and **give no gender for any of them**, so "female" is not taken on trust: the median fundamental frequency of every render is measured and must fall in 155 to 280 Hz.
* **Not found** (stated here so no one assumes otherwise): Gemini TTS requests per minute and per day on the free tier; maximum input length and audio length; any statement about a SynthID watermark in the audio; English accent options. The pricing page was read only in part (the price figures below come from a summary of it).
* **Data handling**: Kokoro: local. Gemini: the terms (effective 2026-03-23) say that on the unpaid tier Google uses submitted content and generated responses to provide, improve and develop its products; on the paid tier it does not. The scripts used here contain no client name or other personal data, which is why this comparison is safe on the free tier. A production call with names or amounts tied to a person would need a paid tier and a data-processing review.

## Audio chain

Every engine output is made mono, loudness-normalised to about -16 LUFS (two-pass, linear), saved as the **full-band** file, then turned into the **phone** file: band-limited 300 to 3400 Hz, resampled to 8 kHz, loudness-normalised again, and sent through a G.711 mu-law encode and decode. The phone file is the primary condition for ASR and listening because that is what a call delivers; full-band is the reference ("floor") for the same words.

Files are named `{client_id}_{system}_{variant}.wav` (`variant` = `fullband` or `phone8k`; the test script uses `critical` as id). Tracked in git: phone files of all renders and full-band of the winning configuration only.

## Metrics

1. **Signal**: sample rate, duration against what the text should take at 150 words per minute (tolerance 30%), clipped-sample share, silence at both ends, loudness, truncation.
2. **Intelligibility**: Whisper (`small.en`, int8, greedy decoding, temperature 0, set before the first real render for speed and identical for every system) transcribes each file; reference and transcript are normalised the same way (lower case, punctuation removed, digits to words). Word error rate and character error rate; **number-span accuracy** (every amount, percentage and count in the reference must come back with the same value and unit, the date by phrase); a fuzzy hit rate for the proper names (a name counts as heard when a transcript word is at least 72% similar, because Whisper spells foreign names its own way). The ASR floor is the same measure on the full-band file; "WER relative to the floor" is phone minus full-band, which separates what the phone line costs from what Whisper cannot do on this voice anyway.
3. **Pacing**: words per minute (overall and without pauses), pauses longer than 300 ms (count, mean, longest), longest uninterrupted stretch.
4. **Predicted quality** (weak, never decisive): torchaudio SQUIM objective, a reference-free estimate of STOI, PESQ and SI-SDR. It is **not** a MOS, was trained on 16 kHz speech, and may be out of domain on 8 kHz phone audio. UTMOS was not used because it loads through `torch.hub`, which runs third-party repository code.
5. **Operational**: latency and real-time factor from the request log, characters, a cost estimate for the Gemini paid tier (from the summarised pricing page; the free tier means the actual bill for this comparison is zero), licence, data handling, status.

What ASR cannot tell: naturalness, tone, how a listener feels about the voice. A blind listening pack (9 phone clips, shuffled, key kept apart) is built for the user to rate; **no rating has been analysed**.

## Decision rule (fixed 2026-12-18, before any real render; implemented in `report.select`, thresholds in `config.yaml` under `decision:`)

1. A configuration is **eligible** only if none of its full-band renders is truncated (duration under 70% of what the text needs, or the last six words of the script not heard), clipped (more than 0.1% of samples at full scale), glitchy (full-band WER above 0.30 on a clean file), or off by more than 30% in duration; for Gemini this holds for all three repeats.
2. Among the eligible, the winner has the **highest pooled number-span accuracy on the phone files** (all seven texts). Accuracies within 0.02 of the best are a tie.
3. Ties are broken by lower WER relative to the floor, then by smaller run-to-run spread (Gemini only; Kokoro is deterministic).
4. Predicted quality and the operational facts **never decide**. Preview or unclear status, data handling and cost are reported as risks for the user to weigh. Naturalness is the user's judgement from the listening pack, not a number from this report.
5. The pooled span count is small (about 30 spans per configuration), so a difference of one or two spans is not evidence. The report says so wherever it names a winner.

## How it was checked before use

`python -m src.voice.speech.checks` (inside the speech image, about 40 s): 23 checks against stand-in servers, no key and no real request: text normalisation (digits and words equal), WER and number-span edge cases, fuzzy names, cache keys change with every input and a repeat costs zero requests, only Gemini counts against the call guard and the guard refuses above 100 calls, the request has the documented shape and header and the key appears nowhere on disk, response parsing (WAV, raw PCM wrapped, text-only refused), 429 retried, lexicon only in the tuned system, loudness at target for quiet and loud input, the phone chain is 8 kHz, band-limited and quantised to at most 256 levels, signal checks flag truncated and clipped fakes, pacing and pitch, file naming, scoring flags a cut transcript as truncated, the selection rule, the blind listening pack. A mutation self-test (`--selftest`) breaks ten behaviours on purpose: all 10 were caught.

## Amendment (2026-12-18, written before any score was read)

The free tier of `gemini-3.8-flash-tts` allows **10 requests per day**. This number was not on the rate-limits page; it came back in the body of the first 429 answer. The first ten calls succeeded (clients 11 and 47 with three repeats each, client 26 and 41 with two), the rest were refused, and the reset was about five hours away. The user chose to **go on with Kokoro and the Gemini renders already received** (the alternatives were waiting for the reset or turning on billing). Consequences:

* Gemini has **no render of the test script (amounts and Georgian names) and none for clients 530 and 60**.
* The decision rule is therefore applied on the **matched texts**, the four texts every configuration has (clients 11, 26, 41, 47), so no configuration is judged on an easier set. Kokoro's results on the other three texts are reported separately and are not part of the rule.
* No other part of the rule changed. The retry logic was also changed after this: a per-day 429 now stops at once (the first run lost about eight minutes retrying a cap that cannot clear).

## Results

All numbers are in `outputs/voice/speech_eval/` (`summary.csv`, `summary_all_items.csv`, `scores.csv`, `gemini_spread.csv`, `operational.csv`, `transcripts.jsonl`, `figure.png`). Phone files, Whisper `small.en`.

**Matched texts (clients 11, 26, 41, 47), the set the rule uses**

| Configuration | Files | Number spans heard | WER phone | WER full-band (floor) | Words per minute | Duration vs 150 wpm | Median pitch |
|---|---|---|---|---|---|---|---|
| `kokoro_plain` | 4 | 9 of 9 | 0.006 | 0.006 | 212 | 0.71 | 200 Hz |
| `kokoro_tuned` | 4 | 9 of 9 | 0.006 | 0.006 | 212 | 0.71 | 200 Hz |
| `gemini` | 10 | 21 of 22 | 0.013 | 0.008 | 180 | 0.84 | 201 Hz |

**Rule outcome: `kokoro_plain`.** All three are eligible (no truncated, clipped, glitchy or off-duration render). `kokoro_plain` and `kokoro_tuned` tie on spans (and give identical audio on these four texts, which contain no foreign names), Gemini is 0.045 behind, and the tie goes to `kokoro_plain` (equal WER relative to the floor). **This is not evidence that Kokoro is more intelligible**: the whole gap is one span out of 22 (Gemini, client 41, repeat 2: two of three numbers heard), the set is 4 texts, and both systems are at or near the ASR floor.

**What the data does say**
* **Intelligibility on a phone line is not the problem for either engine.** Phone WER is 0.6% (Kokoro) and 1.3% (Gemini); the phone line costs 0.0 to 0.4 points over the full-band floor. Every render ends with its last words heard.
* **Both speak much faster than the 150 words per minute the duration check assumes**: Kokoro 196 to 214, Gemini 166 to 191 (overall, pauses included). Kokoro's duration ratio is 0.70 to 0.71, one hair above the 0.70 limit of the truncation rule; none was truncated (last words heard in every file) but the duration test is fragile at that speed. For a call that must read amounts to a listener, 210 words per minute is a pacing risk that this report cannot judge by ASR; the listeners must. Kokoro has a `speed` setting (not tried: the rule was fixed before the run); a slower setting is the obvious next experiment and costs nothing to render locally.
* **Gemini varies between repeats, little in quality**: duration standard deviation 0.4 to 1.5 s per text, WER range at most 2.4 points, no truncation or glitch in 10 renders. The style instruction asked for "slightly slower on numbers"; the result is still about 180 words per minute.
* **The pronunciation override did not help.** On the test script Kokoro (plain) was heard with all five amounts, rate and date spans and all five names (Tbilisi, Batumi, Rustaveli, Nikora, lari; Whisper wrote "Rustavely"); with the hand-written phonemes it was also 5 of 5 (Whisper wrote "Rustavoli"). The first-guess phonemes bought nothing, and "heard" is Whisper's spelling, not a listener's judgement of the accent.
* **Level and signal**: every file is at -16.0 to -15.9 LUFS, peak about -1.5 dBFS, no clipping; Kokoro leaves 0.32 s of silence at the start and about 0.5 s at the end, Gemini under 0.3 s. Median pitch of every render is 190 to 210 Hz, inside the 155 to 280 Hz range set for the "female" target.

**Operational (measured in this run, CPU in a Docker VM with 8 cores; Gemini over the internet)**

| | Kokoro-82M | Gemini TTS |
|---|---|---|
| Latency per render, mean (p95) | 9.8 s (15.0 s); real-time factor 0.40 | 15.8 s (39.5 s); real-time factor 0.54 |
| Cost | none (local compute) | free tier, but 10 requests per day; paid price from a summarised page, not verified |
| Text leaves the machine | no | yes; free-tier terms let Google use it to improve its products |
| Status | open weights v1.0 (Jan 2025), Apache-2.0 | labelled "New", not Preview or Stable in the docs; older model Preview |
| Same input, same audio | yes | no (three repeats differ in length by up to 3 s) |

**Not tested, so not claimed**
* Gemini on the test script (amounts, percentage, date, Georgian names) and on clients 530 and 60: no render exists. Gemini's handling of foreign names is **unknown**.
* Naturalness, warmth, tone: only ears can say. The listening pack (`outputs/voice/speech_eval/listening/S01-S09.wav`, ratings template next to it, key in the git-ignored work folder) holds clients 11, 26 and 47 for `kokoro_plain`, `kokoro_tuned` and `gemini_r1`. **No rating exists yet**; nothing here analyses them.
* Predicted quality (SQUIM) was not run: it is a separate optional stage (`run quality`), it never decides, and a first attempt ran out of memory on 30-second clips (now computed on 6-second windows).
* Whether Kokoro's accent on "lari" and the Georgian names sounds acceptable to a Georgian listener.

## What this means for the bot
Either engine is intelligible enough over a phone line on these scripts. The rule's outcome favours Kokoro, but the honest reading is "no intelligibility difference detected on four texts". The deciding facts are elsewhere: Kokoro is deterministic, free, local (no client text leaves the bank), and not capped at 10 calls a day; Gemini is hosted, variable, rate-limited on the free tier and, on that tier, uses submitted text. The open risks are pacing (both too fast, Kokoro most) and naturalness (unrated). Recommended next steps: rate the nine clips, try Kokoro at a slower `speed`, and, only if Gemini stays a candidate, render the test script and the remaining clients on a paid tier (11 calls).

## Time it took (measured)
Kokoro, 14 renders including the first weights download and a spaCy model download: 2 min 19 s (about 7 to 19 s per render). Processing 24 files with ffmpeg plus 48 Whisper transcriptions: 7 min 52 s (about 15 s per transcript, slower than the 0.1 to 0.2 real-time estimate: a real-time factor of about 0.5). Gemini: 10 successful calls of 9 to 40 s; the first full run lost 8 minutes retrying a daily cap. Offline checks: about 40 s.
