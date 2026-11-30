# ClearGuard

Readback verification for simulated air traffic control (ATC) scenarios.
ClearGuard compares a controller instruction with the pilot's readback, flags
wrong or missing values (call sign, altitude, heading and turn direction, speed,
frequency, runway, squawk), shows the evidence, and stores every check and
reviewer decision in an audit trail.

> Research demonstrator for a university course (MAAI 7102, MBZUAI). It uses
> generated data only and is **not** for live operations, controller assessment
> or approved training.

**Team:** Mouza Aldarmaki (individual project): design, implementation, data
generator, evaluation, report and demo. Test-label check (30 pairs, labelled
independently): Mouza Aldarmaki (annotator 1), Rashed Almheiri (annotator 2),
Abdullah Aldarmaki (annotator 3); Fleiss' kappa 0.57, see `annotation/agreement.json`.

## What it does

```
instruction + readback
      │
      ▼
normalise ("two seven zero" / "two seventy" / "270" → 270)
      │
      ▼
extract values (call sign UAE412, altitude FL270, heading 090, ...)
      │
      ▼
classify: correct · incorrect_value · incomplete      ← rules, TF-IDF+LR, or DistilBERT+rules
      │
      ▼
web page: label, evidence table, reviewer confirm/correct  →  SQLite audit trail
```

## Requirements

| | |
|---|---|
| Tested on | macOS 27.2.1 on Apple M5 with Python 3.14.7, and Ubuntu 22.04 with Python 3.13 (see "Tested runs") |
| Python | 3.10 or newer |
| Package manager | [uv](https://docs.astral.sh/uv/) (recommended) or pip |
| Hardware | Any laptop. Rules and TF-IDF need no GPU (training < 10 s). DistilBERT (optional) runs on CPU, Apple-silicon GPU (MPS) or CUDA |
| Data | Included: generated data in `data/generated/` (no download, no licence restrictions) |
| External services / paid APIs | None. Everything runs locally; no API keys |
| Internet | Only for installing packages, and for downloading `distilbert-base-uncased` from Hugging Face if you use the optional DistilBERT model |

## Install

```bash
git clone <repository-url> clearguard
cd clearguard
uv sync                      # creates .venv and installs ClearGuard with test tools
```

Without uv:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest httpx
# then run the commands below without "uv run"
```

Optional DistilBERT model:

```bash
uv sync --extra bert
```

## Run the app

```bash
uv run clearguard train      # trains TF-IDF + LR (a few seconds); the rules need no training
uv run clearguard serve      # then open http://127.0.0.1:8000
```

In the browser, the **▶ LIVE SESSION** tab replays a simulated radio session
(Dubai Approach arrivals or Abu Dhabi departures): each controller instruction
and pilot readback is spoken by the browser, written to a radio log and checked
automatically; click an alert to see its evidence. In **MANUAL CHECK**, choose
an example (or type or record a pair), pick a method, press
**Check readback**, read the evidence table, then confirm or correct the label
under **Reviewer decision**. The **Audit trail** lists open alerts, all checks
and reviewed checks. The interactive API documentation is at
http://127.0.0.1:8000/docs.

### Voice input (optional, experimental)

Press **● REC** next to a transmission to record from the microphone, or
**UPLOAD** an audio file. The browser converts it to 16 kHz WAV, Whisper
(`openai/whisper-small.en`, downloaded on first use, about 1 GB) transcribes it,
and the text goes into the box so you can check it before pressing **Check
readback**. Voice uses the same optional packages as DistilBERT
(`uv sync --extra bert`); no ffmpeg or other tools are needed.

```bash
uv run clearguard transcribe controller.wav pilot.wav --method distilbert_rules
bash scripts/voice_check.sh     # macOS: speaks 40 test pairs with `say`, transcribes, scores them
```

Result on 40 spoken test pairs (`results/VOICE.md`): Whisper kept every value
in 67.5% of pairs; DistilBERT + rules reached 100% mismatch recall and 69.0%
alert precision. Misheard ICAO words ("tree", "fife", "niner") cause most
false alerts, so speech recognition, not comparison, is the weak link.

### Real radio (ATCO2, optional)

`bash scripts/real_radio.sh` downloads the free ATCO2 one-hour test set (real
controller and pilot speech from European towers, about 113 MB, from
https://www.atco2.org/data via Hugging Face), transcribes 40 exchanges with
Whisper, compares them with the human transcripts (`results/atco2_eval.json`),
and starts the app. In **LIVE SESSION** choose **REAL RADIO** and press PLAY to
hear the original recordings while ClearGuard checks each exchange. The corpus
has no readback-error labels, so it is a demonstration and a transcription
check, not a recall/precision test. Requires `uv sync --extra bert --extra radio`.

Replay a turn-labelled session (pairs controller and pilot turns by call sign,
then stores the checks in the audit trail):

```bash
uv run clearguard replay data/samples/replay_session.csv
```

Check one pair from the terminal:

```bash
uv run clearguard check "Emirates four one two, climb flight level two seven zero" \
                        "Climb flight level three seven zero, Emirates four one two"
```

## Configuration

No configuration is needed. To change where files go, copy `.env.example` and
set the variables in your shell:

| Variable | Default | Meaning |
|---|---|---|
| `CLEARGUARD_DB` | `var/clearguard.sqlite` | audit-trail database (created automatically, not committed) |
| `CLEARGUARD_MODEL_DIR` | `models` | trained model files |

## Reproduce the results

One command does everything below (install with the DistilBERT extra, tests,
training, evaluation) and saves the output to `results/run_log.txt`:

```bash
bash scripts/reproduce.sh
```

Step by step:

```bash
uv run clearguard generate   # optional: recreates data/generated/ byte for byte (seed 7102)
uv run clearguard train      # TF-IDF + LR; C chosen on the validation split
uv run clearguard train --bert --epochs 2   # optional DistilBERT (needs the bert extra)
uv run clearguard evaluate   # writes results/RESULTS.md, results/metrics.json, results/test_predictions.csv
```

Rules, data and TF-IDF results reproduce exactly. DistilBERT results can differ slightly between
machines because GPU arithmetic is not bit-identical; the reported run is logged in
`results/run_log.txt`.

The test split is only used by `evaluate`; all choices (TF-IDF regularisation,
DistilBERT epoch) are made on the validation split during `train`.

Reported metrics: **mismatch recall** (share of labelled incorrect/incomplete
readbacks that raised an alert; target ≥ 90%) and **alert precision** (share of
alerts that were real mismatches; target ≥ 85%).

### Human label check (three annotators)

```bash
uv run clearguard annotation-sheets   # writes annotation/sheets/*.xlsx (30 blind test pairs, 10 per label)
# each annotator fills the "label" column of their own workbook, following docs/ANNOTATION_GUIDE.md
# save the three completed workbooks in annotation/completed/ with the same file names
uv run clearguard agreement           # Fleiss' kappa, pairwise Cohen's kappa, majority labels
# `agreement` also adds scores against the majority labels to results/RESULTS.md
```

## Tests

```bash
uv run pytest -q
```

63 tests: number normalisation, value extraction, rule decisions, generator
reproducibility and leakage checks (no template, airline or pair shared
between splits; frozen files match their hashes), metrics and kappa, the API
contract (validation errors, 404/409, idempotent review, nothing stored on
failure), annotation workbooks, voice input (WAV decoding and the transcription endpoint with a stand-in model), and an end-to-end replay (pair → alert →
correction → audit trail survives a restart). GitHub Actions runs the tests on
every push (`.github/workflows/tests.yml`).

## Project structure

```
src/clearguard/
  normalize.py     spoken numbers and abbreviations → canonical text
  extract.py       call sign, altitude, heading, direction, speed, frequency, runway, squawk
  rules.py         deterministic comparison and evidence
  generator.py     synthetic pairs, split-specific templates and airlines
  models.py        TF-IDF + Logistic Regression; rule-verification (hybrid) step
  bert.py          optional DistilBERT fine-tuning and inference
  service.py       one entry point used by the app and the CLI
  db.py            SQLite audit trail (checks, reviews)
  api.py           FastAPI service and browser page
  pairing.py       controller/pilot turn pairing for replays
  voice.py         optional Whisper transcription (WAV in, text out)
  voice_eval.py    spoken test pairs via macOS text-to-speech
  annotation.py    blind labelling workbooks, Fleiss/Cohen kappa
  evaluate.py      final comparison, results files
  cli.py           `clearguard` command
  static/          web page (HTML, CSS, JavaScript)
data/generated/    frozen train/val/test CSVs + MANIFEST.json (hashes)
data/samples/      demo pairs, a turn-labelled replay, and two live demo sessions (sessions/)
annotation/        key, blank workbooks, agreement results
docs/              REQUIREMENTS.md (user stories), DATA.md (how data is made), ANNOTATION_GUIDE.md
scripts/           reproduce.sh (one-command full run), voice_check.sh (voice evaluation, macOS)
results/           RESULTS.md, metrics.json, test_predictions.csv
tests/             pytest suite
```

## Tested runs

| Date | System | Python | What was run |
|---|---|---|---|
| 29 Nov 2026 | Ubuntu 22.04 (x86-64) | 3.13 | full test suite, generate, train, evaluate, serve |
| 30 Nov 2026 | macOS 27.2.1, Apple M5 (MPS GPU) | 3.14.7 (uv 0.12.10) | `scripts/reproduce.sh`: 59 tests passed, TF-IDF and DistilBERT trained (DistilBERT 2 epochs in 34 s), evaluation; log in `results/run_log.txt` |
| 30 Nov 2026 | macOS 27.2.1, Apple M5 | 3.14.7 | `scripts/voice_check.sh`: 62 tests passed, spoken pair and 40-pair voice evaluation; log in `results/voice_run_log.txt` |

## References

FAA Order JO 7110.65 (Air Traffic Control) and the FAA Pilot/Controller
Glossary define the readback rules used in the annotation guide; ICAO Doc 9432
(Manual of Radiotelephony) is a supporting reference. DistilBERT:
`distilbert-base-uncased` (Apache-2.0) from Hugging Face.
