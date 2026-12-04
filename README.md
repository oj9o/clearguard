# ClearGuard

Readback verification for air traffic control (ATC) radio.
ClearGuard compares a controller instruction with the pilot's readback, flags
wrong or missing values (call sign, altitude, heading and turn direction, speed,
frequency, runway, squawk), shows the evidence, and stores every check and
reviewer decision in an audit trail.

> Research demonstrator for a university course (MAAI 7102, MBZUAI). The models
> are trained on generated data only; real recorded radio (ATCO2, UWB-ATCC) is
> used only to test them. **Not** for live operations, controller assessment or
> approved training.
>
> **Online demo:** https://clearguard-chi.vercel.app (rules and TF-IDF; see "Online demo").

## Team and contributions

| Who | Contribution |
|---|---|
| Mouza Aldarmaki (individual project) | Problem, proposal, objectives and requirements; design decisions and the changes after feedback; ran the system and the experiments on macOS (full run, voice, ATCO2); organised the human label checks and labelled as annotator 1; reviewed the outputs, the documentation and the report |
| Rashed Almheiri | Annotator 2 (30 generated pairs, 30 real exchanges) |
| Abdullah Aldarmaki | Annotator 3 (30 generated pairs, 30 real exchanges) |

Agreement: Fleiss' kappa 0.57 on the generated pairs (`annotation/agreement.json`)
and 0.16 on the real exchanges (`annotation/real/agreement.json`).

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
| Hardware | Any laptop. Rules and TF-IDF need no GPU (training about 10–20 s on a laptop CPU). DistilBERT (optional) runs on CPU, Apple-silicon GPU (MPS) or CUDA; on Linux `uv sync --extra bert` installs the CUDA build of PyTorch (about 3 GB). On a CPU-only Linux machine install the CPU build first: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`. CPU training takes about 4 minutes per epoch |
| Data | Included: generated data in `data/generated/` (no licence restrictions) and two 12-exchange samples of real recordings in `data/samples/` (ATCO2, UWB-ATCC; CC BY-NC-SA 4.0). The full real corpora are downloaded by the commands in "Real radio" |
| External services / paid APIs | None. Everything runs locally; no API keys |
| Internet | Only for installing packages and, for the optional parts, downloading `distilbert-base-uncased`, Whisper and the real-radio corpora from Hugging Face (no account or token needed) |

## Install

```bash
git clone https://github.com/oj9o/clearguard.git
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

Voice input and the real-radio sessions download Whisper (`openai/whisper-small.en`, about 1 GB) on first use.

## Run the app

```bash
uv run clearguard train      # trains TF-IDF + LR (a few seconds); the rules need no training
uv run clearguard serve      # then open http://127.0.0.1:8000
```

In the browser, the **▶ LIVE SESSION** tab plays a radio session and checks each
exchange as it happens. Every session says whether it is real and where it comes from:

| Session | Real? | Source |
|---|---|---|
| REAL RADIO (Prague, Brno, Sion) | real audio and human transcripts | ATCO2 test set 1h |
| REAL RECORDED RADIO (Prague) | real audio, human transcripts, speaker roles | UWB-ATCC test split |
| REAL UAE CASES | real words, computer voice | GCAA Air Accident Investigation Sector reports AIFN/0008/2016, AIFN/0007/2020, AIFN/0001/2022 |
| Dubai Approach, Abu Dhabi Tower | not real | scripted for the demo with invented call signs |

**START FEED** plays the real recordings back to back. A radar view shows one
blip per aircraft, coloured by the check (green correct, amber incomplete, red
incorrect value) and tagged with the value that differs; the aircraft card shows
the call sign and operator read from the speech. Click a blip or an alert to see
its evidence. The page ends with a table of where every piece of data comes from. In **MANUAL CHECK**, choose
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

### Real radio (optional)

Two public corpora of real recorded ATC radio test the system on real speech.
Neither has readback-error labels, so ClearGuard runs on their human transcripts
and three annotators label a sample.

**UWB-ATCC** (University of West Bohemia; about 20 hours of Czech-airspace radio,
transcribed by hand, every segment labelled controller or pilot; CC BY-NC-SA 4.0;
https://huggingface.co/datasets/Jzuluaga/uwb_atcc):

```bash
uv sync --extra bert --extra radio
uv run clearguard train --bert          # if not done yet
uv run clearguard uwb-fetch             # test split → data/uwb/ (only paired segments are kept)
uv run clearguard uwb-eval              # all methods → results/uwb_exchanges.csv, results/uwb_eval.json
uv run clearguard uwb-sheets            # 30 blind real exchanges → annotation/real/sheets/
uv run clearguard agreement --annotation annotation/real   # after the three workbooks are in annotation/real/completed/
uv run clearguard uwb-demo              # copies 12 exchanges with audio to data/samples/uwb_demo/ for the app
```

Disclosure: the airline lexicon in `src/clearguard/phraseology.py` includes 11 call-sign spellings
for 10 airlines heard in the ATCO2 recordings (Ryanair, easyJet, Wizz Air, Swiss, Air France, KLM,
Austrian, Eurowings, CSA, Time Air), added before the UWB-ATCC evaluation. ATCO2 is a different corpus
from UWB-ATCC. Without these names the rules raise an alert on 45.6% of the 476 UWB-ATCC exchanges
instead of 55.5%; on the 25 annotated ones one alert changes (rules recall 10/14 becomes 9/14,
precision 10/12 becomes 9/11).

The same steps run in GitHub Actions (`.github/workflows/real-recordings.yml`,
`scripts/ci_real_recordings.sh`, about 11 minutes on `ubuntu-latest`), which
commits the results. Results (`results/REAL.md`): 476 real exchanges; on the 25
annotated exchanges with a majority label, the rules reached 71.4% mismatch
recall and 83.3% precision, DistilBERT + rules 92.9% and 65.0%.

**ATCO2** (one free test hour, Prague, Brno and Sion; https://www.atco2.org/data):

`bash scripts/real_radio.sh` downloads the free ATCO2 one-hour test set (real
controller and pilot speech from European towers, about 113 MB, from
https://www.atco2.org/data via Hugging Face), transcribes 40 exchanges with
Whisper, compares them with the human transcripts (`results/atco2_eval.json`:
Whisper kept the instruction values in 40% of exchanges), and starts the app.
ATCO2 does not label speaker roles, so roles follow the recording order.
Requires `uv sync --extra bert --extra radio`.

### Online demo

https://clearguard-chi.vercel.app is the same app on Vercel (`api/index.py`,
`vercel.json`, `requirements.txt`). The rules and TF-IDF run online (the TF-IDF
model is retrained at start-up from `data/generated/train.csv` with the
validation-chosen C); DistilBERT and Whisper are too large for a serverless
function and need a local install. Storage is in `/tmp`, so the audit trail is
reset from time to time. To deploy your own copy: import the repository in
Vercel with the "Other" preset; no settings or keys are needed.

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

No configuration is needed. To change where files go, export these variables in your
shell (`.env.example` lists them; nothing reads a `.env` file):

| Variable | Default | Meaning |
|---|---|---|
| `CLEARGUARD_DB` | `var/clearguard.sqlite` | audit-trail database (created automatically, not committed) |
| `CLEARGUARD_MODEL_DIR` | `models` | trained model files |
| `CLEARGUARD_WHISPER_MODEL` | `openai/whisper-small.en` | Whisper model for voice input |
| `CLEARGUARD_ATCO2_DIR` | `data/atco2` | downloaded ATCO2 audio for the real-radio session |
| `CLEARGUARD_DEMO_NOTE` | (empty) | note shown above the audit log; set by the online demo |
| `CLEARGUARD_HOME` | the repository folder | where `data/`, `models/` and `var/` are looked up |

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

Rules, data and TF-IDF results reproduce exactly. DistilBERT does not: retraining gives
different weights on different hardware (CPU, MPS, CUDA), and its validation scores already
differ between the Mac run (`results/run_log.txt`) and the CPU run in GitHub Actions
(`results/real_recordings_log.txt`); on test, precision can move by several points. Its
Table 1 row is therefore computed from the committed predictions
(`results/test_predictions.csv`), which `scripts/uncertainty.py` re-scores.

How much it varies is measured by `.github/workflows/seeds.yml`, which trains DistilBERT with
seeds 7102, 1 and 2 on a CPU runner and scores each with and without the rule override
(`scripts/seed_run.py`; `uv run clearguard train --bert --seed N` does the same locally). Result
(`results/distilbert_seeds.json`): test recall is stable (97.0–98.0%), but precision ranges from
66.0% to 93.7% (mean 83.6%), against 83.2% for the reported Mac run. DistilBERT alone reaches
94.5–98.0% recall, so the rule override changes little for DistilBERT; for TF-IDF it raises recall
from 77.0% to 93.5% (`results/uncertainty.json`).

```bash
uv run python scripts/uncertainty.py   # results/uncertainty.json: Wilson 95% intervals for every
                                       # recall and precision, TF-IDF with the rule override (post-hoc
                                       # ablation), paired McNemar tests, typed vs spoken voice pairs
```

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

`scripts/check_results.py` re-runs the evaluation in a temporary folder and fails if any
count or score differs from the committed `results/metrics.json` (or the data hashes
changed); `tests/test_check_results.py` shows it fails when one number changes. GitHub
Actions runs it on every push after training the light models (rules and TF-IDF; DistilBERT
is too slow for CI and is checked through its committed predictions), followed by
`scripts/uncertainty.py --check`:

```bash
uv run clearguard train
uv run python scripts/check_results.py   # "Results reproduce exactly for: val/rules, ..."
```


```bash
uv run pytest -q
```

93 tests: number normalisation, value extraction, rule decisions, generator
reproducibility and leakage checks (no template, airline or pair shared
between splits; frozen files match their hashes), metrics and kappa, the API
contract (validation errors including blank text, 404/409, idempotent review and
its history, nothing stored on failure), the audit store under 8 concurrent
threads, the CLI, the evaluation on a small sample, the session library, the
"cannot verify" state, the results check (it fails when one number changes),
the intervals and ablation file, annotation workbooks, real-corpus pairing and scoring (UWB-ATCC ids, speaker roles, stratified sampling), voice input (WAV decoding and the transcription endpoint with a stand-in model), and an end-to-end replay (pair → alert →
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
  service.py       one entry point (Checker.decide) used by the app, the CLI and the evaluation
  phraseology.py   ICAO vocabulary, airline call signs, labels
  db.py            SQLite audit trail (checks, current reviews, append-only review history), thread-safe
  metrics.py       recall, precision, confusion
  api.py           FastAPI app: routers for checks, sessions and system endpoints
  sessions.py      demo radio sessions and which audio files may be served
  pairing.py       controller/pilot turn pairing for replays
  corpus.py        helpers shared by the real-radio corpora
  atco2.py         ATCO2 real-radio download, pairing and Whisper check
  uwb.py           UWB-ATCC real-radio download, pairing, evaluation and annotation sample
  voice.py         optional Whisper transcription (WAV in, text out)
  voice_eval.py    spoken test pairs via macOS text-to-speech
  annotation.py    blind labelling workbooks, Fleiss/Cohen kappa
  evaluate.py      final comparison, results files
  uncertainty.py   Wilson intervals, TF-IDF + override ablation, McNemar, from committed predictions
  cli.py           `clearguard` command
  static/          web page (HTML, CSS, JavaScript)
data/generated/    frozen train/val/test CSVs + MANIFEST.json (hashes)
data/samples/      demo pairs, a turn-labelled replay, demo sessions (sessions/), real-recording samples (atco2_demo/, uwb_demo/)
annotation/        generated-test check: key, workbooks, agreement; annotation/real/: the same for 30 real exchanges
api/               Vercel entry point (index.py)
docs/              REQUIREMENTS.md (user stories), DATA.md (how data is made), ANNOTATION_GUIDE.md
scripts/           reproduce.sh (full run), check_results.py and uncertainty.py (CI checks), voice_check.sh (voice, macOS), real_radio.sh (ATCO2),
                   real_recordings.sh and ci_real_recordings.sh (UWB-ATCC), case_voices.sh (UAE case voices, macOS)
results/           RESULTS.md and metrics.json (generated test), VOICE.md, REAL.md and uwb_*.csv/json (UWB-ATCC), atco2_* (ATCO2)
.github/workflows/ tests.yml (every push), real-recordings.yml (UWB-ATCC pipeline)
tests/             pytest suite
```

## Tested runs

| Date | System | Python | What was run |
|---|---|---|---|
| 29 Nov 2026 | Ubuntu 22.04 (x86-64) | 3.13 | full test suite, generate, train, evaluate, serve |
| 30 Nov 2026 | macOS 27.2.1, Apple M5 (MPS GPU) | 3.14.7 (uv 0.12.10) | `scripts/reproduce.sh`: 59 tests passed, TF-IDF and DistilBERT trained (DistilBERT 2 epochs in 34 s), evaluation; log in `results/run_log.txt` |
| 30 Nov 2026 | macOS 27.2.1, Apple M5 | 3.14.7 | `scripts/voice_check.sh`: 62 tests passed, spoken pair and 40-pair voice evaluation; log in `results/voice_run_log.txt` |
| 30 Nov 2026 | macOS 27.2.1, Apple M5 | 3.14.7 | `scripts/real_radio.sh`: ATCO2 download and 40-exchange Whisper check; log in `results/real_radio_log.txt` |
| 1 Dec 2026 | GitHub Actions `ubuntu-latest` (CPU) | 3.12 | `scripts/ci_real_recordings.sh`: DistilBERT trained on CPU, UWB-ATCC download and evaluation, 11 min; log in `results/real_recordings_log.txt` |
| 4 Dec 2026 | GitHub Actions `ubuntu-latest` (CPU) | 3.12 | `tests.yml`: `uv sync --locked`, 93 tests passed, TF-IDF trained, `check_results.py` (Table 1 rules and TF-IDF rows reproduce exactly) and `uncertainty.py --check` |
| 4 Dec 2026 | GitHub Actions `ubuntu-latest` (CPU), 3 jobs | 3.12 | `seeds.yml`: DistilBERT trained with seeds 7102, 1 and 2 and scored alone and with the rule override; `results/distilbert_seeds.json` |
| 1 Dec 2026 | Vercel (serverless Python) | Vercel default | online demo, rules and TF-IDF |

## References

FAA Order JO 7110.65 (Air Traffic Control) and the FAA Pilot/Controller
Glossary define the readback rules used in the annotation guide; ICAO Doc 9432
(Manual of Radiotelephony) is a supporting reference. DistilBERT:
`distilbert-base-uncased` (Apache-2.0) from Hugging Face.
Real radio: ATCO2 test set 1h (Zuluaga-Gomez et al., 2022, arXiv:2211.04054);
UWB-ATCC (Šmídl et al., 2019, Language Resources and Evaluation; CC BY-NC-SA 4.0).
