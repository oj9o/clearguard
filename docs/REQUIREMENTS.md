# Requirements and user stories

Written at the start of implementation from the approved proposal and the
instructor's feedback. Each item names how it is verified.

## Users

- **Instructor / safety analyst** reviewing simulated controller-pilot exchanges.
- **Researcher** (the author) comparing verification methods.
- **Grader** who must install, run and reproduce the project.

## User stories

| ID | As a... | I want to... | so that... | Verified by |
|---|---|---|---|---|
| US1 | reviewer | paste an instruction and its readback and get a label | I can see at once whether the readback is safe to accept | `test_api.py::test_check_is_stored_with_evidence` |
| US2 | reviewer | see which value differs (instruction vs readback) | I can trust or challenge the alert | `test_rules.py::test_evidence_names_the_wrong_value` |
| US3 | reviewer | confirm or correct a result and add a note | mistakes are recorded, not lost | `test_api.py::test_review_is_idempotent_and_closes_the_alert` |
| US4 | reviewer | see open alerts separately from reviewed ones | nothing is left unchecked | `test_end_to_end.py` |
| US5 | analyst | replay a recorded session | every instruction is paired with its readback and checked | `test_end_to_end.py::test_replay_alert_correction_and_audit` |
| US6 | researcher | compare rules, TF-IDF + LR and DistilBERT + rules on the same frozen test set | I learn whether learned models help with unusual wording | `clearguard evaluate`, `results/RESULTS.md` |
| US7 | researcher | know that the test labels are reliable | the results can be believed | three annotators, Fleiss' kappa (`clearguard agreement`) |
| US8 | grader | install and run everything with a few commands | I can reproduce the reported numbers | README, `scripts/reproduce.sh`, GitHub Actions |

## Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Normalise spoken numbers (ICAO digits, plain digits, grouped numbers, numerals) and common abbreviations. |
| FR2 | Extract call sign, altitude/flight level, heading, turn direction, speed, frequency, runway and squawk. |
| FR3 | Label each pair as `correct`, `incorrect_value` or `incomplete` with a one-sentence reason and an evidence table. |
| FR4 | Offer three methods: deterministic rules, TF-IDF + logistic regression, DistilBERT with rule verification (optional install). |
| FR5 | Store every check (inputs, method, model version, result) and every review in SQLite. |
| FR6 | Pair controller and pilot turns in a replay by call sign; flag uncertain pairings. |
| FR7 | Generate reproducible synthetic data with no template, airline or pair shared between splits. |

## Non-functional requirements

| ID | Requirement |
|---|---|
| NFR1 | Runs locally on a laptop; no paid service, API key or GPU required. |
| NFR2 | Invalid requests are rejected (422/404/409) and write nothing. |
| NFR3 | Reviews are idempotent: sending the same review twice gives the same state. |
| NFR4 | Test data is frozen (SHA-256) and used only for the final evaluation. |
| NFR5 | Generated data only; the app states that it is not for live operations or assessment. |

## Success criteria (two, as agreed after feedback)

1. Mismatch recall ≥ 90% on the frozen test set.
2. Alert precision ≥ 85% on the frozen test set.
