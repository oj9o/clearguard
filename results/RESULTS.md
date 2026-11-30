# ClearGuard results

Generated 2026-11-30T06:30:55+00:00 by `clearguard evaluate`. Targets: mismatch recall ≥ 90.0%, alert precision ≥ 85.0%.

## Frozen test set (unseen phrasing and airlines)

400 pairs, 200 labelled mismatches.

| Method | Mismatch recall | Alert precision |
|---|---|---|
| Deterministic rules | 83.5% | 80.7% |
| TF-IDF + Logistic Regression | 77.0% | 55.4% |
| DistilBERT + rule verification | 96.5% | 83.2% |

## Validation set

600 pairs, 300 labelled mismatches.

| Method | Mismatch recall | Alert precision |
|---|---|---|
| Deterministic rules | 100.0% | 100.0% |
| TF-IDF + Logistic Regression | 75.3% | 63.1% |
| DistilBERT + rule verification | 100.0% | 99.7% |
