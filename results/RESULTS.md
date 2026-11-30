# ClearGuard results

Generated 2026-11-29T18:39:53+00:00 by `clearguard evaluate`. Targets: mismatch recall ≥ 90.0%, alert precision ≥ 85.0%.

## Frozen test set (unseen phrasing and airlines)

400 pairs, 200 labelled mismatches.

| Method | Mismatch recall | Alert precision | Missed (FN) | False alerts (FP) |
|---|---|---|---|---|
| Deterministic rules | 83.5% | 80.7% | 33 | 40 |
| TF-IDF + Logistic Regression | 77.0% | 55.4% | 46 | 124 |

## Validation set

600 pairs, 300 labelled mismatches.

| Method | Mismatch recall | Alert precision | Missed (FN) | False alerts (FP) |
|---|---|---|---|---|
| Deterministic rules | 100.0% | 100.0% | 0 | 0 |
| TF-IDF + Logistic Regression | 75.3% | 63.1% | 74 | 132 |

## Appendix: confusion matrices on the test set (rows = true label)

**Deterministic rules**

| true \ predicted | correct | incorrect_value | incomplete |
|---|---|---|---|
| correct | 160 | 1 | 39 |
| incorrect_value | 15 | 77 | 8 |
| incomplete | 18 | 0 | 82 |

**TF-IDF + Logistic Regression**

| true \ predicted | correct | incorrect_value | incomplete |
|---|---|---|---|
| correct | 76 | 5 | 119 |
| incorrect_value | 42 | 7 | 51 |
| incomplete | 4 | 0 | 96 |
