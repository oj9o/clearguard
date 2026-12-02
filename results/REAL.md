# Real recorded radio (UWB-ATCC)

476 real controller-pilot exchanges (UWB-ATCC test split, human transcripts, speaker roles labelled).

## Alert share on all 476 exchanges

| Method | Alerts |
|---|---|
| rules | 55.5% |
| tfidf_lr | 94.5% |
| distilbert_rules | 90.1% |

## Scores on real exchanges labelled by three annotators

Fleiss' kappa 0.155; all three agree on 9/30; 5 items have no majority and are left out (n = 25).

| Method | Mismatch recall | Mismatch precision |
|---|---|---|
| rules | 71.4% (10/14) | 83.3% (10/12) |
| tfidf_lr | 92.9% (13/14) | 56.5% (13/23) |
| distilbert_rules | 92.9% (13/14) | 65.0% (13/20) |

30 real exchanges drawn half from rules alerts and half from rules passes (seed 2029), labelled blind by three annotators; items without a majority label are left out. Because the sample is stratified on the rules' decision, these are estimates on the sample, not on all exchanges.
