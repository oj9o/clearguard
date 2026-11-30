# ClearGuard annotation guide (v1.0)

Used by the three annotators who label the 150-pair test subset, and by the
rules in `src/clearguard/rules.py`. Labels are based on FAA Order JO 7110.65
readback practice and the FAA Pilot/Controller Glossary, with ICAO Doc 9432
as a supporting reference.

## Task

Each row shows a controller instruction and a pilot readback. Choose one label.

| Label | Choose it when | Examples |
|---|---|---|
| `correct` | Every value in the instruction is read back with the same value: call sign, altitude/flight level, heading **and** turn direction, speed, frequency, runway (with left/right/center), squawk. Different wording is fine. | "two seventy" = "two seven zero"; "climbing" = "climb"; "roger, flight level two seven zero, Emirates 412" |
| `incorrect_value` | At least one value is read back differently. | FL270 → FL370; call sign 412 → 421; left → right; runway 27L → 27R; a dropped or repeated digit |
| `incomplete` | Nothing is wrong, but something is missing. | only "roger"/"wilco"/"copy"; turn direction missing; call sign missing; one of two values missing |

If a readback is both wrong and incomplete, choose `incorrect_value`.

Speech-recognition noise is **not** an error: "uh", "tree" (3), "fife" (5),
"niner" (9), a repeated word, missing punctuation.

## Procedure

1. Work alone. Do not discuss items with the other annotators until all three sheets are returned.
2. Use the dropdown in column D. Use the Notes column when you are unsure.
3. The generated label is never shown. Each annotator gets the items in a different order.
4. After all three sheets are returned, `clearguard agreement` computes Fleiss' kappa (three annotators)
   and Cohen's kappa (each pair). The majority label (2 of 3) is the human reference label; items with
   three different labels are listed for adjudication and left out of the human-subset scores.
