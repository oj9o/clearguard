# How the data is made

ClearGuard does not use real radio recordings. Real recordings are licence-restricted, and no public
corpus labels whether a readback matches its instruction. Instead, `clearguard generate` writes
synthetic pairs whose label is known by construction. This page explains how, and what the data can
and cannot show.

## Steps for one pair

1. **Scenario.** One of 11 instruction types: single values (altitude, heading, speed, frequency,
   runway, squawk) and common combinations (heading + altitude, altitude + speed,
   heading + altitude + speed, ...).
2. **Values.** Sampled from realistic ranges: FL100–FL410 or 2,000–15,000 ft; headings in 5° steps;
   speeds 160–320 kt; VHF frequencies 118–135.975 MHz; runways 01–36 with optional L/R/C;
   octal squawk codes (emergency codes excluded).
3. **Label.** 50% correct, 25% incorrect value, 25% incomplete.
4. **Error.** Exactly one change per mismatch:
   - incorrect value: digit substitution, digit transposition, dropped or repeated digit,
     similar call sign (412 → 421), turn direction swapped, runway side swapped;
   - incomplete: acknowledgement only ("roger"), call sign omitted, one value omitted, turn
     direction omitted.
5. **Wording.** Controller and pilot phrases come from separate template lists. Numbers are said
   in one of four styles: ICAO digits ("tree fife niner"), plain digits, grouped ("two seventy",
   "one twenty four point three five") or numerals ("270").
6. **Noise.** 25% of readbacks get speech-recognition-like noise that does not change values
   ("uh", "tree", "flight-level", a repeated word).

## Splits and leakage control

| Split | Pairs | Mismatches | Phrase templates | Airlines |
|---|---|---|---|---|
| train | 3,000 | 1,500 | train-only list | Emirates, Etihad, Speedbird, Lufthansa, Delta, United |
| val | 600 | 300 | val-only list | Qatari, Saudia, Air India |
| test | 400 | 200 | test-only list | Turkish, Gulf Air, Oman Air, Sky Dubai, Shamrock |

Every phrase template and every airline is used in exactly one split, and no instruction/readback
pair appears twice. `tests/test_generator.py` checks all three properties. The test split is
therefore worded in ways that no model saw during training, which is what the comparison
between rules and learned models needs.

The files in `data/generated/` are frozen: `MANIFEST.json` stores their SHA-256 hashes, and a
test fails if they change. `clearguard generate` (seed 7102) recreates them byte for byte.

## Known limitations

- The rules were written alongside the generator, so their training/validation scores
  (100%) are not evidence. The test split (unseen wording) and the human-labelled subset are
  the meaningful measurements.
- The data contains no real radio speech, accents, overlapping transmissions or
  non-English words. Results on generated text are not evidence of performance on real
  radio traffic.
- Labels follow one written guide (docs/ANNOTATION_GUIDE.md). Three independent annotators
  checked them on a 30-pair test subset: Fleiss' kappa 0.57, and the majority label matched the
  generated label for all 30 pairs (annotation/agreement.json).
