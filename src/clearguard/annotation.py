"""Independent human labelling of a test subset, and agreement statistics.

1. `make_sheets` draws a stratified sample of test pairs (equal numbers of each
   generated label), and writes one Excel workbook per annotator. Each workbook
   has its own random order and never shows the generated label.
2. Three people label their workbook independently, following
   docs/ANNOTATION_GUIDE.md (the same text is in the "Guide" sheet).
3. `agreement` reads the three workbooks and reports Fleiss' kappa (all three),
   Cohen's kappa (each pair), the majority label per item, and how often the
   majority agrees with the generated label. Items without a majority are
   listed for adjudication.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .metrics import cohen_kappa, fleiss_kappa, pairwise_cohen
from .phraseology import LABELS

GUIDE = [
    "ClearGuard annotation guide v1.0 (also in docs/ANNOTATION_GUIDE.md)",
    "",
    "For each row, read the controller instruction and the pilot readback. Choose ONE label:",
    "correct - every value in the instruction is read back with the same value: call sign, altitude or",
    "    flight level, heading and turn direction, speed, frequency, runway (with left/right/center), squawk.",
    "    Different wording is fine (e.g. 'two seventy' = 'two seven zero'; 'climbing' = 'climb').",
    "incorrect_value - at least one value is read back differently (FL270 -> FL370, call sign 412 -> 421,",
    "    left -> right, runway 27L -> 27R, a dropped or repeated digit).",
    "incomplete - nothing is wrong, but something is missing: a value, the turn direction, or the call sign;",
    "    or the pilot only acknowledges ('roger', 'wilco', 'copy').",
    "If a readback is both wrong and incomplete, choose incorrect_value.",
    "Speech-recognition noise such as 'uh', 'tree' (three), 'fife' (five), 'niner' (nine) is not an error.",
    "Work alone, do not discuss items with other annotators, and use the Notes column if you are unsure.",
]

ANNOTATORS = ("annotator_1", "annotator_2", "annotator_3")

# What annotators see in the dropdown (Arabic + English) -> stored label.
CHOICES = {
    "متطابق - correct": "correct",
    "رقم أو اسم مختلف - incorrect_value": "incorrect_value",
    "ناقص - incomplete": "incomplete",
}

# Arabic guide: (explanation in Arabic, optional English example) per row.
GUIDE_AR = [
    ("طريقة التعبئة (حوالي 10 دقائق، بدون كتابة ملاحظات)", ""),
    ("", ""),
    ("في كل سطر: المراقب الجوي يعطي تعليمات (العمود B)، والطيار يكررها (العمود C).", ""),
    ("السؤال: هل كرر الطيار نفس الأرقام ونفس اسم الطائرة؟ اختر من القائمة في العمود D.", ""),
    ("", ""),
    ("متطابق: كل الأرقام واسم الطائرة نفسها. طريقة النطق لا تهم، مثلاً:", "two seven zero = two seventy = 270;  niner = 9;  tree = 3;  fife = 5"),
    ("رقم أو اسم مختلف: رقم واحد على الأقل مختلف، أو رقم الطائرة مختلف، أو left بدل right، أو 27L بدل 27R.", ""),
    ("ناقص: لا يوجد خطأ لكن شيء ناقص: رقم لم يُكرر، أو left/right ناقصة، أو اسم الطائرة غير موجود، أو الطيار قال فقط roger / wilco / copy.", ""),
    ("إذا كان فيه خطأ ونقص معاً، اختر: رقم أو اسم مختلف.", ""),
    ("", ""),
    ("أمثلة (ليست من الأسطر المطلوبة):", ""),
    ("المراقب قال:", "Emirates 412, climb flight level two seven zero"),
    ("متطابق", "climb flight level two seventy, Emirates 412"),
    ("رقم أو اسم مختلف (370 بدل 270)", "climb flight level three seven zero, Emirates 412"),
    ("رقم أو اسم مختلف (421 بدل 412)", "climb flight level two seven zero, Emirates 421"),
    ("ناقص (لم يكرر الرقم)", "roger, Emirates 412"),
    ("ناقص (اسم الطائرة غير موجود)", "climb flight level two seven zero"),
    ("", ""),
    ("اشتغل لحالك، ولا تستخدم أدوات ذكاء اصطناعي، ولا تناقش الأسطر مع أحد. عمود الملاحظات اختياري.", ""),
]


def sample_items(test_rows: list[dict], n: int, seed: int, prefix: str = "A") -> list[dict]:
    rng = random.Random(seed)
    per_label = n // len(LABELS)
    items = []
    for label in LABELS:
        pool = [r for r in test_rows if r["label"] == label]
        items += rng.sample(pool, per_label)
    rng.shuffle(items)
    return [{"item_id": f"{prefix}{i + 1:03d}", **r} for i, r in enumerate(items)]


def make_sheets(test_rows: list[dict], out_dir: Path, n: int = 30, seed: int = 2028, prefix: str = "C",
                items: list[dict] | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    (out_dir / "sheets").mkdir(parents=True, exist_ok=True)
    items = items if items is not None else sample_items(test_rows, n, seed, prefix)

    with (out_dir / "key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "pair_id", "generated_label", "error_type"])
        w.writeheader()
        for it in items:
            w.writerow({"item_id": it["item_id"], "pair_id": it["pair_id"],
                        "generated_label": it["label"], "error_type": it["error_type"]})

    paths = []
    for k, name in enumerate(ANNOTATORS):
        order = items[:]
        random.Random(seed + k + 1).shuffle(order)
        wb = Workbook()
        ws = wb.active
        ws.title = "Label"
        ws.append(["item_id", "controller_instruction", "pilot_readback", "label", "notes (optional)"])
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F3A5F")
        for it in order:
            ws.append([it["item_id"], it["instruction"], it["readback"], "", ""])
        dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="اختر من القائمة",
                            error="اختر: متطابق / رقم أو اسم مختلف / ناقص")
        ws.add_data_validation(dv)
        dv.add(f"D2:D{len(order) + 1}")
        for col, width in zip("ABCDE", (9, 62, 62, 34, 22)):
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2):
            for cell in row[1:3]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"
        guide = wb.create_sheet("طريقة التعبئة", 0)
        guide.sheet_view.rightToLeft = True
        for ar, en in GUIDE_AR:
            guide.append([ar, en])
        guide.column_dimensions["A"].width = 70
        guide.column_dimensions["B"].width = 60
        for row in guide.iter_rows():
            row[0].alignment = Alignment(horizontal="right", vertical="top", wrap_text=True, readingOrder=2)
            row[1].alignment = Alignment(horizontal="left", vertical="top", wrap_text=True, readingOrder=1)
        guide["A1"].font = Font(bold=True, size=14)
        english = wb.create_sheet("Guide (English)")
        for line in GUIDE:
            english.append([line])
        english.column_dimensions["A"].width = 120
        path = out_dir / "sheets" / f"ClearGuard_labels_{name}.xlsx"
        wb.save(path)
        paths.append(path)
    return paths


def read_sheet(path: Path) -> dict[str, str]:
    ws = load_workbook(path, read_only=True)["Label"]
    labels = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row and row[0]:
            raw = str(row[3]).strip() if row[3] else ""
            labels[str(row[0])] = CHOICES.get(raw, raw.lower())
    return labels


def agreement(annotation_dir: Path) -> dict:
    annotation_dir = Path(annotation_dir)
    sheets = {name: annotation_dir / "completed" / f"ClearGuard_labels_{name}.xlsx" for name in ANNOTATORS}
    missing = [str(p) for p in sheets.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Completed sheets not found: " + ", ".join(missing))
    labels = {name: read_sheet(p) for name, p in sheets.items()}
    with (annotation_dir / "key.csv").open(newline="", encoding="utf-8") as f:
        key = {r["item_id"]: r for r in csv.DictReader(f)}

    complete = [i for i in key if all(labels[a].get(i) in LABELS for a in ANNOTATORS)]
    raters = {a: [labels[a][i] for i in complete] for a in ANNOTATORS}
    ratings = [[labels[a][i] for a in ANNOTATORS] for i in complete]

    rows, no_majority = [], []
    for i, item_ratings in zip(complete, ratings):
        top, votes = Counter(item_ratings).most_common(1)[0]
        majority = top if votes >= 2 else ""
        if not majority:
            no_majority.append(i)
        rows.append({"item_id": i, "pair_id": key[i]["pair_id"], **dict(zip(ANNOTATORS, item_ratings)),
                     "majority_label": majority, "generated_label": key[i]["generated_label"]})
    with (annotation_dir / "adjudicated.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with_majority = [r for r in rows if r["majority_label"]]
    result = {
        "items_in_key": len(key),
        "items_fully_labelled": len(complete),
        "fleiss_kappa": round(fleiss_kappa(ratings), 3),
        "cohen_kappa_pairs": {k: round(v, 3) for k, v in pairwise_cohen(raters).items()},
        "items_all_three_agree": sum(len(set(r)) == 1 for r in ratings),
        "items_without_majority": no_majority,
        "majority_vs_generated_agreement": round(
            sum(r["majority_label"] == r["generated_label"] for r in with_majority) / max(len(with_majority), 1), 3),
        "majority_vs_generated_kappa": round(cohen_kappa([r["majority_label"] for r in with_majority],
                                                         [r["generated_label"] for r in with_majority]), 3)
        if with_majority else None,
    }
    (annotation_dir / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
