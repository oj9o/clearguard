from openpyxl import load_workbook

from clearguard.annotation import ANNOTATORS, CHOICES, agreement, make_sheets


def test_sheets_are_blind_and_agreement_is_computed(small_data, tmp_path):
    paths = make_sheets(small_data["test"], tmp_path, n=30, seed=5, prefix="A")
    assert len(paths) == 3
    header = [c.value for c in load_workbook(paths[0])["Label"][1]]
    assert "generated_label" not in header and header[:4] == ["item_id", "controller_instruction", "pilot_readback", "label"]

    key = {}
    for line in (tmp_path / "key.csv").read_text().splitlines()[1:]:
        item, _, gen, _ = line.split(",")
        key[item] = gen
    (tmp_path / "completed").mkdir()
    for k, (name, path) in enumerate(zip(ANNOTATORS, paths)):
        wb = load_workbook(path)
        ws = wb["Label"]
        for row in ws.iter_rows(min_row=2):
            label = key[row[0].value]
            if k == 2 and row[0].value == "A001":  # one disagreement
                label = "correct" if label != "correct" else "incomplete"
            row[3].value = {v: k for k, v in CHOICES.items()}[label]  # what the dropdown writes
        wb.save(tmp_path / "completed" / path.name)
    result = agreement(tmp_path)
    assert result["items_fully_labelled"] == 30
    assert 0.9 < result["fleiss_kappa"] < 1.0
    assert result["majority_vs_generated_agreement"] == 1.0
