import json
from pathlib import Path

from clearguard.generator import (
    CONTROLLER, PILOT, SPLIT_AIRLINES, generate_all, generate_split, read_csv, say_digits, sha256,
)
from clearguard.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]


def test_same_seed_same_data():
    a = [p.__dict__ for p in generate_split("val", 50, seed=3)]
    b = [p.__dict__ for p in generate_split("val", 50, seed=3)]
    assert a == b


def test_label_balance(small_data):
    labels = [r["label"] for r in small_data["train"]]
    assert labels.count("correct") == 200
    assert labels.count("incorrect_value") == 100
    assert labels.count("incomplete") == 100


def test_each_template_and_airline_belongs_to_one_split():
    for table in (CONTROLLER, PILOT):
        for slot, by_split in table.items():
            seen = [t for split in by_split.values() for t in split]
            assert len(seen) == len(set(seen)), f"template reused across splits for {slot}"
    airlines = [a for split in SPLIT_AIRLINES.values() for a in split]
    assert len(airlines) == len(set(airlines))


def test_no_pair_appears_in_two_splits(small_data):
    keys = {s: {(r["instruction"].lower(), r["readback"].lower()) for r in rows} for s, rows in small_data.items()}
    assert not keys["train"] & keys["test"]
    assert not keys["train"] & keys["val"]
    assert not keys["val"] & keys["test"]


def test_test_set_uses_only_test_airlines(small_data):
    for r in small_data["test"]:
        assert any(a in r["instruction"].lower() for a in SPLIT_AIRLINES["test"])


def test_spoken_numbers_round_trip():
    for digits in ("270", "090", "412", "4521", "118", "205", "300", "27"):
        for style in ("icao", "plain", "grouped", "numerals"):
            assert normalize(say_digits(digits, style)) == digits, (digits, style)


def test_frozen_files_match_manifest():
    data = ROOT / "data" / "generated"
    manifest = json.loads((data / "MANIFEST.json").read_text())
    for name, info in manifest["files"].items():
        assert sha256(data / name) == info["sha256"], f"{name} changed after it was frozen"
    test = read_csv(data / "test.csv")
    assert len(test) >= 400
    assert sum(r["label"] != "correct" for r in test) >= 200


def test_regeneration_reproduces_frozen_files(tmp_path):
    manifest = generate_all(tmp_path)
    frozen = json.loads((ROOT / "data" / "generated" / "MANIFEST.json").read_text())
    assert manifest == frozen
