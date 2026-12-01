import csv

from clearguard.uwb import build_pairs, parse_id, sample_for_annotation, score_human


def seg(rec, start, end, role, text):
    return {"segment_id": f"uwb-atcc_{rec}_{start:06d}_{end:06d}_{role}", "recording": rec,
            "start": start / 100, "end": end / 100, "role": "controller" if role == "AT" else "pilot", "text": text}


def test_parse_id_reads_recording_times_and_role():
    meta = parse_id("uwb-atcc_ACCU-0agmXf_005167_005527_AT")
    assert meta == {"recording": "ACCU-0agmXf", "start": 51.67, "end": 55.27, "role": "controller"}
    assert parse_id("uwb-atcc_ACCU-0agmXf_005602_005744_PI")["role"] == "pilot"
    assert parse_id("not an id") is None


def test_pairs_need_controller_value_then_pilot_in_same_recording():
    segs = [
        seg("R1", 0, 395, "AT", "sky shuttle one one four zero now descend flight level three three zero"),
        seg("R1", 479, 630, "PI", "descending flight level three three zero sky shuttle one one four zero"),
        seg("R1", 700, 800, "AT", "lufthansa seven three nine praha"),          # no value: skipped
        seg("R1", 820, 900, "PI", "radar contact"),
        seg("R2", 0, 300, "AT", "lufthansa two five five zero squawk one four five two"),
        seg("R3", 0, 200, "PI", "squawking one four five two"),               # other recording: no pair
    ]
    pairs = build_pairs(segs)
    assert len(pairs) == 1
    assert pairs[0]["instruction_values"] == "altitude=FL330"
    assert pairs[0]["readback"].startswith("descending")


def test_annotation_sample_mixes_alerted_and_quiet_pairs():
    rows = [{"pair_id": f"U{i:04d}", "instruction": "i", "readback": "r",
             "label_rules": "incomplete" if i % 3 == 0 else "correct"} for i in range(60)]
    items = sample_for_annotation(rows, n=30)
    assert len(items) == 30
    assert sum(it["label"] != "correct" for it in items) == 15
    assert len({it["pair_id"] for it in items}) == 30


def test_score_human_uses_majority_labels(tmp_path):
    res, ann = tmp_path / "results", tmp_path / "annotation"
    res.mkdir(); ann.mkdir()
    with (res / "uwb_exchanges.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "label_rules"])
        w.writeheader()
        w.writerows([{"pair_id": "U1", "label_rules": "incorrect_value"}, {"pair_id": "U2", "label_rules": "correct"},
                     {"pair_id": "U3", "label_rules": "incomplete"}])
    with (ann / "adjudicated.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "majority_label"])
        w.writeheader()
        w.writerows([{"pair_id": "U1", "majority_label": "incorrect_value"},
                     {"pair_id": "U2", "majority_label": "incomplete"}, {"pair_id": "U3", "majority_label": "correct"}])
    out = score_human(res, ann)
    assert out["pairs"] == 3
    assert out["rules"]["recall"] == 0.5 and out["rules"]["precision"] == 0.5


def test_real_sample_is_detected_from_the_key(tmp_path):
    from clearguard.uwb import is_real_sample

    (tmp_path / "key.csv").write_text("item_id,pair_id,generated_label,error_type\nR01,U0001,correct,real\n")
    assert is_real_sample(tmp_path)
    (tmp_path / "key.csv").write_text("item_id,pair_id,generated_label,error_type\nC01,T0001,correct,none\n")
    assert not is_real_sample(tmp_path)
