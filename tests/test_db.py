"""The audit store under concurrent use, and the review history."""

from concurrent.futures import ThreadPoolExecutor

from clearguard.db import AuditStore

RESULT = {"label": "correct", "alert": False, "confidence": None, "reason": "r", "evidence": []}


def test_store_is_safe_under_concurrency(tmp_path):
    store = AuditStore(tmp_path / "a.sqlite")

    def work(i):
        cid = store.add_check(f"instr {i}", "rb", "rules", "v", RESULT)
        store.set_review(cid, f"r{i}", "confirm", "correct", "")
        return i, store.get(cid)

    with ThreadPoolExecutor(8) as pool:
        for i, row in pool.map(work, range(400)):
            assert row["instruction"] == f"instr {i}"
            assert row["review"]["reviewer"] == f"r{i}"
    assert store.counts()["checks"] == 400


def test_failed_write_leaves_nothing(tmp_path):
    store = AuditStore(tmp_path / "a.sqlite")
    bad = dict(RESULT, evidence=object())  # cannot be stored as JSON
    try:
        store.add_check("i", "r", "rules", "v", bad)
    except TypeError:
        pass
    assert store.counts()["checks"] == 0


def test_later_review_keeps_the_earlier_one_in_history():
    store = AuditStore(":memory:")
    cid = store.add_check("i", "r", "rules", "v", RESULT)
    store.set_review(cid, "A", "confirm", "correct", "")
    store.set_review(cid, "A", "confirm", "correct", "")  # same PUT again: no new history row
    store.set_review(cid, "B", "correct", "incomplete", "heading missing")
    history = store.review_history(cid)
    assert [(h["reviewer"], h["decision"]) for h in history] == [("A", "confirm"), ("B", "correct")]
    assert store.get(cid)["review"]["reviewer"] == "B"  # current state is the latest decision
