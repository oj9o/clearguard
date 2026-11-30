import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clearguard.generator import generate_split  # noqa: E402


@pytest.fixture(scope="session")
def small_data():
    """Small synthetic splits made on the fly (fixtures only, no real data)."""
    return {s: [p.__dict__ for p in generate_split(s, n, seed=1)] for s, n in
            (("train", 400), ("val", 120), ("test", 120))}
