"""Write results/uncertainty.json from the committed prediction files (see clearguard/uncertainty.py).

    uv run python scripts/uncertainty.py          # write the file
    uv run python scripts/uncertainty.py --check  # exit 1 if the committed file differs
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clearguard.uncertainty import build, dumps  # noqa: E402

OUT = ROOT / "results" / "uncertainty.json"


def main(argv: list[str]) -> int:
    text = dumps(build(ROOT))
    if "--check" in argv:
        if not OUT.exists() or OUT.read_text() != text:
            print("results/uncertainty.json does NOT match the committed prediction files")
            return 1
        print("results/uncertainty.json matches the committed prediction files")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
