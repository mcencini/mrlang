"""The tests that a change touches, for the checks of a pull request into another one's
branch: that one runs them all.

    python tools/pick_tests.py BASE [PART PARTS]    # paths below src/, one a line

Test files that changed, those that name a changed module or kernel file, those of
kernels compiled here (``*_on_host``) where any kernel's source changed, and ``ALWAYS``.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "src" / "tests"
#: What nearly every change can break, some minutes together.
ALWAYS = ("test_layout", "test_native_solvers", "test_algebra")


def picked(changed: list[str]) -> list[str]:
    files = [pathlib.Path(p) for p in changed]
    names = {f.stem for f in files if f.parts[:2] == ("src", "mrlang")} - {"__init__"}
    built = [f for f in files if f.parts[0] in ("runtime", "compiler")]
    names |= {f.name for f in built if f.name != "CMakeLists.txt"}
    out = []
    for test in sorted(TESTS.glob("test_*.py")):
        text = test.read_text()
        here = f"src/tests/{test.name}" in changed or test.stem in ALWAYS
        here |= any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)
        here |= bool(built) and test.stem.endswith("_on_host")
        if here:
            out.append(f"tests/{test.name}")
    return out


def main() -> None:
    base, *share = sys.argv[1:]
    part, parts = map(int, share) if share else (0, 1)
    diff = ["git", "diff", "--name-only", base, "HEAD"]
    changed = subprocess.run(diff, cwd=ROOT, check=True, capture_output=True, text=True)
    print(*picked(changed.stdout.split())[part::parts], sep="\n")


if __name__ == "__main__":
    main()
