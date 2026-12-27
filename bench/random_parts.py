"""What part of a failing random case is wrong on a card (src/tests/random_on_card.py)::

    python bench/random_parts.py SEED [SEED ...]

The normal operator of the case with one setting changed at a time: how far it is from
the encoding followed by its adjoint, where its numbers are not finite, and its plan.
Then the case itself, with the same settings.
"""

import os
import pathlib
import sys

os.environ.setdefault("MRLANG_WISDOM", "0")
TESTS = pathlib.Path(__file__).resolve().parents[1] / "src" / "tests"
sys.path.insert(0, str(TESTS))

import random_on_card  # noqa: E402
import test_random_encodings as encodings  # noqa: E402
import test_random_solves as solves  # noqa: E402
import torch  # noqa: E402

CHANGED = [
    {},
    {"budget": None},
    {"budget": 32.0},
    {"lines": "0"},
    {"places": "0"},
    {"places": "1"},
    {"short": "0"},
    {"phase": None},
]


def planes(bad: torch.Tensor) -> str:
    """Along each axis, how many entries hold a number that is not finite."""
    axes = range(bad.dim())
    counts = [int(bad.movedim(a, 0).flatten(1).any(1).sum()) for a in axes]
    return f"not finite in {counts} of {[*bad.shape]}"


def look(seed: int, draw) -> str:
    """The plan of the normal operator, and where its numbers are not finite."""
    at, a = draw(seed)
    x = torch.randn(at["image"], dtype=torch.complex64, device=a["maps"].device)
    try:
        with encodings.chosen(at, x.numel()):
            N = encodings.made(at, a).N
            bad = ~torch.isfinite(torch.view_as_real(N(x))).all(-1)
            return f"{planes(bad)}\n{N.plan()}"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:300]}"


def main() -> None:
    for seed in map(int, sys.argv[1:]):
        for change in CHANGED:

            def draw(s, change=change):
                at, a = random_on_card.draw(s)
                if "phase" in change:
                    a.pop("phase", None)
                at.update({k: v for k, v in change.items() if k != "phase"})
                return at, a

            print(seed, change, look(seed, draw), flush=True)
            for name, part in (("N", encodings.differences), ("solve", solves.gap)):
                try:
                    off, close, *_ = part(seed, draw)
                    said = {k: f"{v:.1e}" for k, v in off.items() if not v < close}
                except Exception as e:  # noqa: BLE001
                    said = f"{type(e).__name__}: {str(e)[:300]}"
                print(seed, change, name, said or "right", flush=True)


if __name__ == "__main__":
    main()
