"""The listed kernels as a card runs them, on a processor, against the installed way.

python bench/any_product/check_on_host.py DIR     # what compare.py --emit wrote
"""

import pathlib
import shutil
import sys
import tempfile

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src" / "tests")]

import card_on_host  # noqa: E402
import compare  # noqa: E402


def main():
    units = [pathlib.Path(sys.argv[1]) / f"{name}.cu" for name in ("any2", "any3")]
    wrong = 0
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp)
        (out / "lines").mkdir()
        shutil.copy(HERE / "listed.h", out / "lines")
        lib = card_on_host.lines(out, *units)
        cpu = torch.device("cpu")
        for n, coils in (((32, 24), 5), ((40, 64), 3), ((12, 16, 20), 3)):
            for name, op, around, mask in compare.cases(n, coils, cpu):
                x = torch.randn(n, dtype=torch.complex64)
                maps = torch.zeros(1, dtype=torch.complex64).expand(coils, *n)
                y = torch.empty_like(x)
                short = "any2" if len(n) == 2 else "any3"
                compare.generic(lib, short, maps, mask, around)(x, y)
                want = op(x)
                error = float((y - want).abs().max() / want.abs().max())
                wrong += error > 2e-6
                print(n, name, f"{error:.0e}", flush=True)
    sys.exit(f"{wrong} wrong" if wrong else 0)


if __name__ == "__main__":
    main()
