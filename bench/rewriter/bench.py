"""The two libraries of build.sh against each other: the same answers for the
encodings below and for random products, and what each costs.

    python bench/rewriter/bench.py [folder of the libraries]
"""

import ctypes
import pathlib
import random
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
MULTIPLY, FFT, PAD, MIX, NUFFT, SUM = 1, 2, 3, 4, 7, 8


def f(kind, a=-1, b=-1, axis=0, flag=0, into=4, out=4, rank_a=4):
    return (kind, 0, a, b, axis, flag, into, out, rank_a)


# Factors in the order of the product, weights by number; images 3-D.
CASES = {
    "Cartesian": [
        f(MULTIPLY, 0, rank_a=3),
        f(FFT, axis=3, flag=1),
        f(MULTIPLY, 1, into=3),
    ],
    "Cartesian, rank 4": [
        f(MULTIPLY, 0, into=5, out=5),
        f(MIX, 2, axis=1, into=5, out=5, rank_a=2),
        f(FFT, axis=3, flag=1, into=5, out=5),
        f(MULTIPLY, 1, out=5, rank_a=5),
    ],
    "radial, zero-filled": [f(NUFFT, 0, axis=3, flag=256), f(MULTIPLY, 1, into=3)],
    "radial, 8 sets": [f(NUFFT, 0, axis=3, flag=256 + 8), f(MULTIPLY, 1, into=3)],
    "radial, rank 4, 8 sets": [
        f(NUFFT, 0, 2, axis=3, flag=256 + 8, into=5, out=5),
        f(MULTIPLY, 1, out=5, rank_a=5),
    ],
}


def load(path):
    lib = ctypes.CDLL(str(path))
    lib.rules_normal.restype = lib.rules_start.restype = ctypes.c_int64
    return lib


OUT = (ctypes.c_int64 * 65536)()


def words(factors):
    flat = [len(factors), *(v for g in factors for v in g)]
    return (ctypes.c_int64 * len(flat))(*flat)


def normal(lib, factors):
    n = lib.rules_normal(words(factors), OUT)
    assert n > 0, factors
    return read(OUT[:n])


def read(w):
    """The answer with made weights spelled out, so that the order they were
    made in does not matter."""
    it = iter(w)
    made = {}

    def name(i):
        return made.get(i, i)

    for i in range(next(it)):
        recipe, a, b, s = (next(it) for _ in range(4))
        made[1000 + i] = (recipe, name(a), name(b), s)

    def product():
        out = []
        for _ in range(next(it)):
            kind, adj, a, b, axis, flag = (next(it) for _ in range(6))
            if kind == SUM:
                out.append((kind, adj, [product() for _ in range(a)]))
            else:
                out.append((kind, adj, name(a), name(b), axis, flag))
        return out

    return product()


def drawn(rng):
    """A random product of factors that fit each other."""
    rank, out = 5, []
    for _ in range(rng.randint(1, 7)):
        kind = rng.choice([MULTIPLY, MULTIPLY, FFT, MIX, NUFFT, "coils"])
        weight = rng.randint(0, 3)
        if kind == "coils":
            if rank == 3:
                continue
            rank -= 1
            out.append(f(MULTIPLY, 10 * rank, into=rank, out=rank + 1, rank_a=rank + 1))
        elif kind == FFT:
            out.append(
                f(
                    FFT,
                    axis=rng.randint(1, 3),
                    flag=rng.randint(0, 1),
                    into=rank,
                    out=rank,
                )
            )
        elif kind == MIX:
            out.append(
                f(MIX, 100, axis=rng.randint(0, 1), into=rank, out=rank, rank_a=2)
            )
        elif kind == NUFFT:
            flag = 256 + rng.choice([0, 4, 8])
            b = rng.choice([-1, 200])
            if rank > 3:
                out.append(f(NUFFT, 300, b, axis=3, flag=flag, into=rank, out=rank))
        else:
            r = rng.randint(2, 3)
            out.append(f(MULTIPLY, 20 + r * 5 + weight, into=rank, out=rank, rank_a=r))
        # Some with their adjoint next to them, so that rules meet inside.
        if out and rng.random() < 0.2 and out[-1][6] == out[-1][7]:
            g = out[-1]
            out.insert(-1, (g[0], 1, *g[2:]))
    return out or [f(FFT, axis=3)]


def once(path):
    t = time.perf_counter()
    lib = load(path)
    a = time.perf_counter()
    lib.rules_start()
    b = time.perf_counter()
    normal(lib, CASES["Cartesian"])
    c = time.perf_counter()
    print(1e3 * (a - t), 1e3 * (b - a), 1e3 * (c - b))


def main():
    folder = pathlib.Path(
        sys.argv[1] if len(sys.argv) > 1 else HERE / "../../build/rewriter"
    )
    paths = {k: folder / f"rewrite_{k}.so" for k in ("plain", "mlir")}
    libs = {k: load(p) for k, p in paths.items()}
    rng = random.Random(0)
    count = 20000
    for i in range(count):
        case = drawn(rng)
        got = [normal(lib, case) for lib in libs.values()]
        assert got[0] == got[1], (i, case, got)
    print(f"{count} random products: the same answers")
    for kind, path in paths.items():
        rows = [
            [
                float(v)
                for v in subprocess.run(
                    [sys.executable, __file__, "--once", path],
                    capture_output=True, text=True, check=True,
                ).stdout.split()
            ]
            for _ in range(15)
        ]  # fmt: skip
        load_, start, first = (statistics.median(c) for c in zip(*rows, strict=True))
        print(
            f"{kind}: load {load_:.2f} ms, start {start:.2f}, first {first:.3f}"
        )
    for name, case in CASES.items():
        given, row = words(case), []
        for lib in libs.values():
            times = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(500):
                    lib.rules_normal(given, OUT)
                times.append((time.perf_counter() - t) / 500 * 1e6)
            row.append(min(times))
        print(f"{name}: plain {row[0]:.1f} us, mlir {row[1]:.1f} us")


if __name__ == "__main__":
    once(sys.argv[2]) if sys.argv[1:2] == ["--once"] else main()
