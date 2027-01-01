"""Offline sampling obligations (#173). Run with z3-solver and nvcc, no driver.

The ABI supplies valid dense allocations, sorted sample indices, and three
positive grid lengths whose product fits the point kernels' signed int. The
periodic kernel window must fit in each extent and start within one wrap.
The CUDA stream orders successful enqueues, and each callback enqueues all its
work on the supplied stream. Check the sample-pass indexing and issue order
under those premises and the actual marking kernels' PTX memory instructions.
This does not prove the sort, floating-point coordinates or driver semantics.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import z3

CUDA = Path(__file__).resolve().parents[2] / "runtime/cuda"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def prove(label, assumptions, claim, broken):
    """The negated claim is impossible. A nearby off-by-one must be found."""
    solver = z3.Solver()
    solver.set(timeout=5000)
    solver.add(*assumptions)
    require(solver.check(z3.Not(claim)) == z3.unsat, label)
    require(solver.check(z3.Not(broken)) == z3.sat, f"{label} control")


def bounds():
    # Flattening one axis. Apply first to (coil, basis), then to the
    # resulting index and grid volume. Also covers (coil, sample),
    # (basis, part) and (z, y, touched word). Packed views bound the product.
    i, n, j, m = z3.Ints("i n j m")
    prove(
        "packed slice",
        [0 <= i, i < n, 0 <= j, j < m, n * m <= 2**63 - 1],
        z3.And(0 <= i * m, i * m + j < n * m, i * m + j < (i + 1) * m),
        i * m + j + 1 < n * m,
    )
    # count = parts * each from the divisibility guard. Model the quotient
    # by its defining interval, since each is strictly positive.
    part, each = z3.Ints("part each")
    prove(
        "basis read",
        [each > 0, 0 <= j, j < n * each, part * each <= j, j < (part + 1) * each],
        z3.And(0 <= part, part < n),
        part + 1 < n,
    )
    # n is the fastest axis. k_touch marks four neighbours per bit.
    first, width = z3.Ints("first width")
    at = z3.If(first + i < n, first + i, first + i - n)
    word = (at / 4) / 32
    prove(
        "periodic mark",
        [
            0 <= first,
            first < n,
            0 <= i,
            i < width,
            width <= n,
            width <= 8,
            n <= 2**31 - 128,
        ],
        z3.And(0 <= at, at < n, 0 <= word, word < (n + 127) / 128),
        word < n / 128,
    )
    # Positions relative to the first gather of a coil. With no add, a
    # clear precedes each spread. All readers precede scratch reuse.
    left, right, add = z3.Ints("left right add")
    step = 2 - add
    spread = left + step * j + (1 - add)
    reuse = left + step * right
    prove(
        "one coil scratch",
        [0 <= i, i < left, 0 <= j, j < right, 0 <= add, add <= 1],
        z3.And(i < spread, spread < reuse, z3.Implies(add == 0, i < spread - 1)),
        spread < reuse - 1,
    )


def source():
    def ordered(path, *patterns):
        text = re.sub(r"\s+", "", (CUDA / path).read_text())
        for pattern in patterns:
            _, found, text = text.partition(re.sub(r"\s+", "", pattern))
            require(found, f"{path}: {pattern}")

    ordered(
        "lines/sample_pass.cuh",
        "s.count % rows.n[1]",
        "auto stream_ = stream();",
        "for (int64_t c = 0; c < from.n[0]; ++c)",
        "gather && spread ? (cplx*)s->between : "
        "(gather ? to.data : from.data) + c * s->count",
        "for (int64_t b = 0; b < first.count(); ++b)",
        "from.data + (c * first.count() + b) * volume",
        "s->gather(s->self, first.weight(), first.row(b), "
        "first.each(s->count), grid, samples,"
        "(b > 0) || (!spread && add), stream_)",
        "for (int64_t b = 0; b < last.count(); ++b)",
        "to.data + (c * last.count() + b) * volume",
        "!add && (cudaSuccess != cudaMemsetAsync(grid, 0, "
        "volume * sizeof(cplx), stream_))",
        "s->spread(s->self, last.weight(), last.row(b), "
        "last.each(s->count), samples, grid, stream_)",
    )
    ordered(
        "nufft_sense.cu",
        "cudaMemsetAsync(touched, 0, bytes, s)",
        "mrlang_points::touch(points(p, at), touched, s)",
    )
    ordered(
        "nufft_points.cuh",
        "read(p.row + (unsigned)j / (unsigned)p.each)",
        "row = (p.fine[0] + 127) / 128",
        "units[count++] = at / 4",
        "bits + (iz * p.fine[1] + iy) * row",
        "atomicOr(line + units[x] / 32, bit)",
        "k_touch<w()><<<(unsigned)((p.count + kThreads - 1) "
        "/ kThreads), kThreads, 0, s>>>",
    )


def check_ptx(text):
    bodies = re.findall(r"\.entry [^\n]*k_touchILi(\d+)E(.*?)\n}", text, re.S)
    require(sorted(int(w) for w, _ in bodies) == list(range(2, 9)), "mark widths")
    for width, body in bodies:
        # Only the sorted index and three coordinate loads may read global
        # storage. In particular no ordinary load may race with an atomic OR.
        accesses = re.findall(r"\b(?:ld|st|atom|red|call)\.[\w.]+", body)
        global_ops = [
            op for op in accesses if ".local." not in op and ".param." not in op
        ]
        ors = {"atom.global.or.b32", "red.global.or.b32"}
        reads = sorted(op for op in global_ops if op not in ors)
        expected = ["ld.global.nc.f32"] * 3 + ["ld.global.nc.s32"]
        require(reads == expected and ors.intersection(global_ops), f"mark {width}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    source()
    bounds()
    with tempfile.TemporaryDirectory() as folder:
        probe = Path(folder) / "probe.cu"
        probe.write_text(
            '#include "nufft_points.cuh"\n'
            "bool mark(mrlang_points::Points p, unsigned *out, cudaStream_t s) {"
            "return mrlang_points::touch(p, out, s); }\n"
        )
        output = probe.with_suffix(".ptx")
        subprocess.run(
            [
                args.nvcc,
                "-std=c++17",
                "-arch=sm_80",
                "-ptx",
                f"-I{CUDA}",
                probe,
                "-o",
                output,
            ],
            check=True,
        )
        text = output.read_text()
    check_ptx(text)
    try:
        check_ptx(
            text.replace("atom.global.or.b32", "ld.global.u32").replace(
                "red.global.or.b32", "ld.global.u32"
            )
        )
    except ValueError:
        print("checked slices, basis, masks, scratch reuse and seven atomic kernels")
        return
    raise ValueError("non-atomic mutation accepted")


if __name__ == "__main__":
    main()
