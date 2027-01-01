"""Offline obligations for the summed transpose in generated column passes.

Run with Python and nvcc, without a driver. The fixed launch and affine index
expressions below are source premises. The PTX check independently requires
the shared and reduction access phases to be separated on every control-flow
path. This is a scoped correspondence check, not a proof of CUDA lowering,
the caller's buffer sizes/strides, or uniform participation of foreign code.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

LINES = Path(__file__).resolve().parents[2] / "runtime/cuda/lines"
SOURCE = """
#include "lines.cuh"
#include "turned.cuh"
using namespace mrlang_lines;
bool witness(const cplx *in, const int64_t *from, cplx *out, const int64_t *to,
             const int64_t *shape, cudaStream_t stream, Last last) {
  return mrlang_turned::turned(in, from, out, to, shape, stream,
                               mrlang_turned::Same{}, Summed{out, last});
}
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tile(text):
    """Match the loop pair before enumerating all edge extents and lane owners."""
    compact = re.sub(r"\s+", "", re.sub("//[^\n]*", "", text))
    patterns = (
        "constexpr int SQUARE = 32, THREADS = 256;",
        "__shared__ U square[SQUARE * (SQUARE + 1)];",
        "turned_kernel<T, U, As, Into><<<grid, THREADS, 0, stream>>>"
        "(in, out, t, as, onto);",
        """
        for (int k = threadIdx.x; k < SQUARE * SQUARE; k += blockDim.x) {
          const int i = k % SQUARE, j = k / SQUARE;
          if (a0 + i < t.na && b0 + j < t.nb)
            square[j * (SQUARE + 1) + i] = as(in[j * t.b + i]);
        }
        __syncthreads();
        double sum = 0;
        for (int k = threadIdx.x; k < SQUARE * SQUARE; k += blockDim.x) {
          const int i = k / SQUARE, j = k % SQUARE;
          if (a0 + i >= t.na || b0 + j >= t.nb)
            continue;
          if constexpr (Into::SUMS)
            sum += onto.store(out + i * t.a + j, square[j * (SQUARE + 1) + i]);
          else
            onto.store(out + i * t.a + j, square[j * (SQUARE + 1) + i]);
        }
        """,
    )
    for pattern in patterns:
        require(compact.count("".join(pattern.split())) == 1, "unrecognized tile")
    lanes = [k for tid in range(256) for k in range(tid, 1024, 256)]
    for width in range(1, 33):
        for height in range(1, 33):
            writes, output = {}, set()
            for k in lanes:
                j, i = divmod(k, 32)
                if i < width and j < height:
                    slot = j * 33 + i
                    require(slot < 1056 and slot not in writes, "shared write")
                    writes[slot] = (i, j)
            for k in lanes:
                i, j = divmod(k, 32)
                if i < width and j < height:
                    require(writes.pop(j * 33 + i, None) == (i, j), "shared read")
                    output.add((i, j))
            require(not writes and len(output) == width * height, "coverage")


def reduction(source):
    """For a non-null input and positive count, only lane zero can commit.
    All lanes participate in each barrier. No partner is an active writer.
    """
    contract = """
        if (nullptr == p) return;
        MRLANG_SYNC();
        room[tid] = sum;
        for (unsigned n = nthreads; n > 1; n = (n + 1) / 2) {
            MRLANG_SYNC();
            if (tid < n / 2)
                room[tid] += room[tid + (n + 1) / 2];
        }
        if (0 != tid) return;
        #ifdef __CUDA_ARCH__
        atomicAdd(parts + block % count, room[0]);
    """
    require("".join(contract.split()) in "".join(source.split()), "unknown reduction")
    room = [{tid} for tid in range(256)]
    while len(room) > 1:
        n = len(room)
        half = (n + 1) // 2
        for tid in range(n // 2):
            require(tid + half >= n // 2, "simultaneous partner write")
            require(room[tid].isdisjoint(room[tid + half]), "duplicate contribution")
            room[tid].update(room[tid + half])
        room = room[:half]
    require(room[0] == set(range(256)), "lost contribution")


def program(text):
    require(
        text.count(".entry ") == 1 and "turned_kernel" in text, "unexpected kernels"
    )
    body = text.split(".entry ")[1].split("{", 1)[1]
    require(re.search(r"\.shared\s+\.align 8 .b8 \S+\[8448\]", body), "tile layout")
    code, labels = [], {}
    for raw in body.splitlines():
        line = raw.split("//")[0].strip()
        if line.endswith(":"):
            labels[line[:-1]] = len(code)
        elif line.endswith(";") and not line.startswith("."):
            code.append(line[:-1])
    edges = {}
    for i, line in enumerate(code):
        match = re.fullmatch(r"(@!?%p\d+\s+)?bra(?:\.uni)?\s+(\S+)", line)
        if match:
            edges[i] = [labels[match[2]]] + ([i + 1] if match[1] else [])
        elif line == "ret":
            edges[i] = []
        else:
            require(
                not re.search(r"\b(ret|exit|trap|bra|brx|call)\b", line),
                "control transfer",
            )
            edges[i] = [i + 1]
    return code, edges


def check(text):
    code, edges = program(text)

    def reached(start, blocked=None):
        seen, pending = set(), [start]
        while pending:
            i = pending.pop()
            if i != blocked and i not in seen:
                seen.add(i)
                pending.extend(edges[i])
        return seen

    def locations(op, count):
        found = [i for i, line in enumerate(code) if line.startswith(op)]
        require(len(found) == count, f"expected {count} {op}")
        return found

    require(len(reached(0)) == len(code), "unreachable code")
    exchange, reuse, reduce = locations("bar.sync", 3)
    for i in (exchange, reuse, reduce):
        require(code[i].split() == ["bar.sync", "0"], "conditional or partial barrier")
    (write,) = locations("st.shared.v2.", 1)
    (read,) = locations("ld.shared.v2.", 1)
    initial, update = locations("st.shared.f64", 2)
    lhs, rhs, final = locations("ld.shared.f64", 3)
    (atomic,) = locations("atom.global.add.f64", 1)
    (store,) = locations("st.global.", 1)
    (end,) = locations("ret", 1)
    require(write < exchange < read < store < reuse < initial < reduce, "phase order")
    require(lhs < rhs < update < final < atomic, "reduction order")
    require(
        not reached(0, exchange).intersection({read, store, end}), "exchange bypass"
    )
    require(initial not in reached(0, reuse), "early shared reuse")
    require(not reached(0, reduce).intersection({lhs, rhs, update}), "first reduction")
    require(lhs in reached(update), "missing reduction loop")
    require(not reached(update, reduce).intersection({lhs, rhs}), "round bypass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    source = (LINES / "turned.cuh").read_text()
    tile(source)
    tree = (LINES / "lines.cuh").read_text()
    reduction(tree)
    with tempfile.TemporaryDirectory() as work:
        witness = Path(work) / "witness.cu"
        witness.write_text(SOURCE)
        result = witness.with_suffix(".ptx")
        subprocess.run(
            [
                args.nvcc,
                "-std=c++17",
                "-arch=sm_80",
                f"-I{LINES}",
                "-ptx",
                witness,
                "-o",
                result,
            ],
            check=True,
        )
        ptx = result.read_text()
    check(ptx)
    # Mutation controls include a control-flow bypass with all barriers still present.
    label = "$SKIP_EXCHANGE"
    bypass = re.sub(
        r"bar.sync\s+0;", lambda m: f"@%p1 bra {label};\n{m[0]}\n{label}:", ptx, count=1
    )
    for probe, bad in [
        (tile, source.replace("k += blockDim.x", "k += 1")),
        (reduction, tree.replace("tid < n / 2", "tid <= n / 2")),
        (check, bypass),
        (check, ptx.replace("atom.global.add.f64", "st.global.f64")),
        (check, ptx.replace("bar.sync", "bar.arrive")),
    ]:
        try:
            probe(bad)
        except ValueError:
            continue
        raise AssertionError("mutation accepted")
    print("1024 tile extents, summed transpose PTX and 5 mutation controls passed")


if __name__ == "__main__":
    main()
