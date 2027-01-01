"""Cross-build the production packed map and block reduction for #173.04.

python -m verification.diagnostics.check_device_numerics [--nvcc nvcc] [--device]
With --device compare CUDA output against independent dyadic host references.
"""

import argparse
import ctypes
import math
import subprocess
import tempfile
from pathlib import Path

from compiler.test import test_packed_map_numerics as oracle

KERNEL = r"""
#include "lines.cuh"
namespace mrlang_lines {
/* codec */
}
using namespace mrlang_lines;

__global__ void audit(const cplx *input, unsigned *word, cplx *decoded,
                      int n, double *parts, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0;
    if (i < n) {
        word[i] = packed(input[i]);
        decoded[i] = unpacked(word[i]);
        sum = input[i].x;
    }
    __shared__ double room[256];
    Last last;
    last.p = input;
    last.parts = parts;
    last.count = count;
    last.total(sum, room, blockIdx.x, threadIdx.x, blockDim.x);
}

extern "C" __attribute__((visibility("default")))
int run(const cplx *input, unsigned *word, cplx *decoded, int n,
                   double *parts, unsigned count, cudaStream_t stream) {
    audit<<<(n + 255) / 256, 256, 0, stream>>>(input, word, decoded, n, parts, count);
    return int(cudaGetLastError());
}
"""


def pairs():
    # All admitted exponents plus adjacent excluded bins, alternating sign,
    # halfway points and adjacent floats. Include the extreme finite inputs.
    yield 0.0, -0.0
    yield oracle.from_bits(1), -oracle.from_bits(0x7F7FFFFF)
    for e in range(23, 252):
        for mantissa in (0, 0xFFF, 0x1000, 0x1001, 0x7FF000, 0x7FFFFF):
            major = oracle.from_bits((e << 23) | mantissa)
            for x, y in ((major, major / 2048), (major, major), (major, 0)):
                yield x, y
                yield -x, y
                yield y, -x
                yield -y, -x


def compare(run, inputs, count):
    import torch

    data = torch.tensor(inputs, dtype=torch.float32, device="cuda")
    n = len(data)
    words = torch.full((n,), -1, dtype=torch.int32, device="cuda")
    decoded = torch.full_like(data, math.nan)
    parts = torch.zeros(count, dtype=torch.float64, device="cuda")
    status = run(
        data.data_ptr(),
        words.data_ptr(),
        decoded.data_ptr(),
        n,
        parts.data_ptr(),
        count,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"CUDA launch failed with code {status}")

    check(inputs, words.cpu().tolist(), decoded.cpu().tolist(), parts.tolist())


def check(inputs, words, decoded, parts):
    count = len(parts)
    expected = [[] for _ in range(count)]
    for i, ((x, y), word, out) in enumerate(zip(inputs, words, decoded, strict=True)):
        if (word & 0xFFFFFFFF, tuple(out)) != oracle.reference(x, y):
            raise ArithmeticError(f"codec mismatch at {i}: {x}, {y}")
        expected[i // 256 % count].append(x)
    for total, terms in zip(parts, expected, strict=True):
        # Eight binary tree levels, one atomic addition per block in
        # arbitrary order, and two units for the rounded host references.
        k = 8 + math.ceil(len(terms) / 256) + 2
        ku = k * 2.0**-53
        limit = ku / (1 - ku) * math.fsum(map(abs, terms))
        if not abs(total - math.fsum(terms)) <= limit:
            raise ArithmeticError("block sum violates FP64 forward error bound")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    inputs = list(pairs())
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "numbers.cu"
        lib = source.with_suffix(".so")
        # Only the two production codec functions. Including columns.cuh
        # instantiates unrelated kernels with their own host dependencies.
        header = oracle.HEADER.read_text()
        actual = "\n".join(
            oracle.body(header, signature)
            for signature in (
                "MRLANG_DEVICE uint32_t packed(cplx v)",
                "MRLANG_DEVICE cplx unpacked(uint32_t w)",
            )
        )
        source.write_text(KERNEL.replace("/* codec */", actual))
        subprocess.run(
            [
                args.nvcc,
                "-std=c++17",
                "-arch=sm_80",
                "-shared",
                "-Xcompiler=-fPIC",
                f"-I{oracle.HEADER.parent}",
                source,
                "-o",
                lib,
            ],
            check=True,
        )
        run = ctypes.CDLL(str(lib)).run
        ptr = ctypes.c_void_p
        run.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr, ctypes.c_uint, ptr]
        run.restype = ctypes.c_int
        print(f"Compiled and loaded SM80 probe for {len(inputs)} finite pairs")
        if args.device:
            for n in (255, 256, 257, len(inputs)):
                for count in (1, 3, 17):
                    compare(run, inputs[:n], count)
            # Exercise partial cancellation without the largest excluded bin
            # dominating the absolute error allowance for the entire reduction.
            for scale in (2.0**18, 2.0**60):
                values = [(x, 0.0) for x in (scale, 1.0, -scale, 0.25)] * 1025
                compare(run, values, 1)
            print("Packed words, decoded values and FP64 reduction bounds passed")


if __name__ == "__main__":
    main()
