"""Small executable CPU search over compiler decisions for a fixed product."""

import ctypes
import functools
import shutil
import subprocess
import sys

import pytest
import test_vector_certificate as vector
import torch
from mrlang import _runtime

from bench.schedule_search import search

CLANG = shutil.which("clang-18") or shutil.which("clang")


def test_product_choices(tmp_path):
    if (
        sys.platform != "linux"
        or not CLANG
        or not vector.parallel.OPT.is_file()
        or not vector.TRANSLATE
        or not vector.LLVM_OPT
        or not _runtime._file("runtime", "cpu").is_file()
    ):
        pytest.skip("needs CPU runtime and LLVM 18")
    _runtime.runtime("cpu")
    rows, cols = 5, 67
    ir, _ = vector.translate(vector.product("bf16", rows, cols))
    g = torch.Generator().manual_seed(974)
    w = torch.randn(rows, cols, 2, generator=g).bfloat16()
    x = torch.randn(rows, cols, generator=g, dtype=torch.complex64)
    expected = torch.view_as_complex(w.double()) * x.cdouble()
    axes = {"lanes": (1, 2, 4), "unroll": (1, 2, 4)}

    @functools.cache
    def build(lanes, unroll):
        module = tmp_path / f"product-{lanes}-{unroll}.so"
        lowered = subprocess.run(
            [
                vector.LLVM_OPT,
                "-S",
                "-passes=default<O3>",
                "-verify-each",
                f"-force-vector-width={lanes}",
                "-force-vector-interleave=1",
                "-enable-interleaved-mem-accesses",
                f"-unroll-count={unroll}",
                "-",
            ],
            input=ir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        subprocess.run(
            [
                CLANG,
                "-shared",
                "-fPIC",
                "-O3",
                "-Xclang",
                "-disable-llvm-passes",
                "-march=native",
                "-x",
                "ir",
                "-",
                "-o",
                str(module),
            ],
            input=lowered.replace("@__kmpc_", "@mrlang_kmpc_"),
            text=True,
            capture_output=True,
            check=True,
        )
        fn = ctypes.CDLL(str(module)).product
        fn.restype = None
        fn.argtypes = sum(
            ([ctypes.c_void_p] * 2 + [ctypes.c_int64] * (2 * r + 1) for r in (3, 2, 2)),
            [],
        )
        y = torch.full_like(x, complex(float("nan"), float("nan")))
        fn(
            *(
                v
                for t in (w, x, y)
                for v in (t.data_ptr(), t.data_ptr(), 0, *t.shape, *t.stride())
            )
        )
        torch.testing.assert_close(y.cdouble(), expected, rtol=3e-7, atol=2e-7)
        return module.read_bytes()

    def key(s):
        return build(**s) if "unroll" in s else tuple(s.items())

    def cost(s):
        return len(build(**s)) if "unroll" in s else s["lanes"]

    all_plans = search(axes, cost, legal=lambda s: True, canonical=key)
    assert build.cache_info().misses == 9
    assert len(all_plans) == len(
        {build(a, b) for a in axes["lanes"] for b in axes["unroll"]}
    )
    cap = cost(all_plans[0])

    def bounded(limit):
        return search(
            axes,
            cost,
            legal=lambda s: "unroll" not in s or cost(s) <= limit,
            canonical=key,
            width=2,
            cliffs={"lanes": [2]},
        )

    assert not bounded(cap - 1)
    # A narrow beam may lose all feasible candidates at the package cliff.
    winners = bounded(cap)
    assert all(cost(s) == cap for s in winners)
    assert bounded(max(map(cost, all_plans)))
    print(
        "unique binaries, minimum bytes, retained at minimum",
        len(all_plans),
        cap,
        len(winners),
    )
