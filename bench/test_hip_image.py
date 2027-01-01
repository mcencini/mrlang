"""Cross-build without ROCm. Only substitute workgroup and lane IDs on the host."""

import ctypes as ct
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bench.hip_image import build, limits, metadata


def test_partial_note():
    info = metadata(".name: point_kernel\n.vgpr_count: 7\n.wavefront_size: 32\n")
    assert info["sgpr_count"] is None
    row = dict(
        sha256="offline", threads=128, metadata=info, device=dict(max_threads=64)
    )
    checks = limits(row)
    assert checks["exceeded"] == ["threads"]
    assert "vgpr" in checks["unknown"]
    with pytest.raises(ValueError):
        metadata(".name: other_kernel\n")
    with pytest.raises(ValueError):
        metadata(".name: point_kernel\n.vgpr_count: 1\n.vgpr_count: 2\n")


@pytest.mark.parametrize(
    "chip,n,threads", [("gfx90a", 527, 256), ("gfx1100", 1025, 128)]
)
def test_device_object(tmp_path, chip, n, threads):
    tools = ("llc-18", "ld.lld-18", "clang-18", "mlir-translate-18", "llvm-readobj-18")
    if (
        not all(map(shutil.which, tools))
        or not Path(os.environ.get("MRLANG_OPT", "build/compiler/mrlang-opt")).is_file()
    ):
        pytest.skip("needs LLVM 18 including AMDGPU, LLD and mrlang-opt")
    directory = tmp_path / chip
    report = build(directory, chip, n, threads)
    info = report["metadata"]
    assert info["kernarg_segment_size"] == 3 * 5 * 8
    assert info["max_flat_workgroup_size"] == threads
    assert info["wavefront_size"] == (64 if chip == "gfx90a" else 32)
    assert info["vgpr_count"] > 0 and info["sgpr_count"] > 0
    ir = (directory / "point.ll").read_text()
    ir = ir.replace(
        "define amdgpu_kernel void @point_kernel(",
        "define void @point_kernel(i32 %block, i32 %lane, ",
    )
    for name, value in (("workgroup", "block"), ("workitem", "lane")):
        call = f"call i32 @llvm.amdgcn.{name}.id.x()"
        assert ir.count(call) == 1
        ir = ir.replace(call, f"add i32 %{value}, 0")
    # Range annotations belong to the intrinsics, not integer additions.
    import re

    ir = re.sub(r", !range ![0-9]+", "", ir)
    so = tmp_path / "host.so"
    subprocess.run(
        [
            "clang-18",
            "-Wno-override-module",
            "-shared",
            "-fPIC",
            "-x",
            "ir",
            "-",
            "-o",
            so,
        ],
        input=ir,
        text=True,
        check=True,
    )
    fn = ct.CDLL(str(so)).point_kernel
    fn.restype = None
    rng = np.random.default_rng(42)
    x, w = (rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))).astype(
        "complex64"
    )
    want = x.astype("complex128") * w.astype("complex128")
    total = ((n + threads - 1) // threads) * threads
    out = np.full(total + 2, complex(7, -3), dtype="complex64")
    args = []
    for a in (x, w, out[1 : 1 + n]):
        p = ct.c_void_p(a.ctypes.data)
        args.extend([p, p, ct.c_int64(0), ct.c_int64(n), ct.c_int64(1)])
    for i in range(total):
        fn(*divmod(i, threads), *args)
    assert np.all(out[n + 1 :] == 7 - 3j) and out[0] == 7 - 3j
    np.testing.assert_allclose(out[1 : n + 1], want, rtol=2e-6, atol=2e-7)
