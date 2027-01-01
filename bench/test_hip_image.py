"""Cross-build without ROCm. Only substitute workgroup and lane IDs on the host."""

import ctypes as ct
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bench.hip_image import build, calibration, fingerprint, limits, load, metadata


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
    "chip,n,threads,normal",
    [
        ("gfx90a", 527, 256, False),
        ("gfx1100", 1025, 128, False),
        ("gfx90a", 527, 128, True),
    ],
)
def test_device_object(tmp_path, chip, n, threads, normal):
    tools = ("llc-18", "ld.lld-18", "clang-18", "mlir-translate-18", "llvm-readobj-18")
    if (
        not all(map(shutil.which, tools))
        or not Path(os.environ.get("MRLANG_OPT", "build/compiler/mrlang-opt")).is_file()
    ):
        pytest.skip("needs LLVM 18 including AMDGPU, LLD and mrlang-opt")
    directory = tmp_path / chip
    report = build(directory, chip, n, threads, normal=normal)
    portable = tmp_path / "device"
    portable.mkdir()
    for artifact in ("image.json", "point.hsaco"):
        shutil.copy(directory / artifact, portable)
    assert load(portable) == (report, (directory / "point.hsaco").read_bytes())
    # No MRLang package or compiler on this machine. Exercise the CLI up
    # to the hardware boundary. A replay must not alter the evidence.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import sys
sys.path.insert(0,sys.argv.pop(1))
from bench import hip_image as hip
assert 'mrlang' not in sys.modules
def submit(data, row):
    assert isinstance(data,bytes) and len(data)==row['bytes']
hip.run=submit
hip.main()
""",
            str(Path(__file__).resolve().parents[1]),
            str(portable),
            "--replay",
        ],
        check=True,
    )
    assert {f.name for f in portable.iterdir()} == {"image.json", "point.hsaco"}
    manifest = portable / "image.json"
    manifest.write_text(json.dumps(dict(report, n=n + 1)))
    with pytest.raises(ValueError, match="metadata"):
        load(portable)
    bad = dict(report, threads=True)
    del bad["id"]
    bad["id"] = fingerprint(bad)
    manifest.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="static"):
        load(portable)
    manifest.write_text(json.dumps(report))
    (portable / "point.hsaco").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="wrong HIP"):
        load(portable)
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
    if normal:
        want = x.astype("complex128") * np.abs(w.astype("complex128")) ** 2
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


def test_no_shared_evidence_without_a_device():
    props = dict(uuid=None, architecture="gfx90a", driver=1, runtime=2, torch="fixture")
    row = dict(
        device=props, tools=["LLVM"], flags=["-O3"], id="image", warm_ns=[12, 13]
    )
    assert calibration(row) is None
    props["uuid"] = "device"
    key = calibration(row)
    assert key[1] == "hip"
    assert key != calibration(dict(row, warm_ns=[13, 12]))
    assert key != calibration(dict(row, device=dict(props, driver=2)))
    assert key != calibration(dict(row, id="other"))


@pytest.mark.parametrize("normal", [False, True])
def test_replay_with_mock_hip_runtime(monkeypatch, normal):
    """Check binary transfer, launch ABI and cleanup without a physical GPU."""
    from types import SimpleNamespace

    import torch

    from bench import hip_image as hip

    n, threads = 71, 64
    image = b"\x7fELF\0binary"
    props = SimpleNamespace(
        name="fixture", gcnArchName="gfx90a:xnack-", warp_size=64, uuid="fixture"
    )
    row = dict(
        chip="gfx90a",
        normal=normal,
        n=n,
        threads=threads,
        sha256="fake",
        id="image",
        tools=["LLVM"],
        flags=["-O3"],
        metadata=metadata(".name: point_kernel\n.wavefront_size: 64\n"),
    )
    calls = []

    def upload(module, data):
        assert ct.string_at(data, len(image)) == image
        calls.append("load")
        return 0

    def submit(fn, groups, gy, gz, t, ty, tz, shared, stream, args, extra):
        assert (groups, gy, gz, t, ty, tz, shared) == (2, 1, 1, 64, 1, 1, 0)
        assert stream.value == 9
        arrays = []
        for i in range(0, 15, 5):
            p, q, offset, length, stride = (
                ct.c_int64.from_address(args[j]).value for j in range(i, i + 5)
            )
            assert p == q and (offset, length, stride) == (0, n, 1)
            raw = (ct.c_float * (2 * n)).from_address(p)
            arrays.append(np.ctypeslib.as_array(raw).view(np.complex64))
        a, b, out = arrays
        out[:] = a * b
        if normal:
            out[:] *= b.conj()
        calls.append("launch")
        return 0

    fake = SimpleNamespace(
        hipModuleLoadData=upload,
        hipModuleLaunchKernel=submit,
        hipModuleUnload=lambda *_: calls.append("unload") or 0,
        hipModuleGetFunction=lambda *_: 0,
        hipDriverGetVersion=lambda *_: 0,
        hipRuntimeGetVersion=lambda *_: 0,
    )
    monkeypatch.setattr(hip.ct, "CDLL", lambda _: fake)
    monkeypatch.setattr(torch.version, "hip", "fixture")
    full = torch.full
    monkeypatch.setattr(
        torch, "full", lambda s, v, *, device, dtype: full(s, v, dtype=dtype)
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x.clone())
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda _: props,
        set_device=lambda _: None,
        current_stream=lambda: SimpleNamespace(cuda_stream=9),
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 3 * n * 8,
        max_memory_reserved=lambda: 4 * n * 8,
    )
    monkeypatch.setattr(torch, "cuda", cuda)
    hip.run(image, row)
    assert calls == ["load"] + ["launch"] * 10 + ["unload"]
    assert row["relative_l2"] < 2e-6 and len(row["warm_ns"]) == 9
    assert row["key"][1] == "hip"
    fake.hipModuleLaunchKernel = lambda *_: 1
    with pytest.raises(RuntimeError, match="HIP error"):
        hip.run(image, row)
    assert calls[-2:] == ["load", "unload"]
