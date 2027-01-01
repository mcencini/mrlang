"""Plan observations on CPU, with an optional offline CUDA toolkit check."""

import json
import shutil
import subprocess

import pytest

from bench import schedule_kernel_records as records
from bench.schedule_trace import decision

DUMP = """Fatbin elf code:
arch = sm_86
Resource usage:
 Function a:
  REG:8 STACK:0 SHARED:32 LOCAL:0
 Function b:
  REG:16 STACK:64 SHARED:0
 Function c:
  REG:8 LOCAL:64
"""


def test_only_this_device_and_exact_build(monkeypatch, tmp_path):
    pytest.importorskip("mrlang")
    library = tmp_path / "lib"
    library.write_bytes(b"fixture")

    def event(t, name, device=1):
        return dict(
            ts=t,
            name=name,
            cat="kernel",
            args={
                "device": device,
                "grid": [2, 3, 1],
                "block": [32, 4, 1],
                "shared memory": 160,
                "registers per thread": 8,
            },
        )

    events = [
        event(5, "absent"),
        event(0, "a", 0),
        event(2, "a"),
        event(1, "a"),
        event(3, "b"),
        event(4, "c"),
        {"cat": "cpu_op"},
    ]
    rows = list(records._launches(events, 1))
    assert [r["kernel"] for r in rows] == ["a", "a", "b", "c", "absent"]
    monkeypatch.setattr(
        records, "_run", lambda *a, **k: DUMP if a[0] == "cuobjdump" else k["data"]
    )
    observed = records.annotated(rows, library, "sm_86")
    first = observed[0]
    assert first["blocks"] == 6 and first["threads"] == 128
    assert (
        first["shared_bytes"] == 160 and first["compiled"]["static_shared_bytes"] == 32
    )
    assert [r["stack_bytes"] for r in observed] == [0, 0, None, None, None]
    assert "disagree" in observed[2]["stack_unknown"]
    assert observed[3]["stack_unknown"] == "stack unreported"
    assert observed[4]["stack_unknown"] == "no matching symbol"
    assert all(
        r["stack_bytes"] is None for r in records.annotated(rows, library, "sm_89")
    )
    assert all("stack_bytes" not in r for r in rows)
    assert records.annotated(rows, None, "sm_86")[0]["stack_unknown"]
    assert records.annotated(rows, tmp_path / "missing", "sm_86")[0]["stack_unknown"]
    json.dumps(observed)


def test_duplicate_symbol_is_unknown_even_if_the_counts_agree():
    row = dict(kernel="a", registers_per_thread=8, stack_bytes=None)
    records._join([row], records._functions(DUMP + DUMP, "sm_86"), {})
    assert row["stack_bytes"] is None and "ambiguous" in row["stack_unknown"]


@pytest.mark.parametrize("ptx", [True, False, "mixed"])
def test_offline_toolkit(ptx, tmp_path):
    pytest.importorskip("mrlang")
    if not all(shutil.which(t) for t in ("cuobjdump", "fatbinary", "ptxas", "c++filt")):
        pytest.skip("optional offline CUDA tools")
    source = tmp_path / "probe.ptx"
    source.write_text(
        """// synthetic
.version 7.1
.target sm_86
.address_size 64
.visible .entry _Z4testPi(.param .u64 p) {
.reg .u64 %rd;
.reg .b32 %v;
ld.param.u64 %rd, [p];
mov.u32 %v, %tid.x;
st.global.u32 [%rd], %v;
ret;
}
"""
    )
    profile = "compute_86" if ptx else "sm_86"
    if not ptx:
        obj = tmp_path / "probe.cubin"
        subprocess.run(["ptxas", "-arch=sm_86", source, "-o", obj], check=True)
        source = obj
    extra = []
    if ptx == "mixed":
        obj = tmp_path / "other.cubin"
        other = tmp_path / "other.ptx"
        other.write_text(source.read_text().replace("sm_86", "sm_75"))
        subprocess.run(["ptxas", "-arch=sm_75", other, "-o", obj], check=True)
        extra.append(f"--image=profile=sm_75,file={obj}")
    lib = tmp_path / "probe.fatbin"
    subprocess.run(
        [
            "fatbinary",
            "--64",
            f"--create={lib}",
            f"--image=profile={profile},file={source}",
            *extra,
        ],
        check=True,
    )
    row = dict(kernel="test(int*)", registers_per_thread=None)
    (observed,) = records.annotated([row], lib, "sm_86")
    assert observed["stack_bytes"] == 0
    compiled = observed["compiled"]
    assert compiled["origin"] == (
        "offline PTX compilation" if ptx else "embedded cubin"
    )
    assert compiled["symbol"] == "_Z4testPi" and compiled["registers_per_thread"] > 0


def test_observer_runs_once_on_the_selected_plan_only(monkeypatch):
    torch = pytest.importorskip("torch")
    mr = pytest.importorskip("mrlang")
    from mrlang import _choices, _composed, _wisdom

    cpu = torch.device("cpu")
    if _composed._library(cpu) is None:
        pytest.skip("needs CPU lines")
    monkeypatch.setattr(_wisdom, "_ON", False)
    monkeypatch.setattr(_choices, "tries", lambda: False)
    x = torch.randn(16, 16, 16, dtype=torch.complex64)
    op = mr.Sense(torch.randn(4, *x.shape, dtype=x.dtype), mask=torch.rand(x.shape)).N
    ways = [
        c["name"]
        for c in _composed.told(op, cpu)["candidates"]
        if c["state"] == "eligible"
    ]
    assert len(ways) > 1 and _composed.PARTS in ways
    for name in ways:
        _composed.force(op, cpu, name)
        seen = []

        def check(device, way, name=name, seen=seen):
            assert device == cpu
            assert isinstance(way, _composed.Composed) == (name != _composed.PARTS)
            assert records.observe(x)(device, way) is None
            seen.append(way)
            return [{"stack_bytes": 64}]

        row = _composed.told(op, cpu, observe=check)
        row["candidates"].append(
            dict(name="excluded", state="refused", reason="over budget")
        )
        assert decision(row)["selected"] == name
        assert (
            len(seen) == 1 and row["selected"] == name and row["decision"] == "forced"
        )
        assert [c["name"] for c in row["candidates"] if c.get("kernels")] == [name]
        assert all("kernels" not in c for c in _composed.told(op, cpu)["candidates"])
    with pytest.raises(ValueError, match="complex64"):
        _composed.told(op, cpu, observe=records.observe(x.real))


def test_multi_library_attribution_drops_stale_evidence(monkeypatch, tmp_path):
    import hashlib

    pytest.importorskip("mrlang")
    one, two = tmp_path / "lib1", tmp_path / "lib2"
    one.write_bytes(b"first")
    two.write_bytes(b"second")

    def run(tool, *args, data=None):
        if tool == "c++filt":
            return data
        assert tool == "cuobjdump"
        return DUMP if args[-1] == one else DUMP.replace("Function a:", "Function x:")

    monkeypatch.setattr(records, "_run", run)
    launches = [dict(kernel=k, stack_bytes=999, compiled={"old": True}) for k in "abx"]
    a, b, x = records.annotated(launches, [one, two, one], "sm_86")
    assert a["compiled"]["library"] == "lib1"
    assert x["compiled"]["library_sha256"] == hashlib.sha256(b"second").hexdigest()
    assert b["stack_bytes"] is None and "ambiguous" in b["stack_unknown"]
    assert "compiled" not in b
    for files in (None, [one, tmp_path / "absent"]):
        missing = records.annotated(launches, files, "sm_86")[0]
        assert missing["stack_bytes"] is None and "compiled" not in missing
        assert missing["stack_unknown"]


def test_compiler_stamp_survives_stripping_and_packing(tmp_path, monkeypatch):
    import lzma

    pytest.importorskip("mrlang")
    from mrlang import _packed

    from tools import cuda_provenance as provenance

    cxx = shutil.which("g++")
    if not cxx or not shutil.which("strip"):
        pytest.skip("needs a C++ compiler and strip")
    nvcc = shutil.which("nvcc") or cxx
    archive = tmp_path / "libcudart_static.a"
    archive.write_bytes(b"version one")

    def describe(flags, variant="lines"):
        return provenance.description(nvcc, cxx, archive, flags, variant)

    flags = [
        "-O3",
        "-ccbin",
        cxx,
        "-I",
        str(tmp_path),
        "-gencode",
        "arch=compute_80,code=sm_80",
    ]
    info = describe(flags)
    assert str(tmp_path) not in json.dumps(info)
    assert describe([*flags, "--use_fast_math"]) != info
    assert describe(flags, "callbacks") != info
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", "-DMRLANG_TEST=1")
    assert describe(flags)["flags_sha256"] != info["flags_sha256"]
    archive.write_bytes(b"version two")
    assert describe(flags)["cudart_sha256"] != info["cudart_sha256"]
    lib = tmp_path / "lines_cuda.so"
    obj = provenance.stamp(tmp_path, cxx, info)
    subprocess.run([cxx, "-shared", obj, "-o", lib], check=True)
    subprocess.run(["strip", "--strip-unneeded", lib], check=True)
    assert provenance.read(lib) == info
    packed = tmp_path / "lines_cuda.so.xz"
    packed.write_bytes(lzma.compress(lib.read_bytes()))
    lib.unlink()
    assert provenance.read(_packed.unpacked(lib)) == info
    malformed = tmp_path / "bad"
    malformed.write_bytes(lib.read_bytes() * 2)
    assert provenance.read(malformed) is None


def test_device_workload_against_cpu_double_fft():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mrlang")
    from mrlang import _composed

    cpu = torch.device("cpu")
    if _composed._library(cpu) is None:
        pytest.skip("needs CPU lines")
    op, x, expected = records._fixture(cpu)
    result = op(x).cdouble()
    assert float((result - expected).norm() / expected.norm()) <= 2e-5


def test_generated_ptx_without_a_driver(tmp_path):
    import os
    import re

    torch = pytest.importorskip("torch")
    mr = pytest.importorskip("mrlang")
    from mrlang import _compile, _linop

    tools = ("ptxas", "cuobjdump", "c++filt")
    if not os.environ.get("MRLANG_OPT") or not all(shutil.which(x) for x in tools):
        pytest.skip("optional MRLang and CUDA toolchains")
    op = mr.Sampling(torch.ones(8, 16), (4, 8, 16))
    lib = tmp_path / "kernels_cuda.so"
    _compile.build_library([(_linop.form(op, False)[0], False)], "cuda", lib)
    (image,) = records._images(lib)
    (kernel,) = re.findall(r"\.entry\s+([\w$]+)", image)
    (launch,) = records.annotated([dict(kernel=kernel)], lib, "sm_86")
    assert launch["stack_bytes"] is not None
    assert launch["compiled"]["build"]["variant"] == "mlir"
    assert launch["compiled"]["format"] == "MRZ1"
    assert launch["compiled"]["registers_per_thread"] > 0
    lib.write_bytes(b"MRZ1")
    assert records.annotated([launch], lib, "sm_86")[0]["stack_bytes"] is None


def test_local_calibration_requires_device(monkeypatch, capsys):
    import sys

    pytest.importorskip("torch")
    monkeypatch.setattr(sys, "argv", ["audit", "--library", "image", "--calibrate"])
    with pytest.raises(SystemExit):
        records.main()
    assert "needs a CUDA device" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["audit", "--device", "3", "--calibrate"])
    monkeypatch.setattr(records, "audit", lambda d, *, calibrate: [str(d), calibrate])
    records.main()
    assert json.loads(capsys.readouterr().out) == ["cuda:3", True]
