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


@pytest.mark.parametrize("ptx", [True, False])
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
    lib = tmp_path / "probe.fatbin"
    subprocess.run(
        [
            "fatbinary",
            "--64",
            f"--create={lib}",
            f"--image=profile={profile},file={source}",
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
