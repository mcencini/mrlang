"""Independent memory and output checks for the CPU dictionary replay."""

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
mr = pytest.importorskip("mrlang")

from bench import dictionary_memory as dm  # noqa: E402


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("needs g++")
    return dm.build(tmp_path_factory.mktemp("dictionary_memory"))


def inputs(dtype):
    g = torch.Generator().manual_seed(254)
    atoms = torch.randn(128, 32, generator=g, dtype=dtype)
    # Force every prefix to fill on query zero.
    atoms[:64] = atoms[0].clone()
    x = torch.randn(37, 32, generator=g, dtype=dtype)
    x[0] = atoms[0]
    return atoms, x


@pytest.mark.parametrize("fmt", list(dm.FORMATS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_explicit_arrays_and_equivalence(lib, fmt, dtype):
    atoms, x = inputs(dtype)
    tile = 7
    # Compute independently of the preflight, including the two signal
    # copies, decoded group, candidate array and projection result.
    n, c, v = len(atoms), 32 * (1 + int(x.is_complex())), len(x)
    table = n * c * dm.FORMATS[fmt] + 4 * n
    candidate = 8 * tile
    if fmt != "fp32":
        table += n * 8
        candidate *= 17
    scratch = 4 * 64 * (1 + c) + 8 * tile * (c + 1) + candidate
    outputs = v * (8 + x.element_size()) + x.nbytes
    added = table + scratch + outputs + 32
    cap = added + x.nbytes + atoms.nbytes
    sizes = []
    allocate = torch.empty

    def track(*args, **kwargs):
        t = allocate(*args, **kwargs)
        sizes.append(t.untyped_storage().nbytes())
        return t

    with mr.memory(budget=cap, device="cpu"), patch.object(torch, "empty", track):
        result, report = dm.run(lib, atoms, x, fmt)
    assert report["tile"] == tile
    if fmt == "fp32":
        assert report["regenerated"] == 0
    else:
        assert report["regenerated"] == int(result["widths"].sum()) + len(x)
        assert "original" not in report["ledger"]
        assert result["widths"][0] >= 64
    assert sum(sizes) == added
    assert report["storage_bytes"] == cap
    assert report["rescans"] >= int(fmt != "fp32")
    assert result["ids"][0] == 0
    # Stream one query through a separate double-precision reference.
    wide = torch.complex128 if x.is_complex() else torch.float64
    a = atoms.to(wide)
    unit = a / a.norm(dim=1, keepdim=True)
    ref = torch.stack([(unit.conj() @ s).abs().argmax() for s in x.to(wide)])
    assert torch.equal(result["ids"], ref)
    chosen = a[ref]
    scale = (chosen.conj() * x).sum(1) / chosen.norm(dim=1).square()
    torch.testing.assert_close(result["scales"], scale.to(dtype), rtol=3e-6, atol=2e-6)
    torch.testing.assert_close(
        result["projection"].view_as(x),
        (chosen * scale[:, None]).to(dtype),
        rtol=3e-6,
        atol=2e-6,
    )


def test_one_byte_short_and_shared_storage(lib):
    atoms, x = inputs(torch.complex64)
    shared = torch.cat([atoms, x, atoms[:1]])
    atoms, x = shared[:128], shared[128:-1]
    sizes = dm.layout(atoms, x, "int8", 1)
    assert sizes["inputs"] == shared.nbytes
    cap = sum(sizes.values())
    with (
        mr.memory(budget=cap - 1),
        patch.object(torch, "empty", side_effect=AssertionError),
    ):
        with pytest.raises(MemoryError):
            dm.run(lib, atoms, x, "int8")
    with mr.memory(budget=cap):
        _, report = dm.run(lib, atoms, x, "int8")
    assert report["tile"] == 1 and report["storage_bytes"] == cap


def test_bad_inputs(lib):
    atoms, x = inputs(torch.complex64)
    for a, q in ((atoms[:-1], x), (atoms, x.real), (atoms, x.conj()), (atoms, x[::2])):
        with pytest.raises(ValueError):
            dm.run(lib, a, q, "fp16")
    x[0].zero_()
    with pytest.raises(ValueError, match="query"):
        dm.run(lib, atoms, x, "fp16")
    atoms[0].zero_()
    with pytest.raises(ValueError, match="calibration"):
        dm.run(lib, atoms, x, "int8")


def test_archive():
    path = (
        Path(__file__).resolve().parents[1] / "docs/design/data/dictionary-memory.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    data = [d for d in rows if d["format"] != "tuner"]
    assert {(d["format"], d["tile"]) for d in data} == {
        (fmt, tile) for fmt in dm.FORMATS for tile in (32, 256)
    }
    assert len({d["result_digest"] for d in data}) == 1
    assert any(d["rescans"] for d in data)
    for d in rows:
        assert d["peak_rss_bytes"] >= d["before_rss_bytes"] > 0
        if d["format"] == "tuner":
            assert len(d["trials"]) == 2
            continue
        assert d["storage_bytes"] == sum(d["ledger"].values())
        assert d["budget"] in (None, d["storage_bytes"])
        assert d["storage_bytes"] < d["rows"] * d["voxels"] * 4
        if d["format"] != "fp32":
            assert d["ledger"]["original"] == d["rows"] * 64 * 4


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_borrowed_winners_match_grouped_fp32(lib, dtype):
    # Nonzero storage offsets, an ambiguous cluster, and different row scales.
    source, x = inputs(dtype)
    atoms = torch.cat([source[:1], source])[1:]
    atoms.mul_(torch.linspace(0.125, 8, len(atoms))[:, None])
    before = atoms.clone()
    reference, _ = dm.run(lib, atoms, x, "fp32")
    for fmt in ("fp16", "bf16", "three", "int8"):
        cap = sum(dm.layout(atoms, x, fmt, 3).values())
        with mr.memory(budget=cap):
            got, report = dm.run(lib, atoms, x, fmt)
        assert report["tile"] == 3
        assert torch.equal(before, atoms)
        assert torch.equal(got["ids"], reference["ids"])
        assert torch.equal(got["scales"], reference["scales"])
        torch.testing.assert_close(
            got["projection"], reference["projection"], rtol=1e-6, atol=1e-7
        )


def test_archive_borrowed():
    folder = Path(__file__).resolve().parents[1] / "docs/design/data"

    def results(name):
        return {
            (r["format"], r["tile"]): r
            for r in map(json.loads, (folder / name).read_text().splitlines())
            if r["format"] != "tuner"
        }

    previous = results("dictionary-memory.jsonl")
    current = results("dictionary-borrowed.jsonl")
    assert current.keys() == previous.keys()
    for key, record in current.items():
        old = previous[key]
        for field in ("result_digest", "rescans", "groups", "voxels", "rows"):
            assert record[field] == old[field]
        assert record["storage_bytes"] == sum(record["ledger"].values())
        assert (
            record["storage_bytes"] + old["ledger"]["original"] == old["storage_bytes"]
        )
        assert record["ledger"]["inputs"] == old["ledger"]["inputs"]
        assert record["budget"] in (None, record["storage_bytes"])
        assert record["peak_rss_bytes"] >= record["before_rss_bytes"] > 0
        if key[0] != "fp32":
            assert record["regenerated"] >= 2 * record["voxels"]
            assert record["storage_bytes"] < current["fp32", key[1]]["storage_bytes"]
