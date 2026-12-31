"""Cross-check CPU precision frontiers, acquisition physics and feedback."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import pytest
import torch
from mrlang import _runtime

from bench.sense_precision_frontier import jobs, measure
from bench.volume_mrf import STEPS, atoms_of, check, compare, report, sample


def test_sampled_tissue_acquisition():
    shape = 3, 5, 6
    gen = torch.Generator().manual_seed(410)

    def draw(*sizes):
        return torch.randn(*sizes, dtype=torch.complex128, generator=gen)

    def dft(n):
        axis = torch.arange(n, dtype=torch.float64) - n // 2
        return torch.exp((-2j * math.pi / n) * torch.outer(axis, axis)) / math.sqrt(n)

    maps = draw(2, *shape)
    x = draw(3, *shape)
    basis = draw(7, 3)
    pos = torch.randint(15, (7, 4), generator=gen)
    pos = torch.stack((pos // 5, pos % 5), -1)
    images = torch.einsum("tk,kzyx,czyx->ctzyx", basis, x, maps)
    full = torch.einsum("ij,kl,mn,ctjln->ctikm", *(dft(n) for n in shape), images)
    reference = full[:, torch.arange(len(basis))[:, None], pos[..., 0], pos[..., 1]]
    torch.testing.assert_close(sample(maps, pos, x, basis), reference)


@pytest.mark.parametrize("turning", [False, True])
def test_stream(turning):
    a, v = atoms_of(5, turning, 0.3)
    same, w, (basis, simulate) = atoms_of(
        5, turning, 0.3, stream=True, acquisition=True
    )
    assert torch.equal(same, a)
    assert torch.equal(w, v)
    torch.testing.assert_close(a, (basis.conj() @ simulate(v.T)).T)


@pytest.mark.parametrize("method", ["ordinary", "compact", "auto"])
@torch.no_grad()
def test_volume_projection(method, monkeypatch):
    if (
        _runtime.solver_library("cpu") is None
        or _runtime.formula_library("cpu") is None
    ):
        pytest.skip("needs CPU solvers and formula")
    actual = mr.fista
    calls = []

    def observe(normal, rhs, prior, **settings):
        d = prior.dictionary
        with patch.object(d, "project", wraps=d.project) as project:
            result = actual(normal, rhs, prior, **settings)
        calls.append(project.call_count)
        return result

    monkeypatch.setattr(mr, "fista", observe)
    a, v = atoms_of(5, False, 0.15)
    cap = None if method == "ordinary" else len(a) * 64
    row = report(a, v, "test", method, cap, (4, 8, 8), 1)
    check(row)
    assert calls == [STEPS + 1] * 2
    if method == "auto":
        assert "ordinary" in row["rejected"]


def test_cartesian():
    if _runtime.solver_library("cpu") is None or _runtime.cpu_lines() is None:
        pytest.skip("needs CPU solvers and lines")
    full = measure("ff", False, n=32)
    mixed = measure("fb", False, n=32)
    assert full["bound"] == 0
    assert full["residual"] == pytest.approx(mixed["residual"], abs=1e-7)
    assert full["retained"] > mixed["retained"]
    with pytest.raises(MemoryError):
        measure("ff", True, n=32)


def test_recorded_matrix():
    folder = Path(__file__).resolve().parents[1] / "docs/design/data"

    def read(name):
        return [
            json.loads(r) for r in (folder / f"{name}.jsonl").read_text().splitlines()
        ]

    rows = read("volume-mrf")
    compare(rows)
    with pytest.raises(ValueError):
        compare(rows[:-1])
    with pytest.raises(ValueError):
        compare([*rows[:-1], rows[0]])
    with pytest.raises(ArithmeticError):
        compare([*rows[:-1], dict(rows[-1], defect=0.1)])
    sense = read("sense-precision-frontier")
    assert sorted((r["method"], bool(r["cap"])) for r in sense) == sorted(jobs())
    for r in sense:
        assert r["image"] < 0.02 and r["residual"] < 0.002 and r["bound"] <= 0.02
        assert r["n"] == 192 and r["cap"] in (None, 44 * 192**2)
        assert r["cap"] is None or r["retained"] + r["work"] <= r["cap"]
        assert r["choice"] != "auto" and (r["choice"], bool(r["cap"])) in jobs()
        assert r["method"] in ("auto", r["choice"])
        assert len(r["solves_ms"]) == 6 and min(r["solves_ms"]) > 0
        assert r["first_ms"] == round(
            r["init_ms"] + r["setup_ms"] + r["solves_ms"][0], 4
        )
        assert r["warm_ms"] == sorted(r["solves_ms"][1:])[2]
