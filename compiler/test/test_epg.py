"""mri.epg: both spellings of the simulation agree, and bad ones are refused.

The card's version (scalars, orders unrolled into registers) is compiled for
the host here, which is how it is tested where there is no card.  Threads that
share a voxel are then the lanes of a vector."""

import math
import os
import pathlib
import subprocess
import sys

import pytest
import torch

SRC = pathlib.Path(__file__).parents[2] / "src"
sys.path[:0] = [str(SRC), str(SRC / "tests")]

import mrlang as mr  # noqa: E402
from mrlang import _compile, _epg  # noqa: E402
from mrlang._runtime import kernel  # noqa: E402
from test_models import (  # noqa: E402
    off_the_textbook,
    random_mixture,
    random_simulation,
)


@pytest.fixture()
def card_version(monkeypatch, tmp_path):
    """Switch between the CPU's kernels and the card's compiled for the host."""
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    state = {"on": False, "size": (12, 0)}  # orders, and threads for a voxel
    how = "lanes=1 unroll-orders=true threads-as-lanes=true"
    passes = [f"--mri-lower-epg={how}", *_compile._EPG_CPU[1:]]

    def pick(text, even, kind, double=False):
        if not state["on"]:
            return kernel(text, even, kind, double)
        with monkeypatch.context() as m:
            m.setattr(_compile, "_EPG_CPU", passes)
            orders, threads = state["size"]
            text = text.replace(
                "capacity = 0 : i64",
                f"capacity = {orders} : i64, spread = {threads} : i64",
            )
            return kernel(text, even, kind, double)

    monkeypatch.setattr(_epg, "kernel", pick)
    form, plain = _epg.epg_form, _epg.averages

    def spell(*args, **how):
        if not state["on"]:
            return form(*args, **how)
        # The host's form has no capacity yet; a card's averages the slice.
        with monkeypatch.context() as m:
            m.setattr(_epg, "averages", lambda kind, _: plain(kind, 1))
            return form.__wrapped__(*args, **how)

    monkeypatch.setattr(_epg, "epg_form", spell)
    monkeypatch.setattr(_epg, "averages", lambda kind, n: plain(kind, n or state["on"]))
    monkeypatch.setattr(
        _epg, "AVERAGING", _Where(lambda: ("cuda", "cpu") if state["on"] else ("cuda",))
    )
    return state


class _Where:
    """What is in the set asked for now."""

    def __init__(self, now):
        self.now = now

    def __contains__(self, kind):
        return kind in self.now()


@pytest.mark.parametrize("phased", [False, True])
@pytest.mark.parametrize("coefficients", [None, 3, 6])
@pytest.mark.parametrize(
    "unknown", [("T1", "T2"), ("T1", "T2", "B1"), ("T1", "T2", "B1", "B0")]
)
@pytest.mark.parametrize("size", [(12, 0), (16, 16)])
def test_registers_and_vectors_agree(card_version, phased, coefficients, unknown, size):
    card_version["size"] = size
    g = torch.Generator().manual_seed(1)
    n, pulses = 21, 50
    maps = {
        "T1": torch.linspace(300, 3000, n),
        "T2": torch.linspace(20, 300, n),
        "B1": torch.linspace(0.7, 1.2, n),
    }
    if "B0" in unknown:
        maps["B0"] = torch.linspace(-20, 15, n)
    phases = torch.arange(pulses) ** 2 * 58.5 % 360 if phased else 0.0
    angles = 60 * torch.rand(pulses, generator=g)
    for s in (
        mr.MRF(angles, 12.0, TI=20.0, phases=phases, states=10),
        mr.FSE(angles[:12] + 110, 8.0, TR=900.0, states=12 if phased else 4),
    ):
        B = None
        if coefficients:
            B = torch.randn(coefficients, s.tables.samples, dtype=torch.complex64)
        M = s.operator(
            (n,),
            *unknown,
            basis=B,
            known={k: v for k, v in maps.items() if k not in unknown},
        )
        x = M.initial(1 - 0.5j, **{k: maps[k] for k in unknown})
        want = M._simulate(x, True)
        card_version["on"] = True
        got = M._simulate(x, True)
        card_version["on"] = False
        assert (got - want).norm() < 2e-6 * want.norm()
        if coefficients:
            continue
        # The products a fit is made of, summed in the kernel.
        y = M(x) + 0.1 * torch.randn(M.oshape, dtype=torch.complex64, generator=g)
        r = want[:, -1] * x[-1] - y
        columns = torch.cat([want, r[:, None]], 1).to(torch.complex128)
        want = torch.einsum("rav,rbv->abv", columns.conj(), columns)
        for on in (False, True):
            card_version["on"] = on
            got = M._products(x, y)
            card_version["on"] = False
            for a in range(len(got)):
                for b in range(a, len(got)):
                    scale = (want[a, a].real * want[b, b].real).sqrt()
                    # The field's derivative is nothing in some voxels.
                    allowed = 3e-6 * scale + 1e-6 * scale.max()
                    assert ((got[a, b] - want[a, b]).abs() <= allowed).all()


@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize("turns", [1, 2, 4])  # pulses, and samples, in a period
@pytest.mark.parametrize("coefficients", [None, 3, "means"])
@pytest.mark.parametrize(
    "unknown", [("T1", "T2"), ("T1", "T2", "B1"), ("B0", "inv_efficiency", "T1")]
)
def test_a_period_as_one_matrix(card_version, shaped, turns, coefficients, unknown):
    """A balanced train through the matrix of its period, on both, against the same
    train pulse by pulse."""
    pulses, n = 61, 21
    train = mr.Train().invert().wait(5e-3)
    how = (mr.PulseShape.sinc(1.0, 4.0),) if shaped else ()
    for i in range(pulses):
        phase = 2 * math.pi * (i % turns) / turns
        train.pulse(0.6, phase, *how).wait(1e-3).sample(phase).wait(2e-3)
    train.spoil().wait(3e-3).pulse(0.3).sample()  # and another end
    sequence = mr.EPGSequence(train, states=1, **{"slice_samples": 3} if how else {})
    maps = {
        "T1": torch.linspace(300, 3000, n),
        "T2": torch.linspace(20, 300, n),
        "B1": torch.linspace(0.7, 1.2, n),
        "B0": torch.linspace(-80, 60, n),
        "inv_efficiency": torch.linspace(0.7, 1.0, n),
    }
    torch.manual_seed(3)
    B = None
    if coefficients == "means":
        B = torch.zeros(12, pulses + 1, dtype=torch.complex64)
        for i in range(12):
            B[i, 5 * i : 5 * i + 5] = 0.2
    elif coefficients:
        B = torch.randn(coefficients, pulses + 1, dtype=torch.complex64)
    known = {k: maps[k] for k in ("T1", "T2") if k not in unknown}
    M = sequence.operator((n,), *unknown, basis=B, known=known)
    x = M.initial(1 - 0.5j, **{k: maps[k] for k in unknown})
    asked = []
    form = _epg.epg_form

    def spell(*args, repeated=False, **how):
        asked.append(repeated)
        return form(*args, repeated=repeated, **how)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_epg, "simulated", lambda *a: False)
        patch.setattr(_epg, "REPEATED", False)
        want = M._simulate(x, True)
        patch.setattr(_epg, "REPEATED", True)
        patch.setattr(_epg, "epg_form", spell)
        for on in (False, True):
            card_version["on"] = on
            got = M._simulate(x, True)
            card_version["on"] = False
            assert asked and all(asked)
            for i in range(want.shape[1]):
                off = (got[:, i] - want[:, i]).norm() / want[:, i].norm()
                assert off < 1e-5


@pytest.mark.parametrize("wrt", [(), ("T1", "T2"), ("B1",)])
@pytest.mark.parametrize(
    "what", ["", "flow and diffusion", "pool B", "bound pool", "dipolar pool"]
)
@pytest.mark.parametrize("name", ["one axis", "mrf", "shaped"])
def test_the_way_back_agrees(monkeypatch, tmp_path, name, what, wrt):
    """The card's gradient by the train and the tissue, whose states are dephased in
    place, against the processor's, where they go from one buffer to the other."""
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src" / "tests"))
    from mrlang import _adjoint
    from test_models import design, tissue_with

    make, numbers = design(name)
    tissue = tissue_with(what, 21)
    tables = make(*numbers).tables_to_differentiate(tuple(tissue))
    g = torch.Generator().manual_seed(2)
    shape = (tables.samples, 1 + len(wrt), 21)
    cotangent = torch.randn(shape, dtype=torch.complex64, generator=g)
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    train, by = _adjoint._back(tables, tissue, cotangent, wrt)
    how = "lanes=1 unroll-orders=true threads-as-lanes=true"
    passes = [f"--mri-lower-epg={how}", *_compile._EPG_CPU[1:]]
    monkeypatch.setattr(_compile, "_EPG_CPU", passes)
    monkeypatch.setattr(_adjoint, "ONE_BY_ONE", ("cpu",))
    train_, by_ = _adjoint._back(tables, tissue, cotangent, wrt)
    assert (train - train_).norm() < 2e-6 * train.norm()
    for k in by:
        assert (by[k] - by_[k]).norm() < 1e-4 * by[k].norm() + 1e-9, k


# On the stack, and spread over threads that hold an order each, or two.
@pytest.mark.parametrize("size", [(12, 0), (40, 0), (16, 16), (64, 32)])
@pytest.mark.parametrize(
    "name",
    [
        "B0",
        "D",
        "v",
        "D v",
        "shape",
        "shape D v",
        "pools",
        "two pools",
        "bound",
        "shims D v",
        "bound D",
        "pools shims D v",
        "poolC",
        "poolC shims D v",
        "poolE D v",
        "bound dipolar",
        "pools dipolar",
        "bound dipolar D v",
    ],
)
@pytest.mark.parametrize("steady", [False, True])
def test_registers_and_vectors_agree_with_a_field(card_version, name, steady, size):
    card_version["size"] = size
    n = 19
    geometry = dict(crusher_dephasing_rad=12.0, voxel_size_m=1e-3)
    lengths = 12.0 if steady else torch.linspace(9, 14, 30)
    if "shape" in name:
        geometry |= dict(shape=mr.PulseShape.sinc(2.0), slice_samples=3)
    if "dipolar" in name:
        geometry["shape"] = mr.PulseShape.sinc(2.0).off_resonance((0, 3e3), (1, 9))
    s = mr.MRF(torch.linspace(5, 70, 30), lengths, TI=20.0, **geometry)
    known = {}
    if "shims" in name:
        t, s = s.train(), mr.EPGSequence(states=10, **geometry, train=s.train())
        s._train.shims = [torch.tensor([0.5, 0.6j]), torch.tensor([0.9, -0.3j])]
        pulses = [i for i, e in enumerate(t.events) if e[0] == "pulse"]
        for i in pulses:
            s._train.events[i] = (*t.events[i][:6], i % 2)
        known["transmit"] = torch.polar(
            torch.linspace(0.5, 1, 2 * n), torch.linspace(-2, 3, 2 * n)
        ).view(2, n)
    maps = {
        "T1": torch.linspace(300, 3000, n),
        "T2": torch.linspace(20, 300, n),
        "B1": torch.linspace(0.7, 1.2, n),
        "B0": torch.linspace(-90, 130, n),
        "inv_efficiency": torch.linspace(0.7, 1.0, n),
    }
    if steady and "v" not in name:
        maps["T2prime"] = torch.linspace(20, 200, n)
    if "D" in name:
        maps["D"] = torch.linspace(0.3, 3.0, n)
    if "v" in name:
        maps["velocity"] = torch.linspace(-0.01, 0.02, n)
    if "pool" in name:
        maps |= {
            "poolB_fraction": torch.linspace(0.05, 0.2, n),
            "poolB_exchange": torch.linspace(3, 9, n),
            "poolB_T1": torch.linspace(300, 500, n),
            "poolB_T2": torch.linspace(10, 30, n),
        }
    for x in "CDE"[: {"poolC": 1, "poolE": 3}.get(name.split()[0], 0)]:
        maps |= {
            f"pool{x}_fraction": torch.linspace(0.05, 0.1, n),
            f"pool{x}_exchange": torch.linspace(9, 3, n),
            f"pool{x}_T1": torch.linspace(700, 500, n),
            f"pool{x}_T2": torch.linspace(20, 40, n),
        }
    if name.startswith(("pools", "bound")):
        maps |= {
            "bound_fraction": torch.linspace(0.05, 0.1, n),
            "bound_exchange": torch.linspace(3, 9, n),
            "bound_T1": torch.linspace(500, 900, n),
        }
    if "dipolar" in name:
        maps["bound_T1D"] = torch.linspace(1, 12, n)
    B = torch.randn(5, s.tables.samples, dtype=torch.complex64)
    M = s.operator((n,), *maps, basis=B, known=known)
    x = M.initial(1.0, **maps)
    want = M._simulate(x, True)
    card_version["on"] = True
    got = M._simulate(x, True)
    for k, unknown in enumerate([*maps, "M0"]):
        # Some vanish; that by B0 is a hundredth of the signal where it does not.
        least = 1e-2 if unknown == "B0" else 1e-3
        size = max(want[:, k].norm(), least * want[:, -1].norm())
        # Rounding alone, which differs by processor: 5.1e-6 was seen.
        assert (got[:, k] - want[:, k]).norm() < 1e-5 * size


@pytest.mark.parametrize("coefficients", [3, 10])
@pytest.mark.parametrize("size", [(12, 0), (16, 16)])
def test_playings_are_projected_one_by_one(card_version, coefficients, size):
    card_version["size"] = size
    g, n = torch.Generator().manual_seed(1), 21
    s = mr.MRF(60 * torch.rand(40, generator=g), 12.0, TI=20.0, states=10)
    tables = s._playings((), 5, 1)
    assert tables.parts == 5 and tables.samples == 200
    B = torch.randn(40, coefficients, dtype=torch.complex64, generator=g)
    tissue = {"T1": torch.linspace(300, 3000, n), "T2": torch.linspace(20, 300, n)}
    how = dict(wrt=("T1", "T2"), chain=torch.ones(2, n))

    def run(rows, basis):
        y = torch.empty(rows, n, dtype=torch.complex64)
        J = torch.empty(rows, 2, n, dtype=torch.complex64)
        _epg.simulate(tables, tissue, y, basis=basis, jacobian=J, **how)
        return torch.cat([y[:, None], J], 1)

    each = run(200, None).reshape(5, 40, 3, n)
    want = torch.einsum("sr,pskv->rpkv", B.conj(), each).flatten(0, 1)
    for on in (False, True):
        card_version["on"] = on and coefficients <= 8  # a card's kernel holds 8
        assert (run(5 * coefficients, B) - want).norm() < 2e-6 * want.norm()


@pytest.mark.parametrize("coefficients", [None, 3])
def test_balanced_trains_keep_one_order(card_version, coefficients):
    """Without dephasing nothing leaves the order of an echo: its three states
    are all the registers a kernel for such a train holds."""
    from mrlang._epg import layouts

    assert layouts((0, 1), True, "profile")[0] == (1, 0)
    card_version["size"] = (1, 0)
    train = mr.Train().invert().wait(10.0)
    shape = mr.PulseShape.sinc(1.0, 4.0, samples=64)
    for i in range(30):
        train.pulse(0.6, math.pi * (i % 2), shape, parts=3).wait(1.5)
        train.sample(math.pi * (i % 2)).wait(1.5)
    s = mr.EPGSequence(train, states=1, slice_samples=5, slice_extent=1.5)
    n, g = 9, torch.Generator().manual_seed(1)
    B = None
    if coefficients:
        B = torch.randn(coefficients, 30, dtype=torch.complex64, generator=g)
    M = s.operator((n,), "T1", "T2", basis=B)
    x = M.initial(1.0, T1=torch.linspace(300, 3000, n), T2=torch.linspace(20, 300, n))
    want, signal = M._simulate(x, True), M(x)
    card_version["on"] = True
    got, same = M._simulate(x, True), M(x)
    card_version["on"] = False
    assert (got - want).norm() < 2e-6 * want.norm()
    assert (same - signal).norm() < 2e-6 * signal.norm()


@pytest.mark.parametrize("size", [(16, 0), (16, 16)])
@pytest.mark.parametrize("simulation", [random_simulation, random_mixture])
def test_random_trains_on_a_card_are_the_textbook_ones(card_version, size, simulation):
    """The trains of test_models.py, the orders in registers."""
    card_version["size"], card_version["on"] = size, True
    first, last = map(int, os.environ.get("MRLANG_TRAINS", "0:80").split(":"))
    wrong = []
    for seed in range(first, last):
        errors = off_the_textbook(seed, simulation=simulation)
        if not all(e < (3e-5 if k == "signal" else 5e-4) for k, e in errors.items()):
            wrong.append((seed, errors))
    assert not wrong, wrong[:5]


def test_ill_formed_simulations_are_refused(tmp_path):
    good = _epg.epg_form((1,), True, False, False, 0)
    opt = _compile.tool(
        "MRLANG_OPT", str(_compile._ROOT / "build" / "compiler" / "mrlang-opt")
    )

    def run(text):
        path = tmp_path / "epg.mlir"
        path.write_text(text)
        _compile.run([opt, str(path), "-o", str(tmp_path / "out.mlir")])

    run(good)
    for old, new, message in (
        ("array<i64: 1>", "array<i64: 10>", "wrt` lists properties"),
        ("array<i64: 1>", "array<i64: 9>", "needs `flow`"),
        ("array<i64: 1>", "array<i64: 7>", "those of `pools`"),
        ("array<i64: 1>", "array<i64: 3>", "needs `field`"),
        ("array<i64: 1>", "array<i64: 1, 0>", "increasing order"),
        ("array<i64: 1>", "array<i64>", "exactly when"),
    ):
        with pytest.raises(_compile.CompileError, match=message):
            run(good.replace(old, new))
    shaped = _epg.epg_form((1,), True, True, False, 0, "profile")
    run(shaped)
    with pytest.raises(_compile.CompileError, match="`profile` needs"):
        run(shaped.replace("phased, ", ""))
    run(_epg.epg_form((), True, True, False, 0, "profile+flow+diffusion+shims"))
    several = _epg.epg_form((7, 8), True, True, False, 0, "pools2+semisolid")
    run(several)
    with pytest.raises(_compile.CompileError, match="take the place"):
        run(several.replace("7, 8", "1, 8"))
    with pytest.raises(_compile.CompileError, match="at least two pools"):
        run(several.replace("pools = 2", "pools = 0"))
    formed = _epg.epg_form((7, 8), True, True, False, 0, "pools2+formed")
    run(formed)
    with pytest.raises(_compile.CompileError, match="at most one"):
        run(formed.replace("pools = 2", "pools = 3"))
    moving = "pools3+semisolid+flow+diffusion+shims"
    moving = _epg.epg_form((6, 9), True, True, False, 0, moving)
    run(moving)
    with pytest.raises(_compile.CompileError, match="neither"):
        moving = moving.replace("pools = 3", "formed, pools = 2")
        run(moving)
    flowing = _epg.epg_form((0, 1, 9), True, True, False, 0, "flow")
    run(flowing)
    run(_epg.epg_form((6, 9), True, True, False, 0, "flow+diffusion"))
    with pytest.raises(_compile.CompileError, match="`flow` needs"):
        run(flowing.replace("phased, ", ""))
    repeated = _epg.epg_form((1,), True, True, False, 0, repeated=True)
    with pytest.raises(_compile.CompileError, match="takes one order"):
        run(repeated.replace("capacity = 1", "capacity = 12"))
    without = _epg.epg_form((1,), False, False, False, 0)
    with pytest.raises(_compile.CompileError, match="needs a B1 map"):
        run(without.replace("array<i64: 1>", "array<i64: 2>"))


def test_a_form_becomes_the_same_code_every_time(tmp_path):
    """Remembered choices go by the bytes of a library.  Cells of the tape were once
    gone through by address, which differs from one process to the next."""
    args = {
        "pi": "?x?xi32", "pv": "?x?xf32", "si": "?x?xi32", "st": "?x?xf32",
        "f": "?x?x?xf32", "t1": "?xf32", "t2": "?xf32", "b1": "?xf32", "n": None,
        "y": "?x?xf32", "ar": "?xf32", "ai": "?xf32", "ch": "?x?xf32",
        "j": "?x?x?xf32", "to": "?x?xf64", "bt": "?x?xf32", "ke": "?x?xf32",
        "le": None,
    }  # fmt: skip
    types = [f"memref<{t}>" if t else "index" for t in args.values()]
    taken = ", ".join(f"%{a}: {t}" for a, t in zip(args, types, strict=True))
    form = tmp_path / "form.mlir"
    form.write_text(
        f"func.func @back({taken}) {{\n"
        "  mri.epg pulses(%pi, %pv) samples(%si, %st, %f) tissue(%t1, %t2, %b1)"
        " states(%n) signal(%y) jacobian(%ar, %ai, %ch, %j) back(%to, %bt, %ke, %le)"
        f" {{wrt = array<i64: 0, 1>, capacity = 0 : i64}} : {', '.join(types)}\n"
        "  return\n}\n"
    )
    opt = _compile.tool(
        "MRLANG_OPT", str(SRC.parent / "build" / "compiler" / "mrlang-opt")
    )
    run = [opt, str(form), "--mri-lower-epg=lanes=8"]
    found = {
        subprocess.run(run, capture_output=True, check=True).stdout for _ in range(4)
    }
    assert len(found) == 1
