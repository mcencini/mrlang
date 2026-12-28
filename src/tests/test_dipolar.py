"""A semisolid pool with Zeeman and dipolar order, against magnetizations that are
turned, relaxed and saturated one by one in double precision."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _epg, _pools

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
T2_BOUND = 11e-3  # ms
SAMPLES = 400


@pytest.fixture(autouse=True)
def compiled_until_it_is_shipped(monkeypatch):
    monkeypatch.setenv("MRLANG_JIT", "1")


def hann(ms):
    n = torch.arange(SAMPLES, dtype=torch.float64)
    shape = torch.sin(math.pi * (n + 0.5) / SAMPLES) ** 2
    return mr.PulseShape(shape, 1e-3 * ms / SAMPLES)


SATURATE, EXCITE = hann(1.0), hann(0.5)
ONE_SIDE = SATURATE.off_resonance(7e3)
BOTH_SIDES = SATURATE.off_resonance((-7e3, 7e3), 0.5)
BESIDE = EXCITE.off_resonance((0.0, -8e3, 8e3), (1.0, 2.0, 2.0))
PULSES = {
    "one side": (ONE_SIDE, EXCITE),
    "both sides": (BOTH_SIDES, EXCITE),
    "one after the other": (ONE_SIDE, SATURATE.off_resonance(-7e3), EXCITE),
    "beside an excitation": (BESIDE,),
}


def train(shapes, repeats=10, scale=1.0):
    """Saturation, excitation, sample and an unbalanced gradient."""
    out = mr.Train()
    for n in range(repeats):
        for i, shape in enumerate(shapes[:-1]):
            out.pulse(scale * math.radians(260.0 + 20 * n), 0.3 * i, shape).wait(1.5e-3)
        out.pulse(scale * math.radians(12.0 + 2 * n), 0.4 * n * n, shapes[-1])
        out.wait(2e-3).sample(0.4 * n * n).dephase().wait(3e-3)
    return out


def tissue(voxels, device="cpu", more=False):
    g = torch.Generator().manual_seed(5)

    def between(a, b):
        return (a + (b - a) * torch.rand(voxels, generator=g)).to(device)

    out = {
        "T1": between(600, 1800),
        "T2": between(30, 120),
        "B1": between(0.7, 1.3),
        "B0": between(-150, 150),
        "bound_fraction": between(0.05, 0.2),
        "bound_exchange": between(10, 60),
        "bound_T1": between(300, 1000),
        "bound_T1D": between(1, 12),
    }
    if more:
        out |= {
            "poolB_fraction": between(0.05, 0.2),
            "poolB_exchange": between(5, 40),
            "poolB_T1": between(300, 900),
            "poolB_T2": between(8, 30),
        }
    return out


def lineshape(hertz):
    if abs(hertz) < 1e3:  # where the integral diverges, and is filled as BlochSim does
        at = torch.tensor([hertz], dtype=torch.float64)
        return float(_pools.absorption(at, T2_BOUND)[0])
    u = (torch.arange(400000, dtype=torch.float64) + 0.5) / 400000
    width = 1e-3 * T2_BOUND / (3 * u * u - 1).abs()
    turns = 2 * math.pi * hertz * width
    return float((math.sqrt(2 / math.pi) * width * torch.exp(-2 * turns**2)).mean())


def plain(events, t, isochromats=96):
    """The signal of one voxel."""
    get = {k: float(v) for k, v in t.items()}
    second = "poolB_fraction" in get
    beside = ("bound", "poolB")[: 1 + second]
    part = [0.0] + [get[f"{x}_fraction"] for x in beside]
    part[0] = 1 - sum(part)
    swaps = [0.0] + [get[f"{x}_exchange"] for x in beside]
    rates = [1e3 / get[k] for k in ("T1", "bound_T1", "poolB_T1")[: 2 + second]]
    # Free, semisolid and second magnetization, dipolar order, and one.
    n = len(part)
    A = torch.zeros((n + 2, n + 2), dtype=torch.float64)
    for i in range(n):
        A[i, i] -= rates[i]
        A[i, -1] = rates[i] * part[i]
        if i:
            A[i, 0], A[0, i] = swaps[i] * part[i], swaps[i] * part[0]
            A[0, 0] -= A[i, 0]
            A[i, i] -= A[0, i]
    A[n, n] = -1e3 / get["bound_T1D"]
    C = torch.diag(torch.tensor([-1e3 / get["T2"], 0.0], dtype=torch.float64))
    if second:
        out, back = swaps[2] * part[2], swaps[2] * part[0]
        C += torch.tensor(
            [[-out, back], [out, -back - 1e3 / get["poolB_T2"]]], dtype=torch.float64
        )
    local = 1 / (math.sqrt(15.0) * 1e-3 * T2_BOUND)
    m = torch.zeros((2, isochromats), dtype=torch.complex128)
    z = torch.tensor([*part, 0, 1], dtype=torch.float64)[:, None]
    z = z.repeat(1, isochromats)
    along = 2 * math.pi * torch.arange(isochromats, dtype=torch.float64) / isochromats
    taken = {}

    def saturates(shape):
        """Per squared radian of flip."""
        if shape not in taken:
            w = shape.waveform
            power = float((w * w).sum() / (w.sum() ** 2 * shape.dwell_s))
            total = torch.zeros((2, 2), dtype=torch.float64)
            for f, p in shape.bands:
                off = 2 * math.pi * (get["B0"] - f) / local
                v = torch.tensor([1.0, -off], dtype=torch.float64)
                g = lineshape(get["B0"] - f)
                total += math.pi * p * power * g * torch.outer(v, v)
            taken[shape] = total
        return taken[shape]

    out = []
    for e in events:
        if e[0] == "wait":
            turn = _cis(-2 * math.pi * get["B0"] * e[1])
            m = torch.linalg.matrix_exp(C * e[1]).to(m.dtype) @ m * turn
            z = torch.linalg.matrix_exp(A * e[1]) @ z
        elif e[0] == "dephase":
            m = m * torch.polar(torch.ones_like(along), along * e[1])
        elif e[0] == "sample":
            out.append(m.sum(0).mean() * _cis(-e[1]))
        else:
            flip, shape = e[1] * get["B1"], e[3]
            w = shape.waveform / shape.waveform.sum() * flip
            when = torch.arange(SAMPLES, dtype=torch.float64) - (SAMPLES - 1) / 2
            drive = torch.zeros(SAMPLES, dtype=torch.complex128)
            for f, p in shape.bands:
                turned = e[2] - 2 * math.pi * f * when * shape.dwell_s
                drive += w * math.sqrt(p) * torch.polar(torch.ones_like(w), turned)
            whole = _turns(drive)
            for i, at in ((0, 0), (1, 2))[: 1 + second]:
                v = whole @ torch.stack([m[i].real, m[i].imag, z[at]])
                m[i], z[at] = torch.complex(v[0], v[1]), v[2]
            kept = torch.linalg.matrix_exp(-(flip**2) * saturates(shape))
            z[[1, n]] = kept @ z[[1, n]]
    return torch.stack(out)


def _cis(x):
    return complex(math.cos(x), math.sin(x))


def _turns(drive):
    """A rotation per sample, about an axis in the transverse plane."""
    x, y, no = drive.real, drive.imag, torch.zeros_like(drive.real)
    about = torch.stack([no, no, y, no, no, -x, -y, x, no], -1).unflatten(-1, (3, 3))
    whole = torch.eye(3, dtype=torch.float64)
    for one in torch.linalg.matrix_exp(about):
        whole = one @ whole
    return whole


def sequence(shapes, **how):
    return mr.EPGSequence(train(shapes, **how), states=24)


def rel(a, b):
    return float((a.cpu() - b).norm() / b.norm())


def one_by_one(shapes, maps, **how):
    """``(samples, V)``."""
    events, voxels = train(shapes, **how).events, len(maps["T1"])
    each = [{k: t[v] for k, t in maps.items()} for v in range(voxels)]
    return torch.stack([plain(events, t) for t in each], 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("which", PULSES)
def test_magnetizations_one_by_one(which, second, device, monkeypatch):
    maps = tissue(3, more=second)
    want = one_by_one(PULSES[which], maps)
    here = {k: v.to(device) for k, v in maps.items()} | {"bound_T2": T2_BOUND}
    for formed in (True, False):  # the operators in the kernel, or ahead of it
        monkeypatch.setattr(_epg, "FORMED", formed)
        assert rel(sequence(PULSES[which])(**here), want) < 1e-5
    # The kernels of tissue that moves, at rest.
    here["D"] = torch.zeros(3, device=device)
    s = mr.EPGSequence(
        train(PULSES[which]), states=24, crusher_dephasing_rad=40.0, voxel_size_m=1e-3
    )
    assert rel(s(**here), want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("second", [False, True])
def test_derivatives_by_the_tissue(second, device):
    maps, shapes, few = tissue(2, more=second), PULSES["one side"], dict(repeats=5)
    here = {k: v.to(device) for k, v in maps.items()} | {"bound_T2": T2_BOUND}
    names = [k for k in maps if k != "B1"] + ["B1"]
    got = sequence(shapes, **few).derivatives(*names, **here)
    for name, ours in zip(names, got[1:], strict=True):
        h = 1.0 if name == "B0" else 1e-3 * maps[name].double()
        up, down = (
            one_by_one(shapes, maps | {name: maps[name].double() + s * h}, **few)
            for s in (1, -1)
        )
        assert rel(ours, (up - down) / (2 * h)) < 2e-3, name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("names", [(), ("bound_T1D", "B0"), ("B1", "bound_fraction")])
def test_gradients_by_the_train_and_the_tissue(names, second, device):
    maps, few = tissue(3, more=second), dict(repeats=5)
    maps = {k: v.to(device) for k, v in maps.items()}
    g = torch.Generator().manual_seed(7)
    sizes = {"B0": 200.0, "bound_T1D": 5.0}
    v = torch.randn((1 + len(names), 5, 3), dtype=torch.complex64, generator=g)
    v *= torch.tensor([1.0, *(sizes.get(n, 1.0) for n in names)])[:, None, None]
    v = v.to(device)

    def loss(scale, maps):
        s = sequence(PULSES["one side"], **few, scale=scale)
        y = s.derivatives(*names, **maps, bound_T2=T2_BOUND)
        return (y * v.conj()).real.double().sum()

    leaves = {k: t.clone().requires_grad_() for k, t in maps.items()}
    leaves["scale"] = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    whole = loss(leaves["scale"], {k: leaves[k] for k in maps})
    *by, by_scale = torch.autograd.grad(whole, list(leaves.values()))
    leaves.pop("scale")
    ends = [float(loss(1.0 + s * 0.02, maps)) for s in (1, -1, 2, -2)]
    want = (8 * (ends[0] - ends[1]) - ends[2] + ends[3]) / (12 * 0.02)
    assert float(by_scale) == pytest.approx(want, rel=1e-2)
    for name, ours in zip(leaves, by, strict=True):
        way = torch.randn(3, generator=g).to(device)
        h = 20.0 if name == "B0" else 0.02 * maps[name]
        up, down, up2, down2 = (
            float(loss(1.0, maps | {name: maps[name] + s * h * way}))
            for s in (1, -1, 2, -2)
        )
        want = (8 * (up - down) - up2 + down2) / 12
        assert float((ours * h * way).sum()) == pytest.approx(
            want, rel=1e-2, abs=1e-5
        ), name


def fingerprint(blocks=12, pulses=20):
    """Blocks without saturation, with it on one side, on both and on the other."""
    kinds = None, ONE_SIDE, BOTH_SIDES, SATURATE.off_resonance(-7e3)
    t = mr.Train()
    for n in range(blocks):
        for i in range(pulses):
            for _ in range(3):
                if kinds[n % 4] is not None:
                    t.pulse(math.radians(280.0), 0.0, kinds[n % 4])
                t.wait(1.2e-3)
            flip = 6 + 14 * math.sin(math.pi * (i + 0.5) / pulses) ** 2
            t.pulse(math.radians(flip), 0.0, EXCITE).wait(1.5e-3).sample()
            t.wait(4e-3).spoil()
    return mr.EPGSequence(t, states=1)


@pytest.mark.parametrize("device", DEVICES)
def test_a_fingerprint_gives_the_dipolar_relaxation_time(device):
    """T1, the semisolid pool's fraction and its T1D from an eighth of the lines of
    every image, on six coefficients: white matter within grey."""
    n, coefficients, coils = 32, 6, 6
    g = torch.Generator().manual_seed(1)
    at = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(at, at, indexing="ij")
    r = (x * x + y * y).sqrt()

    def two(white, grey):
        return torch.where(r < 0.55, white, grey).to(device)

    truth = {
        "T1": two(1000.0, 1500.0),
        "bound_fraction": two(0.14, 0.06),
        "bound_T1D": two(6.0, 1.5),
    }
    bounds = {"T1": (300, 4000), "bound_fraction": (5e-3, 0.35), "bound_T1D": (0.1, 30)}
    known = {"T2": two(70.0, 90.0), "bound_T2": T2_BOUND}
    known |= {"B1": (1 + 0.15 * x).to(device), "B0": (60 * y).to(device)}
    known |= {"bound_exchange": 30.0, "bound_T1": 600.0}

    def atoms(low, high):
        return low + (high - low) * torch.rand(400, generator=g)

    s = fingerprint()
    curves = s(
        T1=atoms(500, 3000),
        T2=atoms(50, 100),
        B1=atoms(0.85, 1.15),
        B0=atoms(-60, 60),
        bound_fraction=atoms(0.01, 0.25),
        bound_exchange=torch.full((400,), 30.0),
        bound_T1=torch.full((400,), 600.0),
        bound_T1D=atoms(0.3, 15),
        bound_T2=T2_BOUND,
    )
    basis = torch.linalg.svd(curves, full_matrices=False)[0][:, :coefficients]
    basis = basis.to(device)
    turns = 2 * math.pi * torch.arange(coils)[:, None, None] / coils
    c, d = torch.cos(turns), torch.sin(turns)
    maps = torch.exp(-((x - c) ** 2 + (y - d) ** 2) / 1.2) * torch.exp(
        1j * (x * c + y * d)
    )
    maps = (maps / maps.abs().square().sum(0).sqrt()).to(torch.complex64).to(device)
    lines = torch.zeros(s.tables.samples, n, n, device=device)
    for f in range(len(lines)):
        lines[f, (torch.arange(n // 8) * 8 + 3 * f) % n] = 1
    C = mr.Coils(maps, (coefficients, n, n))
    T = mr.Mix(basis, C.oshape, axis=1)
    E = mr.Sampling(lines, T.oshape) @ T @ mr.FFT(C.oshape, axes=(2, 3)) @ C

    M = s.operator((n, n), *truth, known=known, bounds=bounds)
    head = (r < 0.95).to(torch.complex64).to(device)
    images = M(M.initial(head, **truth))
    A = mr.Sampling(lines, T.oshape) @ mr.FFT(T.oshape, axes=(2, 3))
    data = A(maps[:, None] * images)
    noise = torch.randn(data.shape, dtype=data.dtype, generator=g).to(device) * lines
    noise *= 2e-3 * images.abs().max()
    data = data + noise

    M = s.operator((n, n), *truth, known=known, bounds=bounds, basis=basis.mT)
    start = M.initial(1.0, T1=1200.0, bound_fraction=0.1, bound_T1D=3.0).to(device)
    start, _ = mr.varpro(M, mr.cg(E.N, E.H(data), iters=30), start, iters=10)
    fit = mr.gauss_newton(E @ M, data, start, iters=12, cg_iters=30)
    assert (E(M(fit)) - data).norm() < 1.02 * noise.norm()
    got = M.split(fit)
    for where in (r < 0.45, (r > 0.65) & (r < 0.85)):
        where = where.to(device)
        for name, within in (
            ("T1", 0.01),
            ("bound_fraction", 0.01),
            ("bound_T1D", 0.03),
        ):
            want = float(truth[name][where].mean())
            assert float(got[name][where].mean()) == pytest.approx(want, rel=within)
