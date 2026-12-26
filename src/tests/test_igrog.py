"""``tools.igrog``: samples moved to the grid, on the host and as a card would."""

import math

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _igrog, _runtime, tools

DEVICES = [
    d
    for d in ("cpu", "cuda")
    if (d == "cpu" or torch.cuda.is_available()) and _runtime.igrog_library(d)
]
pytestmark = pytest.mark.skipif(not DEVICES, reason="the module is not built")

COILS = 5


def scene(spatial, readouts=30, step=0.45, seed=0):
    """Coil images, their exact k-space at any trajectory, radial readouts
    that run off the grid, and a calibration."""
    g = torch.Generator().manual_seed(seed)
    d = len(spatial)
    axes = [torch.arange(n, dtype=torch.float64) - n // 2 for n in spatial]
    at = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
    n = torch.tensor(spatial, dtype=torch.float64)
    x = torch.exp(-(at / (0.3 * n)).square().sum(-1))
    centres = (torch.rand(COILS, d, generator=g, dtype=torch.float64) - 0.5) * n
    phase = 2 * math.pi * torch.rand(COILS, generator=g, dtype=torch.float64)
    maps = []
    for c, a in zip(centres, phase, strict=True):
        size = torch.exp(-((at - c) / (0.4 * n)).square().sum(-1))
        maps.append(torch.polar(size, a.expand(size.shape)))
    maps = torch.stack(maps)
    images = (maps * x).reshape(COILS, -1)
    where = (at / n).flip(-1).reshape(-1, d)

    def kspace(k):
        flat = k.reshape(-1, d).double()
        turns = (where @ some.T for some in flat.split(500))
        parts = [images @ torch.exp(-2j * math.pi * t) for t in turns]
        return torch.cat(parts, 1).reshape(COILS, *k.shape[:-1]).to(torch.complex64)

    along = torch.randn(readouts, d, generator=g)
    along /= along.norm(dim=-1, keepdim=True)
    r = torch.arange(-max(spatial) / 2 - 2, max(spatial) / 2 + 2, step)
    traj = along[:, None] * r[:, None]
    c = torch.arange(-6.0, 6.0)
    calib = kspace(torch.stack(torch.meshgrid(*[c] * d, indexing="ij"), -1).flip(-1))
    return maps.to(torch.complex64), x, kspace, traj, calib


def reference(y, traj, spatial, calib, lam=1e-3, upsample=8, how="cubic"):
    """The same kernels in double precision, a sample at a time, for three
    neighbours: the correlation interpolated from a table of all its nodes by a
    ``cubic``, or from a ``few`` of them, or ``exact``, as it is."""
    d, P = traj.shape[-1], traj.shape[-2]
    axes = tuple(range(1, d + 1))
    m = torch.fft.ifftshift(calib.to(torch.complex128), dim=axes)
    m = torch.fft.fftshift(torch.fft.ifftn(m, dim=axes, norm="forward"), dim=axes)
    size = calib.shape[1]
    r = torch.arange(size, dtype=torch.float64) - size // 2
    r = torch.stack(torch.meshgrid(*[r] * d, indexing="ij"), -1).reshape(-1, d).flip(-1)
    m = m.reshape(COILS, -1)

    def Q(where):
        """At one displacement: a cubic along all axes or, of a few nodes, along each
        in turn with a line along the others, less what is counted more than once."""
        if how == "exact":
            return (m * torch.exp(-2j * math.pi * (r @ where) / size)) @ m.mH
        u = where * upsample
        f = u.floor()
        nodes, weights = [], []
        for t, base in zip(u - f, f, strict=True):
            w = [-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2]
            w += [-(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6]
            nodes.append((base + torch.arange(-1, 3)) / upsample)
            weights.append(torch.stack([*w, 0 * t, 1 - t, t, 0 * t]).view(2, 4))
        # Each is a product over the axes, and so is a phase.
        cubic, line = [], []
        for a in range(d):
            turns = torch.exp(-2j * math.pi * torch.outer(r[:, a], nodes[a]) / size)
            both = turns @ weights[a].to(turns.dtype).T
            cubic.append(both[:, 0])
            line.append(both[:, 1])
        if how == "cubic":
            return (m * math.prod(cubic)) @ m.mH
        out = (1 - d) * math.prod(line)
        for a in range(d):
            out = out + math.prod([*line[:a], cubic[a], *line[a + 1 :]])
        return (m * out) @ m.mH

    k = traj.double()
    n = torch.tensor(spatial[::-1])
    values = torch.zeros((COILS, *traj.shape[:-1]), dtype=torch.complex128)
    places = torch.full(traj.shape[:-1], -1)
    noise = torch.zeros(traj.shape[:-1], dtype=torch.float64)
    for s in range(len(traj)):
        for j in range(P):
            to = k[s, j].round()
            if not bool(((to >= -(n // 2)) & (to <= n - n // 2 - 1)).all()):
                continue
            place = 0
            for a in reversed(range(d)):
                place = place * int(n[a]) + int(to[a]) + int(n[a]) // 2
            js = min(max(j - 1, 0), P - 3) + torch.arange(3)
            off = k[s, js] - to
            A = torch.cat([torch.cat([Q(a - b) for b in off], 1) for a in off])
            B = torch.cat([Q(a) for a in off])
            A += lam * A.diagonal().real.mean() * torch.eye(len(A))
            X = torch.linalg.solve(A, B)
            values[:, s, j] = X.mH @ y[:, s, js].T.reshape(-1).to(X.dtype)
            places[s, j], noise[s, j] = place, X.abs().square().sum() / COILS
    return values, places, noise


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(20, 20), (12, 15, 10)])
@pytest.mark.parametrize("few", [False, True])
def test_the_kernels_are_those_of_the_formula(device, spatial, few, monkeypatch):
    monkeypatch.setattr(_igrog, "_FEW", few)
    _, _, kspace, traj, calib = scene(spatial, readouts=3)
    y = kspace(traj)
    values, places, noise = reference(
        y, traj, spatial, calib, how="few" if few else "cubic"
    )
    g = tools.igrog(y, traj, spatial, calib, spacing=None, device=device)
    assert torch.equal(g.places.long(), places)
    assert (places < 0).any() and (places >= 0).any()
    assert (g.samples - values).norm() < 2e-5 * values.norm()
    assert (g.noise - noise).norm() < 1e-3 * noise.norm()


@pytest.mark.parametrize("spatial", [(32, 32), (18, 20, 17)])
@pytest.mark.parametrize("spacing", [1.0, None])
def test_equal_to_bartorch(spatial, spacing, monkeypatch):
    theirs = pytest.importorskip("bartorch.tools._igrog")
    monkeypatch.setattr(_igrog, "_FEW", False)  # theirs reads all nodes
    _, _, kspace, traj, calib = scene(spatial)
    y = kspace(traj)
    noise = torch.randn(y.shape, dtype=torch.complex64)
    more = dict(spacing=spacing)
    b = theirs.igrog(y, traj, spatial, calib, also=[noise], **more)
    g = tools.igrog(torch.stack([y, noise], 1), traj, spatial, calib, **more)
    inside = g.places >= 0
    assert torch.equal(g.places[inside].long(), b.index)
    for ours, other, tol in [
        (g.samples[:, 0][:, inside], b.values, 2e-5),
        (g.samples[:, 1][:, inside], b.also[0], 2e-3),
        (g.noise[inside], b.noise, 1e-3),
        (g.weights()[inside], b.weights(), 1e-3),
    ]:
        assert (ours - other).norm() < tol * other.norm()


@pytest.mark.parametrize("spatial", [(20, 20), (12, 15, 10)])
def test_half_of_the_nodes_are_right_to_the_same_order(spatial, monkeypatch):
    """Against the kernels made without a table, on samples of noise, where the
    table's spacing shows most."""
    _, _, _, traj, calib = scene(spatial, readouts=3)
    generator = torch.Generator().manual_seed(4)
    y = torch.randn(COILS, *traj.shape[:-1], dtype=torch.complex64, generator=generator)
    want, places, _ = reference(y, traj, spatial, calib, how="exact")
    off = []
    for few in (False, True):
        monkeypatch.setattr(_igrog, "_FEW", few)
        got = tools.igrog(y, traj, spatial, calib, spacing=None).samples
        off.append(float((got - want).norm() / want.norm()))
    assert off[0] < 2e-2 and off[1] < 1.3 * off[0]


@pytest.mark.parametrize("device", DEVICES)
def test_the_samples_are_the_grids_own(device):
    spatial = (32, 32)
    _, _, kspace, traj, calib = scene(spatial)
    y = kspace(traj)
    g = tools.igrog(y, traj, spatial, calib, lam=1e-6, device=device)
    inside = g.places >= 0
    at = g.places[inside]
    k = torch.stack([at % 32 - 16, at // 32 - 16], -1)
    truth = kspace(k)
    off = (g.samples[:, inside] - truth).norm() / truth.norm()
    left = (y[:, inside] - truth).norm() / truth.norm()  # moved without a kernel
    assert off < 0.02 and off < left / 5
    assert not g.samples[:, ~inside].any() and not g.noise[~inside].any()
    w = g.weights()
    assert not w[~inside].any() and abs(float(w[inside].square().mean()) - 1) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_each_readout_takes_its_groups_calibration(device):
    spatial = (24, 24)
    _, _, kspace, traj, calib = scene(spatial, readouts=8)
    _, _, _, _, other = scene(spatial, readouts=8, seed=5)
    y, traj = kspace(traj).unflatten(1, (4, 2)), traj.unflatten(0, (4, 2))
    group = torch.tensor([0, 1, 1, 0])  # a number a frame
    both = tools.igrog(
        y, traj, spatial, [calib, other], group=group, device=device, batch=200
    )
    for one, c in enumerate((calib, other)):
        alone = tools.igrog(y, traj, spatial, c, device=device)
        mine = group == one
        assert torch.equal(both.samples[:, mine], alone.samples[:, mine])
        assert torch.equal(both.noise[mine], alone.noise[mine])
    assert torch.equal(both.places, alone.places)


@pytest.mark.parametrize("readouts", [2, 40])
def test_in_place_and_by_one_thread(readouts):
    """Readouts shared among the threads, or the samples of each."""
    spatial = (32, 32)
    _, _, kspace, traj, calib = scene(spatial, readouts=readouts)
    y = kspace(traj)
    g = tools.igrog(y, traj, spatial, calib)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = tools.igrog(y, traj, spatial, calib)
    finally:
        torch.set_num_threads(threads)
    assert (one.samples - g.samples).norm() < 1e-5 * g.samples.norm()
    out = tools.igrog(y, traj, spatial, calib, out=y)
    assert out.samples is y and torch.equal(y, g.samples)


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    return card_on_host.build("igrog", tmp_path_factory.mktemp("igrog"))


@pytest.mark.parametrize("spatial", [(16, 16), (8, 9, 7)])
@pytest.mark.parametrize("few", [False, True])
def test_as_a_card_runs_it(spatial, few, card, monkeypatch):
    monkeypatch.setattr(_igrog, "_FEW", few)
    _, _, kspace, traj, calib = scene(spatial, readouts=2, step=0.8)
    y = torch.stack([kspace(traj), torch.randn(COILS, *traj.shape[:-1]) + 0j], 1)
    host = tools.igrog(y, traj, spatial, calib)

    def run(kind, stream, **given):
        given["rows"] = None
        given["arc"] = arc = _igrog._lengths(given["traj"])  # noqa: F841
        for k, v in given.items():
            given[k] = v.data_ptr() if isinstance(v, torch.Tensor) else v
        held = _igrog._Problem(**given)
        assert card(_igrog.ctypes.byref(held), None) == 0

    monkeypatch.setattr(_igrog, "_run", run)
    g = tools.igrog(y, traj, spatial, calib)
    assert torch.equal(g.places, host.places)
    # From few nodes the weights cancel in part, and the two add up in another order.
    for e, tol in ((0, 4e-5 if few else 2e-5), (1, 1e-3)):
        a, b = g.samples[:, e], host.samples[:, e]
        assert (a - b).norm() < tol * b.norm()
    assert (g.noise - host.noise).norm() < 1e-3 * host.noise.norm()
    with pytest.raises(ValueError, match="cells apart"):
        tools.igrog(y, 6 * traj, (100,) * len(spatial), calib)


def test_what_cannot_be_done_says_so():
    spatial = (32, 32)
    _, _, kspace, traj, calib = scene(spatial, readouts=4)
    y = kspace(traj)
    with pytest.raises(ValueError, match=r"apart along an axis.* 3\.75"):
        tools.igrog(y, 8 * traj, (300, 300), calib, spacing=None)
    broken = traj.clone()
    broken[1, 7] = math.nan
    with pytest.raises(ValueError, match="apart"):
        tools.igrog(y, broken, spatial, calib, spacing=None)
    with pytest.raises(RuntimeError, match="definite"):
        tools.igrog(y, traj, spatial, 0 * calib)
    with pytest.raises(ValueError, match="sources"):
        tools.igrog(y, traj, spatial, calib, sources=17)
    with pytest.raises(ValueError, match="group"):
        tools.igrog(y, traj, spatial, [calib, calib])
    with pytest.raises(ValueError, match="calibration"):
        tools.igrog(y, traj, spatial, calib[:3])


@pytest.mark.parametrize("device", DEVICES)
def test_with_a_basis_and_the_coils_of_nlinv(device):
    """From the data alone to coefficient images: coils and calibration from
    the centre, the samples on the grid, the coils never written out."""
    n, frames, rank = 32, 12, 2
    maps, x, kspace, traj, _ = scene((n, n), readouts=frames * 8, step=0.5)
    t = torch.linspace(0, 1, frames)
    basis = torch.linalg.qr(torch.stack([torch.ones(frames), t], 1)).Q.T.contiguous()
    fade = 1 - 0.5 * t
    y = kspace(traj).unflatten(1, (frames, 8)) * fade[:, None, None]
    traj = traj.unflatten(0, (frames, 8))
    y, traj, basis = y.to(device), traj.to(device), basis.to(device)
    density = traj.norm(dim=-1).clamp(min=0.25)

    fit = tools.nlinv(y.flatten(1), (n, n), traj.flatten(0, 2), iters=10)
    coils = fit.coils()
    calib = tools.calibration(y, traj, 16, density)
    g = tools.igrog(y, traj, (n, n), calib)
    w = g.weights()
    A = mr.Sense(coils, (rank, n, n), places=g.places, weights=w, basis=basis)
    b = A.H(g.samples * w)
    lam = 1e-3 * float(mr.max_eig(A.N, b))
    ours = mr.cg(A.N, b, iters=40, lam=lam)

    E = mr.Sense(coils, (rank, n, n), traj=traj, basis=basis)
    b = E.H(y)
    lam = 1e-3 * float(mr.max_eig(E.N, b))
    along = mr.cg(E.N, b, iters=40, lam=lam)
    shown = along.abs().sum(0) > 0.1 * along.abs().sum(0).max()
    assert ((ours - along) * shown).norm() < 0.05 * (along * shown).norm()
