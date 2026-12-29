"""A phase, or known time courses, of every voxel beside a temporal basis."""

import copy
import math

import mrlang as mr
import pytest
import torch
from mrlang import _composed
from mrlang._linop import Blend

pytestmark = pytest.mark.skipif(
    _composed._library(torch.device("cpu")) is None, reason="no passes are built"
)


@pytest.fixture(params=["cpu"] + ["cuda"] * torch.cuda.is_available())
def device(request):
    return torch.device(request.param)


def noise(*shape, seed=0, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def orthonormal(rank, frames, turning, seed=4):
    kind = torch.complex64 if turning else torch.float32
    return torch.linalg.qr(noise(frames, rank, seed=seed, dtype=kind))[0].mT


def product(a, b):
    return complex((a.conj().cpu().to(torch.complex128) * b.cpu()).sum())


@pytest.mark.parametrize("K, J, count", [(1, 3, 4), (5, 17, 9), (64, 2, 5)])
@pytest.mark.parametrize("stored", [False, True], ids=["field", "weights"])
def test_the_matrix_of_a_voxel_is_that_of_its_place(device, K, J, count, stored):
    image, places = (2, 7, 43), (7, 43)
    nodes = noise(count, J, K, dtype=torch.complex128)
    x, y = noise(K, *image, seed=1).to(device), noise(J, *image, seed=2).to(device)
    if stored:
        h = noise(count, *places, seed=3)
        op = Blend(nodes, (K, *image), weights=h.to(device))
        D = torch.einsum("nzy,njk->zyjk", h.to(torch.complex128), nodes)
    else:  # a cubic is met exactly
        a = noise(4, J, K, dtype=torch.complex128)
        at = -1.0 + 0.5 * torch.arange(count, dtype=torch.float64)
        nodes = sum(a[i] * at[:, None, None] ** i for i in range(4))
        g = torch.Generator().manual_seed(5)
        field = -1 + 0.5 * (count - 1) * torch.rand(places, generator=g)
        op = Blend(nodes, (K, *image), field=field.to(device), first=-1.0, step=0.5)
        D = sum(a[i] * field.double()[..., None, None] ** i for i in range(4))
    right = torch.einsum("zyjk,kizy->jizy", D, x.cpu().to(torch.complex128))
    assert (op(x).cpu() - right).norm() < 2e-6 * right.norm()
    assert abs(product(y, op(x)) - product(op.H(y), x)) < 1e-5 * float(
        y.norm() * x.norm() * D.abs().max()
    )


FRAMES, SIZE = 24, (12, 14)
TIMES = torch.arange(1, FRAMES + 1) * 1.5e-3


def of_decays(rank, turning):
    decays = torch.exp(-TIMES * torch.linspace(5, 80, 60)[:, None])
    basis = torch.linalg.svd(decays, full_matrices=False)[2][:rank].contiguous()
    return basis * torch.exp(2j * math.pi * 30 * TIMES) if turning else basis


def encoding(kind, maps, basis, seed=6):
    g = torch.Generator().manual_seed(seed)
    if kind == "lines":
        mask = (torch.rand(FRAMES, SIZE[0], 1, generator=g) < 0.4).float()
        return mr.Sense(maps, mask=mask.to(maps.device), basis=basis)
    if kind == "every line":
        return mr.Sense(maps, basis=basis)
    if kind == "places":
        places = torch.randint(0, math.prod(SIZE), (FRAMES, 60), generator=g)
        return mr.Sense(maps, places=places.to(maps.device), basis=basis)
    traj = (torch.rand(FRAMES, 3, 40, 2, generator=g) - 0.5) * torch.tensor(SIZE)
    weights = torch.rand(FRAMES, 3, 40, generator=g).to(maps.device)
    traj = traj.to(maps.device)
    return mr.Sense(maps, traj=traj, weights=weights, basis=basis, tolerance=1e-6)


def field_map(low=-40.0, high=70.0):
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in SIZE), indexing="ij")
    f = torch.exp(-2 * (x - 0.3) ** 2 - y**2) + 0.3 * y
    f = (f - f.min()) / (f.max() - f.min())
    return low + (high - low) * f


@pytest.mark.parametrize("kind", ["lines", "every line", "places", "spokes"])
@pytest.mark.parametrize("turning", [False, True], ids=["real", "complex"])
def test_a_field_over_echoes_beside_a_basis(device, kind, turning):
    """Against every frame by itself: its image has the phase of its echo time."""
    basis = of_decays(3, turning)
    maps, x = noise(4, *SIZE, seed=1), noise(3, *SIZE, seed=2)
    f = field_map()
    E = encoding(kind, maps.to(device), basis.to(device))
    times = TIMES.reshape(FRAMES, *(1,) * (len(E.oshape) - 2)).to(device)
    A = mr.FieldCorrected(E, f.to(device), times)
    V = A._factors()[-1]
    assert isinstance(V, Blend)
    # Fewer images than frames, and than segments times coefficients would be.
    assert V.oshape[0] <= 12 < FRAMES
    phase = torch.exp(2j * math.pi * TIMES[:, None, None].double() * f)
    images = phase * torch.einsum("kt,kyx->tyx", basis.to(torch.complex64), x)
    one = encoding(kind, maps, torch.eye(FRAMES))
    right = one(images.to(torch.complex64))
    x = x.to(device)
    y = A(x)
    assert (y.cpu() - right).norm() < 3e-4 * right.norm()
    data = noise(*y.shape, seed=3).to(device)
    gap = product(data, y) - product(A.H(data), x)
    assert abs(gap) < 1e-4 * float(data.norm() * y.norm())
    normal = A.H(y)
    assert (A.N(x) - normal).norm() < 1e-3 * normal.norm()
    if not turning and kind == "spokes":  # the functions of the normal stay real
        from mrlang._nufft import _basis_is_real

        assert _basis_is_real(A._factors()[0].basis)


def test_a_few_echoes_are_encoded_as_they_are(device):
    basis = of_decays(3, False)[:, :6]
    maps, x = noise(4, *SIZE, seed=1), noise(3, *SIZE, seed=2).to(device)
    f = field_map(-400, 400).to(device)
    g = torch.Generator().manual_seed(1)
    mask = (torch.rand(6, SIZE[0], 1, generator=g) < 0.5).float().to(device)
    traj = (torch.rand(6, 90, 2, generator=g) - 0.5) * torch.tensor(SIZE)
    phase = torch.exp(2j * math.pi * TIMES[:6, None, None].to(device) * f)
    images = phase * torch.einsum("kt,kyx->tyx", basis.to(device) + 0j, x)
    places = torch.randint(0, math.prod(SIZE), (6, 60), generator=g).to(device)
    ways = {"mask": mask}, {"traj": traj.to(device), "tolerance": 1e-6}
    for how in (*ways, {"places": places}):
        E = mr.Sense(maps.to(device), basis=basis.to(device), **how)
        times = TIMES[:6].reshape(6, *(1,) * (len(E.oshape) - 2))
        A = mr.FieldCorrected(E, f, times)
        assert A._factors()[-1].oshape[0] == 6 or "places" in how
        right = mr.Sense(maps.to(device), basis=torch.eye(6).to(device), **how)(images)
        y = A(x)
        assert y.shape == right.shape
        assert (y - right).norm() < 3e-4 * right.norm()
        normal = A.H(y)
        assert (A.N(x) - normal).norm() < 1e-3 * normal.norm()


def test_known_time_courses_of_every_voxel(device):
    """Courses that are a few functions of time with maps of their own (a drift, a
    breath): segments beside a basis, as one operator with fewer images."""
    basis = orthonormal(4, FRAMES, True)
    t = torch.linspace(0, 1, FRAMES)
    b = torch.stack([torch.ones(FRAMES), torch.sin(9 * t), t]) + 0j
    c = noise(3, *SIZE, seed=5)
    maps, x = noise(4, *SIZE, seed=1), noise(4, *SIZE, seed=2)
    for kind in "lines", "spokes":
        E = encoding(kind, maps.to(device), basis.to(device))
        w = b.reshape(3, FRAMES, *(1,) * (len(E.oshape) - 2)).to(device)
        A = mr.Segmented(E, w, c.to(device))
        assert isinstance(A._factors()[-1], Blend)
        slow = mr.Segmented(E, w, c.to(device), form="chains")
        y, right = A(x.to(device)), slow(x.to(device))
        assert (y - right).norm() < 1e-4 * right.norm()
        z, right = A.N(x.to(device)), slow.N(x.to(device))
        assert (z - right).norm() < 1e-3 * right.norm()


def test_other_times_and_items_go_their_own_way(device):
    """Times within a readout are segments as before; items share a field."""
    basis, maps = orthonormal(3, FRAMES, False).to(device), noise(4, *SIZE).to(device)
    E = encoding("spokes", maps, basis)
    f = field_map().to(device)
    times = TIMES[:, None, None] + torch.linspace(0, 5e-3, 40)
    A = mr.FieldCorrected(E, f, times.to(device))
    assert not any(isinstance(g, Blend) for g in A._factors())
    mask = torch.ones(FRAMES, 1, SIZE[0], 1, device=device)
    E = mr.Sense(maps, (3, 2, *SIZE), mask=mask, basis=basis)
    A = mr.FieldCorrected(E, f, TIMES.reshape(-1, 1, 1, 1).to(device))
    assert isinstance(A._factors()[-1], Blend)
    x = noise(3, 2, *SIZE, seed=7).to(device)
    alone = mr.Sense(maps, mask=mask[:, 0], basis=basis)
    alone = mr.FieldCorrected(alone, f, TIMES.reshape(-1, 1, 1).to(device))
    y = A(x)
    for i in range(2):
        assert (y[:, :, i] - alone(x[:, i])).norm() < 1e-4 * y.norm()


def test_gradients_copies_and_batches(device):
    basis, maps = orthonormal(3, FRAMES, False).to(device), noise(4, *SIZE).to(device)
    E = encoding("lines", maps, basis)
    f, times = field_map().to(device), TIMES[:, None, None].to(device)
    A = mr.FieldCorrected(E, f, times)
    x = noise(3, *SIZE, seed=2).to(device).requires_grad_()
    y = A(x)
    data = noise(*y.shape, seed=8).to(device)
    (y - data).abs().square().sum().backward()
    right = 2 * A.H(y.detach() - data)
    assert (x.grad - right).norm() < 1e-4 * right.norm()
    again = copy.deepcopy(A)
    assert torch.equal(again(x.detach()), y.detach())
    recorded = maps.clone().requires_grad_()
    live = mr.FieldCorrected(encoding("lines", recorded, basis), f, times)
    (live(x.detach()) - data).abs().square().sum().backward()
    step = noise(*maps.shape, seed=9).to(device)

    def value(m):
        A = mr.FieldCorrected(encoding("lines", m, basis), f, times)
        return float((A(x.detach()) - data).abs().square().sum().double())

    # Quadratic in the maps: exact for a step of any length, and a long one is far
    # above what single precision rounds.
    slope = (value(maps + step) - value(maps - step)) / 2
    assert abs(product(recorded.grad, step).real - slope) < 1e-2 * abs(slope)


def test_a_field_that_is_known_over_an_object_alone(device):
    basis, maps = orthonormal(3, FRAMES, False).to(device), noise(4, *SIZE).to(device)
    E = encoding("lines", maps, basis)
    f, times = field_map(), TIMES[:, None, None].to(device)
    inside = f > 0
    wild = torch.where(inside, f, 1e5)
    A = mr.FieldCorrected(E, wild.to(device), times, mask=inside.to(device))
    B = mr.FieldCorrected(E, f.to(device), times)
    assert A._factors()[-1].oshape[0] <= B._factors()[-1].oshape[0]
    x = (noise(3, *SIZE, seed=2) * inside).to(device)
    assert (A(x) - B(x)).norm() < 3e-4 * B(x).norm()


def test_a_reconstruction_with_the_field_and_without(device):
    """Echoes of a spectrum in a drifting field: coefficients by CG."""
    n = 32
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij")
    body = (x**2 + y**2 < 0.8).float()
    basis = of_decays(3, False)
    truth = body * torch.exp(-TIMES[:, None, None] * (20 + 40 * (x > 0)))
    coefficients = torch.einsum("kt,tyx->kyx", basis, truth) + 0j
    f = 60 * torch.exp(-((x - 0.4) ** 2 + (y + 0.3) ** 2) / 0.2)
    maps = torch.stack(
        [torch.exp(-((x - a) ** 2 + (y - b) ** 2)) for a in (-1, 1) for b in (-1, 1)]
    )
    maps = (maps / maps.square().sum(0).sqrt() + 0j).contiguous()
    g = torch.Generator().manual_seed(0)
    mask = (torch.rand(FRAMES, n, 1, generator=g) < 0.4).float()
    phase = torch.exp(2j * math.pi * TIMES[:, None, None] * f)
    data = mask * torch.fft.fftshift(
        torch.fft.fft2(
            torch.fft.ifftshift(maps[:, None] * phase * truth, (-2, -1)), norm="ortho"
        ),
        (-2, -1),
    )
    E = mr.Sense(maps.to(device), mask=mask.to(device), basis=basis.to(device))
    A = mr.FieldCorrected(E, f.to(device), TIMES[:, None, None].to(device))
    data, right = data.to(torch.complex64).to(device), coefficients.to(device)
    errors = []
    for op in (A, E):
        found = mr.cg(op.N, op.H(data), iters=60)
        errors.append(float((found - right).norm() / right.norm()))
    assert errors[0] < 0.03 and errors[1] > 0.2, errors


@pytest.mark.parametrize("kind", ["lines", "spokes"])
def test_the_field_gets_a_gradient(device, kind):
    basis, maps = of_decays(3, False).to(device), noise(4, *SIZE, seed=1).to(device)
    E, x = encoding(kind, maps, basis), noise(3, *SIZE, seed=2).to(device)
    times = TIMES.reshape(FRAMES, *(1,) * (len(E.oshape) - 2)).to(device)
    data = noise(*E.oshape, seed=5).to(device)
    way = noise(*SIZE, seed=6, dtype=torch.float32).to(device)

    def loss(field):
        y = mr.FieldCorrected(E, field, times)(x)
        return (y.to(torch.complex128) * data.conj()).real.sum()

    field = field_map().to(device).requires_grad_()
    (grad,) = torch.autograd.grad(loss(field), field)
    f, h = field.detach(), 0.02
    slope = (loss(f + h * way) - loss(f - h * way)) / (2 * h)
    assert abs((grad * way).sum() - slope) < 5e-3 * abs(slope)


@pytest.mark.parametrize("terms", [1, FRAMES])
def test_segments_with_a_weight_that_is_the_same_for_every_frame(terms):
    """As many axes as the samples have, the first one that of the terms."""
    basis, maps = of_decays(3, False), noise(4, *SIZE, seed=1)
    E, x = encoding("lines", maps, basis), noise(3, *SIZE, seed=2)
    b = noise(terms, *(1,) * (len(E.oshape) - 2), seed=3)
    c = noise(terms, 1, *SIZE, seed=4)
    A = mr.Segmented(E, b, c)
    want = E((b.reshape(terms, 1, 1, 1) * c[:, 0, None]).sum(0) * x)
    assert (A(x) - want).norm() < 1e-5 * want.norm()
