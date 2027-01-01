"""Matching with a dictionary, against scoring every atom in PyTorch."""

import math

import mrlang as mr
import pytest
import torch
from equations_on_host import card  # noqa: F401
from mrlang import _dictionary, _equation, _formula

WHERE = ["cpu", "card on host", "card on host, searched"] + [
    "cuda"
] * torch.cuda.is_available()
KINDS = {  # of the image and of the atoms
    "real": (torch.float32, torch.float32),
    "complex": (torch.complex64, torch.float32),
    "complex atoms": (torch.complex64, torch.complex64),
    "double": (torch.complex128, torch.float64),
    "double, complex atoms": (torch.complex128, torch.complex128),
}


@pytest.fixture(params=WHERE)
def device(request, monkeypatch):
    if request.param.startswith("card on host"):
        run = request.getfixturevalue("card")
        monkeypatch.setattr(_formula, "_start", lambda kind: run)
        monkeypatch.setattr(_formula, "_by_input", lambda device: True)
        if "searched" in request.param:  # small dictionaries would not be
            monkeypatch.setattr(_equation.Nearest, "whole", -1)
        return torch.device("cpu")
    return torch.device(request.param)


def decays(count, K, dtype=torch.float32, seed=0):
    """Signals that lie on a surface, as those of a sequence do, in no order: sums of
    two decays, and complex ones that turn as well."""
    g = torch.Generator().manual_seed(seed)
    rates = 0.05 + torch.rand(count, 3, dtype=torch.float64, generator=g)
    t = torch.arange(1, K + 1, dtype=torch.float64) * 4 / K
    out = torch.exp(-rates[:, :1] * t) - 1.5 * torch.exp(-3 * rates[:, 1:2] * t)
    if dtype.is_complex:
        out = out * torch.exp(1j * rates[:, 2:] * t)
    return (out * (0.1 + rates[:, :1])).to(dtype)


def image(atoms, space, dtype, noise=0.1, seed=1):
    """Atoms times numbers of any phase, and noise: ``(K, *space)``, and which."""
    g = torch.Generator().manual_seed(seed)
    n, K = math.prod(space), atoms.shape[1]
    which = torch.randint(0, len(atoms), (n,), generator=g)
    wide = torch.complex128 if dtype.is_complex else torch.float64
    scale = torch.randn(n, dtype=wide, generator=g)
    x = atoms[which].to(wide) * scale[:, None]
    x = x + noise * x.abs().mean() * torch.randn(n, K, dtype=wide, generator=g)
    x = x.mT.reshape(K, *space).to(dtype).contiguous()
    return x, which.view(space), scale.view(space)


def scores(x, atoms):
    """``|<d, s>| / (||d|| ||s||)`` of every voxel of ``(K, ...)`` and every atom."""
    wide = torch.complex128 if x.is_complex() else torch.float64
    s, d = x.flatten(1).mT.to(wide), atoms.to(wide)
    s = s / s.norm(dim=1, keepdim=True).clamp(min=1e-300)
    return (s @ (d / d.norm(dim=1, keepdim=True)).mH).abs()


def off(x, atoms, found):
    """By how much the score of what was found is below the best one."""
    each = scores(x.cpu(), atoms)
    at = found.index.cpu().flatten().long()
    return float((each.amax(1) - each.gather(1, at[:, None])[:, 0]).max())


def scale_of(x, atoms, index):
    d = atoms[index.flatten().long()].to(x.dtype).mT.view(x.shape)
    return (d.conj() * x).sum(0) / d.abs().square().sum(0)


def close(a, b, within):
    return float((a - b).norm()) <= within * float(b.norm())


@pytest.mark.parametrize("K", [1, 5, 10, 48])
@pytest.mark.parametrize("kind", KINDS)
def test_the_best_of_all_atoms(kind, K, device):
    images, numbers = KINDS[kind]
    step = torch.finfo(images).eps
    for count, voxels in ((1, 3), (63, 131), (3000, 257)):
        atoms = decays(count, K, numbers)
        x, *_ = image(atoms, (voxels,), images)
        found = mr.Dictionary(atoms).match(x.to(device))
        assert found.index.dtype == torch.int32 and found.values is None
        assert off(x, atoms, found) <= 8 * (K + 4) * step
        want = scale_of(x, atoms, found.index.cpu())
        assert close(found.scale.cpu(), want, 1e2 * step)


@pytest.mark.parametrize("noise", [0.0, 0.03, 0.5, 30.0])
@pytest.mark.parametrize("numbers", [torch.float32, torch.complex64])
def test_atoms_left_out_do_not_change_the_answer(numbers, noise, device, monkeypatch):
    atoms = decays(20000, 6, numbers)
    x, *_ = image(atoms, (500,), torch.complex64, noise)
    d, x = mr.Dictionary(atoms), x.to(device)
    few = d.match(x).index
    monkeypatch.setattr(_equation.Nearest, "whole", 1)
    assert torch.equal(d.match(x).index, few)


@pytest.mark.parametrize("kind", KINDS)
def test_images_in_double_precision_are_scored_in_it(kind, device):
    """Two scores that are the same in single precision."""
    numbers = KINDS[kind][1]
    images = torch.float64 if kind == "real" else torch.complex128
    d = mr.Dictionary(torch.eye(2, dtype=numbers))
    by = torch.tensor([1.0] if kind == "real" else [1, 1j], dtype=images)
    for better in (0, 1):
        x = torch.ones(2, 5, 1, dtype=images)
        x[better] += 2.0**-30
        x = (x * by).contiguous().to(device)
        assert (d.match(x).index == better).all()
        onto = d.project(x.clone())
        assert torch.equal(onto[better], x[better]) and not onto[1 - better].any()


@pytest.mark.parametrize("whole", [1, 0])
@pytest.mark.parametrize("norms", ["one", "any"])
@pytest.mark.parametrize("numbers", [torch.float64, torch.complex128])
def test_atoms_that_single_precision_cannot_tell_apart(
    numbers, norms, whole, device, monkeypatch
):
    """Many within 1e-9 to 1e-6 of one another, of voxels of any size."""
    if whole:
        monkeypatch.setattr(_equation.Nearest, "whole", 1)
    g = torch.Generator().manual_seed(5)
    atoms = decays(40, 5, numbers).repeat_interleave(50, 0)
    near = 10 ** (-9 + 3 * torch.rand(len(atoms), 1, dtype=torch.float64, generator=g))
    atoms = atoms + near * torch.randn(atoms.shape, dtype=numbers, generator=g)
    x, *_ = image(atoms, (150,), torch.complex128, noise=1e-7)
    x = x * 10 ** (torch.linspace(-60, 60, 150, dtype=torch.float64))
    d = mr.Dictionary(atoms)
    if norms == "any":  # no dictionary has such rows, but an equation may
        d._unit = d._unit * (torch.rand(len(atoms), 1, generator=g) * 1e-30)
    each = (x.mT.to(torch.complex128) @ d._unit.mH.to(torch.complex128)).abs()
    best = each.amax(1)
    got = each.gather(1, d.match(x.to(device)).index.cpu().long()[:, None])[:, 0]
    assert ((best - got) <= 1e-14 * best).all()
    # And which single precision says is another one, mostly.
    single = d.match((x / x.abs().amax(0)).to(torch.complex64).to(device)).index.cpu()
    lost = best - each.gather(1, single.long()[:, None])[:, 0]
    assert norms == "any" or (lost > 1e-14 * best).float().mean() > 0.2


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_follows_pytorchs_default_precision(kind, device):
    images, numbers = KINDS[kind]
    atoms = decays(300, 5, numbers)
    x, *_ = image(atoms, (40,), images)
    t = image(atoms, (40,), images, seed=2)[0]

    def all_of_it():
        d = mr.Dictionary(atoms)
        prior = mr.priors.InDictionary(d)
        v, change = x.to(device).clone().requires_grad_(), t.to(device)
        y = prior.prox(v, 1.0)
        (back,) = torch.autograd.grad(y, v, change)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(x.to(device), change)
            along = torch.autograd.forward_ad.unpack_dual(prior.prox(dual, 1.0)).tangent
        found, onto = d.match(x.to(device)), d.project(x.to(device).clone())
        return found.index, found.scale, onto, y.detach(), along.clone(), back

    want, default = all_of_it(), torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        got = all_of_it()
    finally:
        torch.set_default_dtype(default)
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)


def test_atoms_in_no_groups(device):
    """Signals all over space, of which no bound leaves any out."""
    g = torch.Generator().manual_seed(3)
    atoms = torch.randn(5000, 8, dtype=torch.complex64, generator=g)
    x = torch.randn(8, 300, dtype=torch.complex64, generator=g)
    assert off(x, atoms, mr.Dictionary(atoms).match(x.to(device))) < 1e-5


@pytest.mark.parametrize("space", [(7, 9), (4, 5, 6)])
def test_any_axis(space, device):
    atoms = decays(400, 5)
    x, *_ = image(atoms, space, torch.complex64)
    d = mr.Dictionary(atoms, torch.arange(800.0).view(400, 2))
    want, made = d.match(x.to(device)), d.project(x.to(device, copy=True))
    for axis in range(-1, x.dim()):
        turned = x.movedim(0, axis).clone(memory_format=torch.contiguous_format)
        turned = turned.to(device)
        got = d.match(turned, axis=axis)
        for a, b in zip(got, want, strict=True):
            assert torch.equal(a, b)
        assert torch.equal(d.project(turned, axis).movedim(axis, 0), made)


def test_axes_in_another_order():
    """As a solver may keep its arrays."""
    atoms = decays(400, 5)
    x, *_ = image(atoms, (4, 6), torch.complex64)
    prior = mr.priors.InDictionary(mr.Dictionary(atoms))
    want = prior.prox(x.clone(), 1.0)
    for order in ((1, 2, 0), (2, 0, 1), (1, 0, 2)):
        turned = x.permute(order).clone(memory_format=torch.contiguous_format)
        assert torch.equal(prior.moved(order).prox(turned, 1.0), want.permute(order))


def test_known_atoms_are_recovered(device):
    atoms = decays(3000, 8)
    values = torch.rand(3000, 2, generator=torch.Generator().manual_seed(2))
    x, which, scale = image(atoms, (20, 20), torch.complex64, noise=0.0)
    turn = 1j * torch.exp(1e-3j * torch.arange(20)).to(torch.complex64)
    found = mr.Dictionary(atoms, values).match((x * turn).to(device))
    assert (found.index.cpu() == which).float().mean() > 0.99  # some are nearly equal
    assert close(found.scale.cpu(), scale * turn, 1e-2)
    assert torch.equal(found.values.cpu(), values[found.index.cpu().long()].movedim(-1, 0))  # fmt: skip # noqa: E501


def test_zeros_equal_atoms_and_small_images(device):
    atoms = decays(300, 5)
    atoms = torch.cat([atoms, atoms.flip(0), -2 * atoms])
    x, *_ = image(atoms, (100,), torch.complex64)
    d = mr.Dictionary(atoms)
    x[:, 7] = 0
    found = d.match(x.to(device))
    assert found.index[7] == 0 and found.scale[7] == 0
    assert found.index.max() < 300  # of equal ones the first
    for by in (1e-20, 1e-36, 1e15):
        assert torch.equal(d.match((by * x).to(device)).index, found.index)
    x[2, 9] = torch.nan
    index = d.match(x.to(device)).index
    assert index[9] == 0 and torch.equal(index[10:], found.index[10:])
    assert d.match(x[:, :0].to(device)).index.shape == (0,)


@pytest.mark.parametrize("numbers", [torch.float32, torch.complex64])
def test_the_projection(numbers, device):
    atoms = decays(500, 6, numbers)
    x, *_ = image(atoms, (9, 11), torch.complex64)
    prior = mr.priors.InDictionary(mr.Dictionary(atoms))
    found = prior.dictionary.match(x.to(device))
    want = atoms[found.index.cpu().long()].movedim(-1, 0) * found.scale.cpu()
    v = x.to(device, copy=True)
    once = prior.prox(v, 0.3)
    assert once.data_ptr() == v.data_ptr()
    assert close(once.cpu(), want, 1e-5)
    assert close(prior.prox(once.clone(), 0.3), once, 1e-6)
    assert prior(once) == 0 and prior(x.to(device)) == torch.inf
    # What is not one piece of memory.
    wide = torch.zeros(6, 9, 22, dtype=x.dtype, device=device)
    wide[..., ::2] = x.to(device)
    assert torch.equal(prior.prox(wide[..., ::2], 1.0), once)
    assert torch.equal(wide[..., ::2], once) and not wide[..., 1::2].any()


@pytest.mark.parametrize("numbers", [torch.float64, torch.complex128])
def test_the_derivative_is_that_with_the_atom_as_it_is(numbers, device):
    atoms = decays(300, 4, numbers)
    x, *_ = image(atoms, (2, 3), torch.complex128, noise=0.02)
    # With few atoms far apart no step of the check changes the best one.
    prior = mr.priors.InDictionary(mr.Dictionary(atoms[:12]), axis=-1)
    v = x.movedim(0, -1).contiguous().to(device).requires_grad_()

    def step(v):
        return prior.prox(v, 1.0)

    before = v.detach().clone()
    assert torch.equal(step(v).detach(), prior.prox(before.clone(), 1.0))
    assert torch.equal(v.detach(), before)
    how = {"check_forward_ad": True}
    assert torch.autograd.gradcheck(step, v, **how)
    assert torch.autograd.gradgradcheck(step, v)


def test_what_is_refused(device):
    atoms = decays(100, 4)
    for bad in (0.0, torch.nan, torch.inf):
        wrong = atoms.clone()
        wrong[70] = bad
        with pytest.raises(ValueError, match="atom 70"):
            mr.Dictionary(wrong)
    with pytest.raises(ValueError, match="n_atoms"):
        mr.Dictionary(atoms[0])
    with pytest.raises(ValueError, match="a row for each"):
        mr.Dictionary(atoms, torch.zeros(99, 2))
    x = torch.ones(4, 3, device=device)
    with pytest.raises(ValueError, match="real atoms"):
        mr.Dictionary(atoms.to(torch.complex64)).match(x)
    with pytest.raises(ValueError, match="axis 1"):
        mr.Dictionary(atoms).match(x, axis=1)
    with pytest.raises(TypeError, match="precision"):
        mr.Dictionary(atoms).match(x.half())


@pytest.mark.skipif(not hasattr(torch, "profiler"), reason="no profiler")
def test_the_prior_takes_no_memory_the_size_of_the_image():
    atoms = decays(200, 5)
    x, *_ = image(atoms, (64, 64), torch.complex64)
    prior = mr.priors.InDictionary(mr.Dictionary(atoms))
    prior.prox(x.clone(), 1.0)  # which makes the dictionary's tables
    with torch.profiler.profile(profile_memory=True) as seen:
        prior.prox(x, 1.0)
    taken = [e.cpu_memory_usage for e in seen.events()]
    assert max(taken, default=0) < 64 * 64


def test_a_projection_is_in_the_set_where_atoms_are_equal_but_for_rounding():
    g = torch.Generator().manual_seed(3)
    a, by = torch.randn(2, 200, 4, dtype=torch.float64, generator=g)
    a /= a.norm(dim=1, keepdim=True)
    near = a + 2e-4 * by / by.norm(dim=1, keepdim=True)
    prior = mr.priors.InDictionary(mr.Dictionary(torch.cat([a, near]).float()))
    x = prior.prox(torch.randn(4, 50, 40, dtype=torch.complex64, generator=g), 1.0)
    assert prior(x) == 0
    off = torch.randn_like(x)
    assert prior(x + 0.02 * x.norm() / off.norm() * off) == torch.inf
    # What another choice among such atoms gives is in the set as well.
    other = mr.Dictionary(near.float()).project(x.clone())
    assert (other - x).norm() > 1e-4 * x.norm()
    assert prior(other) == 0


def test_a_reconstruction_with_the_prior():
    """Fingerprinting in small: an undersampled image series through a basis, whose
    images and maps come out better with the prior."""
    K, n, frames = 4, 24, 40
    t = torch.arange(1, frames + 1) * 0.05
    rates = torch.linspace(0.3, 6, 400)
    signals = 1 - 1.8 * torch.exp(-rates[:, None] * t)
    basis = torch.linalg.svd(signals, full_matrices=False)[2][:K]
    d = mr.Dictionary(signals @ basis.mT, rates[:, None])
    g = torch.Generator().manual_seed(0)
    which = torch.randint(0, 400, (3, 3), generator=g)
    which = which.repeat_interleave(8, 0).repeat_interleave(8, 1)
    phase = torch.exp(1j * torch.linspace(-2, 2, n)).to(torch.complex64)
    truth = d.atoms[which].movedim(-1, 0) * phase
    maps = torch.randn(3, 4, 4, dtype=torch.complex64, generator=g)
    maps = torch.nn.functional.interpolate(
        torch.view_as_real(maps).movedim(-1, 1), (n, n), mode="bicubic"
    )
    maps = torch.view_as_complex(maps.movedim(1, -1).contiguous())
    lines = torch.rand(frames, n, 1, generator=g) < 0.12
    A = mr.Sense(maps, basis=basis.to(torch.complex64), mask=lines.expand(-1, -1, n))
    b = A.H(A(truth))
    top = mr.max_eig(A.N, torch.randn_like(truth), iters=40)
    start = mr.cg(A.N, b, iters=8)
    prior = mr.priors.InDictionary(d)
    x = mr.fista(A.N, b, prior, x0=start, iters=60, step=0.95 / top)

    def wrong(x):
        got = d.match(x).values[0]
        return float((got - rates[which]).abs().div(rates[which]).mean())

    assert wrong(x) < 0.5 * wrong(start)
    assert (x - truth).norm() < 0.2 * (start - truth).norm()
    assert prior(x) == 0


def test_images_in_double_precision_in_parts(monkeypatch):
    atoms = decays(300, 4, torch.complex128)
    d, x = mr.Dictionary(atoms), image(atoms, (6, 7, 5), torch.complex128)[0]
    for axis in range(4):
        v = x.movedim(0, axis).contiguous()
        whole = d.match(v, axis), d.project(v.clone(), axis)
        for some in (4, 11, 40):
            with monkeypatch.context() as m:
                m.setattr(_dictionary, "_VOXELS", some)
                parts = d.match(v, axis), d.project(v.clone(), axis)
            # PyTorch rounds the ends of rows in another way.
            assert close(parts[0].scale, whole[0].scale, 1e-15)
            assert close(parts[1], whole[1], 1e-15)
    none = torch.empty(4, 0, 3, dtype=torch.complex128)
    assert d.match(none).index.shape == (0, 3) and d.project(none).shape == none.shape


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_cones_must_not_hide_the_longer_row(device, dtype):
    # The compiler recognizes argmax on general rows, too. The farther
    # direction wins because its first component is just a little longer.
    rows = torch.tensor([[1.0, 0.0], [1 + 1e-7, 7e-4]], dtype=dtype)
    rows = rows.repeat_interleave(64, dim=0)
    x = torch.tensor([[1.0, -0.5], [0.0, 0.0]], dtype=dtype, device=device)

    def equation(s):
        return (s @ rows.mH).abs().argmax(-1, keepdim=True)

    expected = equation(x.T.cpu()).flatten()
    assert expected.tolist() == [64, 64]
    compiled = _formula.Along(equation)
    result = torch.empty(2, dtype=torch.float32, device=device)
    compiled.run(_formula.SIGNAL, x, 0, y=(result,))
    assert torch.equal(result.cpu(), expected)
    (search,) = compiled._tables
    assert isinstance(search, _equation.Nearest)
    # Both the CPU and the mixed-width card packing must request all rows.
    for together in (False, True):
        _, how = search.on(torch.device("cpu"), together)
        assert how == 1
        # A genuinely normalized table must still admit the search.
        normalized = rows / rows.norm(dim=1, keepdim=True)
        other = _equation.Nearest(normalized, False, True)
        _, how = other.on(torch.device("cpu"), together)
        assert how != 1


def test_nearly_parallel_atoms_cover_their_full_angle():
    # In 511 dimensions, accumulating the cosine in double can underestimate
    # a group radius of 1e-7 radians by 20%. Check both sides of the bisector.
    n = 511
    pair = torch.ones(2, n, dtype=torch.float64)
    pair[0, 0] += 1e-7 * math.sqrt(n)
    pair[1, 0] -= 1e-7 * math.sqrt(n)
    pair /= pair.norm(dim=1, keepdim=True)
    center = torch.ones(n, dtype=torch.float64) / math.sqrt(n)
    tangent = torch.zeros_like(center)
    tangent[0] = 1
    tangent -= center * center[0]
    tangent /= tangent.norm()

    def direction(theta):
        return center[:, None] * theta.cos() + tangent[:, None] * theta.sin()

    far = direction(torch.tensor(0.2, dtype=torch.float64))
    atoms = torch.cat([pair.repeat_interleave(32, dim=0), far.T.repeat(64, 1)])
    x = direction(torch.tensor([0.1 + 4.5e-8, 0.1 + 5.5e-8], dtype=torch.float64))
    expected = ((atoms @ x).abs() / atoms.norm(dim=1, keepdim=True)).argmax(0)
    assert expected.tolist() == [0, 64]
    assert torch.equal(mr.Dictionary(atoms).match(x).index, expected)
