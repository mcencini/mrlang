"""Signal equations written in PyTorch and run by the runtime (runtime/formula.h),
against PyTorch in double precision, on the processor and with the card's kernel on the
host."""

import math

import mrlang as mr
import pytest
import torch
from equations_on_host import card  # noqa: F401
from mrlang import _equation, _formula, _model

WHERE = ["cpu", "card on host"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(params=WHERE)
def device(request, monkeypatch):
    if request.param == "card on host":
        run = request.getfixturevalue("card")
        monkeypatch.setattr(_formula, "_start", lambda kind: run)
        monkeypatch.setattr(_formula, "_by_input", lambda device: True)
        return torch.device("cpu")
    return torch.device(request.param)


def numbers(*shape, low=0.2, high=1.4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(shape, generator=g)


def rel(a, b):
    return float((a.cpu() - b.cpu()).norm() / b.norm().clamp(min=1e-30))


# --- equations as people write them ---------------------------------------------------

VOXELS = (3, 5, 17)
B = torch.tensor([0, 10, 20, 40, 80, 150, 300, 600, 1000.0]) * 1e-3
TE = torch.tensor([1.2, 3.4, 5.6, 7.8]) * 1e-3


def directions(n):
    v = torch.nn.functional.normalize(numbers(n, 3, low=-1, high=1, seed=9), dim=1)
    x, y, z = v.unbind(1)
    return torch.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z], 1)


def like(p, t):
    return t.to(p.device, p.dtype)


def ivim(p):
    s, f, d, fast = (p[..., i : i + 1] for i in range(4))
    b = like(p, B)
    return s * (f * torch.exp(-b * 20 * fast) + (1 - f) * torch.exp(-b * d))


def tensor(p):
    return p[..., :1] * torch.exp(-(p[..., 1:] @ like(p, directions(12)).T))


def kurtosis(p):
    q = like(p, B)
    s, d, k = p.unbind(-1)
    q, s, d, k = q, s[..., None], d[..., None], k[..., None]
    return s * torch.exp(-q * d + (q * d) ** 2 * k / 6)


def two_sodium_pools(p):
    """Short and long T2*, off resonance, with a complex amplitude."""
    amplitude = torch.complex(p[..., 0], p[..., 1])[..., None]
    short, long = p[..., 2:3], p[..., 3:4]
    t = like(p, TE)
    decay = 0.6 * torch.exp(-t / (short * 3e-3)) + 0.4 * torch.exp(-t / (long * 20e-3))
    return amplitude * decay * torch.exp(2j * math.pi * 30 * t * p[..., 4:5])


def spectrum(p):
    """Lines of a known pattern at the samples of a free induction decay."""
    t = torch.arange(16, device=p.device, dtype=p.dtype) * 5e-4
    ppm = like(p, torch.tensor([2.0, 3.0, 3.2]))
    turns = torch.polar(torch.ones_like(t), t * 2 * math.pi * 20)
    lines = torch.exp(2j * math.pi * 128 * ppm[:, None] * t)
    metabolites = (p[..., :3, None] * lines).sum(-2)
    decay = torch.exp(-(p[..., 3:4] * 8 * t) - (p[..., 4:5] * 4 * t) ** 2)
    return metabolites * decay * turns


def tofts(p):
    """A tracer that goes in and washes out: a convolution over the times."""
    n = 10
    t = torch.arange(n, device=p.device, dtype=p.dtype) * 0.2
    plasma = t * torch.exp(-t)
    lag = t[:, None] - t
    kernel = torch.where(lag >= 0, torch.exp(-p[..., 1, None, None] * lag), 0.0)
    tissue = p[..., :1] * (kernel @ plasma) * 0.2
    return tissue + p[..., 2:3] * plasma


def labelling(p):
    """Blood that arrives at a time of its own, in three branches."""
    delays, tau, rate = like(p, torch.linspace(0.3, 3, 7)), 1.0, 1 / 1.65
    flow, arrival = p[..., :1], p[..., 1:2]
    during = 1 - torch.exp(-rate * (delays - arrival))
    after = torch.exp(-rate * (delays - tau - arrival)) * (1 - math.exp(-rate * tau))
    signal = torch.where(delays < arrival + tau, during, after)
    return (
        flow * torch.exp(-arrival * rate) * torch.where(delays < arrival, 0.0, signal)
    )


def functions(p):
    """The functions that none of the others has."""
    a, b, c = p.unbind(-1)
    z = torch.view_as_complex(torch.stack([a, b], -1))
    each = [
        torch.erf(a) + torch.erfc(b),
        torch.tanh(a) * torch.sigmoid(b) + torch.sinh(c),
        torch.log1p(a) - torch.log2(b) + torch.log10(c) * torch.cosh(a),
        torch.atan2(a, b) + torch.tan(0.3 * c),
        a**b + c**2 + a**-1 + b**0.5 + 2**c,
        torch.maximum(a, b) + torch.minimum(b, c) * a.clamp(0.3, 0.9),
        z.abs() + z.angle() + (z * z.conj()).real + (1 / z).imag,
        torch.sqrt(a) + torch.rsqrt(b) + torch.square(c) + b.reciprocal(),
        torch.sinc(c - 0.7) + torch.expm1(-0.1 * a) + torch.expm1(b),
        torch.where((a > b) & ~(c < 0.5), a * c, b) + (a <= b).to(p.dtype) * c,
    ]
    out = torch.stack(each, -1)
    out = torch.cat([out[..., :3].cumsum(-1), out[..., 3:]], -1)
    return out - out.mean(-1, keepdim=True) + torch.linalg.vecdot(p, p)[..., None]


def table(rows, columns, seed, size=1.0):
    g = torch.Generator().manual_seed(seed)
    return size * torch.randn(rows, columns, dtype=torch.float64, generator=g)


def regression(p):
    """Cosines of many products, as PERK has them, beside a plain unknown."""
    z = torch.cat([p[..., :3], p[..., 2:] ** 2], -1)
    angle = (
        2 * math.pi * (z @ like(p, table(70, 5, 1)).mT + like(p, table(1, 70, 2)[0]))
    )
    return p[..., :1] * (torch.cos(angle) / 70**0.5 @ like(p, table(70, 6, 3)))


def network(p):
    """Two layers, a skip and a second look at the first one's result."""
    a, b = like(p, table(40, 4, 1, 0.3)), like(p, table(40, 5, 2, 0.2))
    c = like(p, table(33, 5, 3, 0.3))
    h = torch.nn.functional.linear(p, a, like(p, table(1, 40, 4)[0])).tanh() @ b
    y = torch.tanh(h @ c.mT * 0.5) @ like(p, table(33, 4, 5, 0.2))
    return torch.complex(y + p, h[..., 1:] * p)


def compartments(p):
    """A distribution of many rates, each with its share."""
    rates = like(p, torch.linspace(0, 2, 48, dtype=torch.float64))
    return torch.exp(-p[..., :1] * 0.1 - p[..., 1:] @ rates[None]) @ like(
        p, table(48, 4, 1, 0.1)
    )


def hinges(p):
    h = torch.relu(p @ like(p, table(50, 3, 1)).mT + like(p, table(1, 50, 2)[0]))
    return torch.sin(p @ like(p, table(35, 3, 4)).mT) @ like(p, table(35, 3, 6)) + (
        h @ like(p, table(50, 3, 3, 0.2))
    )


def nearest(p):
    """A curve looked up at the row that is nearest, and a fit of the size to it."""
    rows = torch.nn.functional.normalize(table(90, 3, 1), dim=1)
    i = (p[..., 1:] @ like(p, rows).mT).abs().argmax(-1)
    d = like(p, rows)[i]
    curves = torch.complex(table(90, 4, 2), table(90, 4, 3)).to(p.device)
    return p[..., :1] * curves[i] * (d * p[..., 1:]).sum(-1, keepdim=True)


def looked_up(p):
    """Between two entries of a list, by an unknown, and the largest of a few."""
    curve = like(p, table(41, 5, 4))
    at = 20 * p[..., 0]
    i = at.long()
    w = (at - i)[..., None]
    y = (1 - w) * curve[i] + w * curve[i + 1]
    k = (p @ like(p, table(6, 3, 5)).mT).argmax(-1, keepdim=True)
    return y * p[..., 1:2] + like(p, curve[:, :2])[-1 - k].flatten(-2)[..., :1]


def two_networks(p):
    """The first one's result waits while the second is worked out."""
    a, b = (like(p, table(400, 3, seed)) for seed in (1, 2))
    each = [torch.tanh(p @ m.mT) @ like(p, table(400, 2, 3)) for m in (a, b)]
    return torch.cat(each, -1) * p[..., :1]


EQUATIONS = {
    two_networks: 3,
    ivim: 4,
    tensor: 7,
    kurtosis: 3,
    two_sodium_pools: 5,
    spectrum: 5,
    tofts: 3,
    labelling: 2,
    functions: 3,
    regression: 4,
    network: 4,
    compartments: 2,
    hinges: 3,
    nearest: 4,
    looked_up: 3,
}


def exact(model, x, d, v):
    """The signal, the product of its derivative with ``d`` and that of the adjoint
    with ``v``, by PyTorch in double precision."""
    x = x.cpu().double().requires_grad_()
    y = model(x)
    w = torch.movedim(v.cpu(), 0, -1).to(y.dtype if y.is_complex() else torch.float64)
    (g,) = torch.autograd.grad(y, x, w, create_graph=False)
    seen = torch.zeros_like(y, requires_grad=True)
    (r,) = torch.autograd.grad(model(x), x, seen, create_graph=True)
    (Jd,) = torch.autograd.grad(r, seen, d.cpu().double())
    return (torch.movedim(t.detach(), -1, 0).to(torch.complex128) for t in (y, Jd)), g


@pytest.mark.filterwarnings("ignore:Casting complex")
@pytest.mark.parametrize("model", EQUATIONS, ids=lambda f: f.__name__)
def test_signal_and_derivative_are_those_of_pytorch(model, device):
    unknowns = EQUATIONS[model]
    x = numbers(*VOXELS, unknowns).to(device)
    d = numbers(*VOXELS, unknowns, low=-1, high=1, seed=1).to(device)
    f = _formula.read(model, x)
    assert f is not None
    v = torch.view_as_complex(numbers(f.contrasts, *VOXELS, 2, low=-1, high=1, seed=2))
    (y, Jd), g = exact(model, x, d, v)
    assert rel(f.signal(x), y) < 2e-6
    assert rel(f.product(x, d), Jd) < 2e-6
    assert rel(f.adjoint(x, v.to(device)), g) < 2e-6
    J = f.matrix(x)
    assert rel((J * torch.movedim(d, -1, 0)).sum(1), Jd) < 2e-6
    normal = _formula.Normal(_formula.Derivative(f, x, None), None)
    _, NN = exact(model, x, d, Jd.to(torch.complex64))
    assert rel(normal(d), NN) < 3e-6
    # Some contrasts are those of all.
    assert rel(f.signal(x, 1, 2), y[1:3]) < 2e-6
    half = f.adjoint(x, v[:1].to(device))
    assert rel(f.adjoint(x, v[1:].to(device), 1, add_to=half), g) < 2e-6


def test_a_matrix_too_long_for_a_card_comes_by_columns(device, monkeypatch):
    for model in (two_sodium_pools, regression):
        x = numbers(*VOXELS, EQUATIONS[model]).to(device, torch.float32)
        f = _formula.read(model, x)
        J = f.matrix(x)
        with monkeypatch.context() as few:
            few.setattr(_formula, "_most", lambda kind, tables: 0)
            default = torch.get_default_dtype()
            try:
                for dtype in (torch.float32, torch.float64, torch.float16):
                    torch.set_default_dtype(dtype)
                    found = f.matrix(x)
                    assert found.dtype == torch.complex64
                    assert rel(found, J) < 1e-6
            finally:
                torch.set_default_dtype(default)


def test_one_unknown_may_be_taken_as_the_first_or_the_last():
    f = _formula.read(
        lambda p: p[..., :1] * torch.exp(-p[..., -1:] * TE), numbers(5, 1)
    )
    assert f is not None


def test_a_large_matrix_is_one_step():
    """Not one for each of its numbers, and with the gradient there is one, too."""
    x = numbers(4, 6, 4)
    f = _formula.read(regression, x)
    assert len(f.tables) == 1 and f.program(_formula.SIGNAL, 0, 6).sizes[0] < 60
    v = torch.ones(6, 4, 6, dtype=torch.complex64)
    both = _formula.ADJOINT | _formula.SIGNAL
    steps, _ = f.program(both, 0, 6).tables
    of_a_table = (steps[:, 0] & 0xFFFF) == _equation.OPERATIONS.index("rows")
    assert int(of_a_table.sum()) == 1  # the sums and their gradient
    y, g = torch.empty(6, 4, 6, dtype=torch.complex64), torch.empty_like(x)
    f._run(both, 0, 6, x.shape[:-1], x=x, v=v, y=y, g=g)
    assert rel(y.real, f.signal(x).real) < 1e-6 and rel(g, f.adjoint(x, v)) < 1e-6


def test_the_best_row_is_a_step_of_a_program():
    x = numbers(4, 6, 4)
    f = _formula.read(nearest, x)
    assert [t.shape for t in f.tables] == ["nearest", "taken", "taken"]
    assert f.program(_formula.SIGNAL, 0, 4).sizes[0] < 60


def test_a_table_is_kept_with_what_was_made_of_it():
    """A fit reads its function again at every step."""
    x = numbers(4, 6, 4)
    one, other = (_formula.read(nearest, x + k) for k in range(2))
    assert all(a is b for a, b in zip(one.tables, other.tables, strict=True))


def test_known_maps_and_axes_in_another_order(device):
    """What is known of every voxel is read where it lies, and never copied."""
    n = (4, 3, 6)
    t1 = numbers(*n, seed=3).to(device)
    b1 = numbers(6, 3, 4, 1, seed=4).to(device).permute(2, 1, 0, 3)
    turn = torch.polar(torch.ones(n), numbers(*n, seed=5)).to(device)
    angles = torch.tensor([0.1, 0.3, 0.5]), 0.2

    def model(p):  # voxels as one axis, as many write it
        flat = p.reshape(-1, 2)
        e = torch.exp(-angles[1] / t1.reshape(-1, 1).to(p.dtype))
        a = angles[0].to(p.device, p.dtype) * b1.reshape(-1, 1).to(p.dtype)
        s = flat[:, :1] * torch.sin(a) * (1 - e) / (1 - e * torch.cos(a))
        s = s.reshape(*p.shape[:-1], -1) * torch.exp(-p[..., 1:])
        return s * turn[..., None].to(s.dtype.to_complex())

    x = numbers(*n, 2).to(device)
    f = _formula.read(model, x)
    assert f is not None
    d, v = torch.ones_like(x), torch.ones(3, *n, dtype=torch.complex64)
    (y, Jd), g = exact(lambda p: model(p.to(device)).cpu(), x, d, v)
    assert rel(f.signal(x), y) < 2e-6
    assert rel(f.product(x, d), Jd) < 1e-6
    assert rel(f.adjoint(x, v.to(device)), g) < 1e-6
    # Unknowns that lie in another order, too.
    turned = x.permute(3, 1, 2, 0).contiguous().permute(3, 1, 2, 0)
    assert torch.equal(turned, x) and rel(f.signal(turned), y) < 5e-7


def test_products_of_matrices():
    """Every way to write one: voxels and contrasts never share an axis."""
    p = numbers(3, 4, 5, 6)
    A, w, c = (numbers(*n, seed=i) for i, n in enumerate([(6, 6), (6,), (7, 6)], 1))
    for model in (
        lambda p: p @ A,
        lambda p: (p[..., None] * A) @ w,
        lambda p: w @ (p[..., None] * A),
        lambda p: (A @ p[..., None]).squeeze(-1),
        lambda p: (p[..., None, :] @ (p[..., None] * A)).squeeze(-2),
        lambda p: torch.einsum("...c,tc->...t", p, c),
        lambda p: torch.einsum("zyxc, tc, c -> zyxt", p, c, w),
        lambda p: torch.einsum("...a,ab,...b->...a", p, A, p),
        lambda p: torch.nn.functional.linear(p, c, w[:1].expand(7)),
        lambda p: torch.tensordot(p, c, dims=([-1], [1])),
        lambda p: torch.stack([torch.linalg.vecdot(p, w), p.amax(-1)], -1),
    ):
        f = _formula._read(model, p)
        assert rel(f.signal(p).real, torch.movedim(model(p), -1, 0)) < 1e-6


def test_what_is_no_equation_of_one_voxel_is_left_to_pytorch():
    x, b = numbers(4, 6, 2), torch.tensor([1.0, 2.0])
    learned = b.clone().requires_grad_()
    layer = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.LayerNorm(3))
    for model in (
        lambda p: p * p.mean(),
        lambda p: p.flip(0),
        lambda p: p.roll(1, 0) * p,
        lambda p: p[torch.arange(4).flip(0)],
        lambda p: p * 2 if p.sum() > 0 else p,
        lambda p: p - p[:1],
        lambda p: p.transpose(0, 1).reshape(4, 6, 2),
        lambda p: p * learned,
        lambda p: p.detach().numpy() * 2,
        lambda p: p[..., 0],
        layer,
    ):
        assert _formula.read(model, x) is None
    assert _formula.read(lambda p: p * b, x) is not None
    M = mr.SignalModel(lambda p: p - p[:1])  # wrong as a model, but as before
    assert torch.equal(M(x).real, torch.movedim(x - x[:1], -1, 0))
    M = mr.SignalModel(layer)
    assert rel(M(x).real, torch.movedim(layer(x).detach(), -1, 0)) < 1e-6


def test_arrays_written_over(device):
    x = numbers(4, 6, 2).to(device)

    def model(p):
        a = p * 2
        a += 1
        a.mul_(p).exp_()
        b = a.clone()
        b /= 3
        return a - b

    f = _formula.read(model, x)
    assert rel(f.signal(x).real, torch.movedim(model(x), -1, 0)) < 1e-6
    for shared in (
        lambda p: p.add_(1) * 2,  # the unknowns themselves
        lambda p: (p * 2, None)[0][..., :1].add_(1) + p,
        lambda p: _seen(p * 2),
    ):
        assert _formula.read(shared, x) is None


def _seen(a):
    view = a[..., :1]
    a += 1
    return view * a


def test_what_an_equation_closes_over_may_change():
    b, x = torch.tensor([1.0, 2.0, 3.0]), numbers(5, 2)
    M = mr.SignalModel(lambda p: p[..., :1] * torch.exp(-p[..., 1:] * b))
    M(x)
    b *= 2
    want = x[:, :1] * torch.exp(-x[:, 1:] * b)
    assert rel(M(x).real, want.mT) < 1e-6


def test_values_at_the_edges(device):
    """Zeros, infinities and what is not a number, as PyTorch has them."""
    inf = math.inf
    x = torch.tensor([0.0, -0.0, 1e-30, 88.0, 89.0, -86.0, -120.0, inf, -inf, math.nan])
    x = x[:, None].to(device)
    M = mr.SignalModel(lambda p: torch.cat([torch.exp(p), torch.log(p), 1 / p], -1))
    y = M(x).real.cpu()
    want = torch.cat([torch.exp(x), torch.log(x), 1 / x], -1).mT.cpu()
    assert torch.allclose(y, want, rtol=1e-6, atol=1e-37, equal_nan=True)


def encoding(spatial, contrasts, coils, seed=0):
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(coils, *spatial, dtype=torch.complex64, generator=g)
    maps /= maps.abs().square().sum(0).sqrt()
    S = mr.Coils(maps, (contrasts, *spatial))
    F = mr.FFT(S.oshape, axes=tuple(range(2, 2 + len(spatial))))
    mask = torch.rand(contrasts, *spatial, generator=g) < 0.6
    return mr.Sampling(mask.float(), S.oshape) @ F @ S


@pytest.mark.parametrize("together", [0, 1 << 30], ids=["one by one", "all at once"])
def test_a_fit_takes_the_contrasts_apart(monkeypatch, together):
    monkeypatch.setattr(_formula.Normal, "TOGETHER", {"cpu": together})
    spatial = 12, 14
    x = numbers(*spatial, 4)
    M = mr.SignalModel(ivim)
    E = encoding(spatial, len(B), 4)
    _, J = M._evaluate_and_linearize(x)
    assert _formula.Normal.serves(J, E.N)
    N, d = _formula.Normal(J, E.N), numbers(*spatial, 4, low=-1, high=1, seed=1)
    held = J.matrices()
    assert rel(N(d), (held.H @ E.N @ held)(d)) < 2e-6
    assert "contrasts at a time" in N.plan("cpu")


def test_a_diffusion_tensor_from_undersampled_data():
    """A reconstruction: the tensor and the image without diffusion, straight from the
    k-space of all directions, with and without a preconditioner."""
    spatial = 16, 18
    truth = torch.cat(
        [
            numbers(*spatial, 1, low=0.5),
            numbers(*spatial, 3, low=0.6),
            numbers(*spatial, 3, low=-0.2, high=0.2, seed=1),
        ],
        -1,
    )
    M, E = mr.SignalModel(tensor), encoding(spatial, 12, 6)
    y = E(M(truth))
    x0 = torch.tensor([1.0, 1, 1, 1, 0, 0, 0]).expand(*spatial, 7).contiguous()
    fit = mr.gauss_newton(E @ M, y, x0, iters=12, cg_iters=40)
    slow = mr.SignalModel(tensor)
    slow._readable = False
    assert rel(fit, mr.gauss_newton(E @ slow, y, x0, iters=12, cg_iters=40)) < 1e-2
    assert rel(E(M(fit)), y) < 1e-3
    quick = mr.gauss_newton(E @ M, y, x0, iters=12, cg_iters=8, precond=mr.Circulant(E))
    assert rel(E(M(quick)), y) < 1e-2


def test_gradients_go_through_an_equation():
    x = numbers(6, 7, 7).requires_grad_()
    M = mr.SignalModel(tensor)
    w = torch.view_as_complex(numbers(12, 6, 7, 2, seed=3))
    (g,) = torch.autograd.grad((M(x) * w.conj()).real.sum(), x)
    _, want = exact(tensor, x.detach(), torch.zeros(6, 7, 7), w)
    assert rel(g, want) < 1e-6


def test_images_need_no_memory_on_the_way(monkeypatch):
    """The normal operator of a fit to images takes no array beside its answer."""
    x = numbers(24, 24, 24, 4)
    M = mr.SignalModel(ivim)
    J = M.linearize(x)
    monkeypatch.setattr(_formula.Formula, "product", None)
    monkeypatch.setattr(_formula.Formula, "matrix", None)
    problem = _model._Problem.__new__(_model._Problem)
    problem.E = None
    assert problem.normal(J)(x).shape == x.shape


HOW = {"iters": 3, "cg_iters": 6}
STEPS = HOW | {"alpha_min": 0.05}
PRIOR = STEPS | {"prior": mr.priors.L1(0.01)}
FITS = {
    "steps alone": lambda *given: mr.irgnm(*given, **STEPS),
    "with a search": lambda *given: mr.irgnm(*given, **STEPS, search=True),
    "with a prior": lambda *given: mr.irgnm(*given, **PRIOR),
    "with both": lambda *given: mr.irgnm(*given, **PRIOR, search=True),
    "damped": lambda *given: mr.gauss_newton(*given, **HOW),
    "steps refused": lambda F, y, x: mr.gauss_newton(F, y, 5 * x, **HOW),
}


@pytest.mark.parametrize("fit", FITS.values(), ids=FITS)
def test_a_fit_holds_the_images_of_some_contrasts(monkeypatch, fit):
    """The data is compared with those of a few contrasts at a time."""
    x = numbers(5, 6, 8, 4)
    F = encoding(x.shape[:-1], 9, 3) @ mr.SignalModel(ivim)
    y = F(x)
    start = 0.8 * torch.ones_like(x)
    monkeypatch.setattr(_model._fits, "plan", lambda *_: None)  # else by places
    whole = fit(F, y, start)
    seen = []
    signal = _formula.Formula.signal

    def watched(self, x, first=0, count=None):
        seen.append(count or self.contrasts)
        return signal(self, x, first, count)

    monkeypatch.setattr(_formula.Formula, "signal", watched)
    two = 2 * 8 * math.prod(x.shape[:-1])
    monkeypatch.setattr(_formula.Normal, "TOGETHER", {"cpu": two, "cuda": two})
    # A start moved by a millionth changes the undamped ones as much.
    assert rel(fit(F, y, start), whole) < 5e-4
    assert set(seen) == {1, 2}


def test_gradient_and_misfit_some_contrasts_at_a_time(monkeypatch):
    x = numbers(5, 6, 8, 4)
    M, N = mr.SignalModel(ivim), encoding(x.shape[:-1], 9, 3).N
    s, J = M._evaluate_and_linearize(x)
    b = N(M(0.9 * x))
    r, wanted = b - N(s), float(torch.vdot(s.flatten(), (N(s) - 2 * b).flatten()).real)
    monkeypatch.setattr(_formula.Normal, "TOGETHER", {"cpu": 0})
    g, value = _formula.Normal(J, N).compare(b, True, True)
    assert rel(g, J.H(r)) < 1e-6
    assert abs(value - wanted) < 1e-5 * abs(wanted)
    assert _formula.Normal(J, N).compare(b, False, False) == (None, 0.0)


@pytest.mark.parametrize("where", ["closure", "global"])
def test_what_is_made_of_a_learned_number_keeps_its_gradient(where):
    """Also where the equation computes with it before it meets the unknowns, and where
    it is a variable of a notebook."""
    names = {"torch": torch, "a": torch.tensor(0.3, requires_grad=True)}
    times = names["times"] = torch.tensor([1.0, 2.0, 3.0])
    if where == "global":
        model = eval("lambda x: torch.exp(-times * x) * (1 + a * times)", names)
    else:
        a = names["a"]

        def model(x):
            return torch.exp(-times * x) * (1 + a * times)

    x = torch.full((4, 4, 4, 1), 0.5)
    (g,) = torch.autograd.grad(mr.SignalModel(model)(x).real.sum(), names["a"])
    want = 64 * (times * torch.exp(-times / 2)).sum()
    assert float(g) == pytest.approx(float(want), rel=1e-5)
