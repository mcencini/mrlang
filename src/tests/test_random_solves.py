"""Random small solves against the textbook iterations in double precision.

An encoding of ``test_random_encodings.py`` with one or two priors that look along
any axes, in FISTA, in ADMM and as an unrolled network with its gradient, whole or
taken apart as the planner likes or is told to.  The test draws a
fixed few; a long run, and one case again::

    python test_random_solves.py 0 20000
    python test_random_solves.py 1234

Every fourth seed also draws a solve of 40 to 150 steps with a prior whose blocks move
from step to step, and compares its implicit gradient with that of the iterations.
"""

import collections
import contextlib
import copy
import os
import random
import sys
import traceback

import mrlang as mr
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_random_encodings import Written, draw, in_single, made, said  # noqa: E402

EXACT = 4e-3  # splits are kept in half precision


# --- the priors -----------------------------------------------------------------------


def priors_of(r, shape, solver, scale):
    """One or two priors for images of ``shape`` with entries of about ``scale``."""
    rank = len(shape)

    def some(least, among=None):
        among = list(range(rank)) if among is None else among
        count = r.randint(least, max(least, min(3, len(among))))
        axes = sorted(r.sample(among, min(count, len(among))))
        return [a - rank for a in axes] if r.random() < 0.5 else axes

    def rest(axes):
        left = [a for a in range(rank) if a not in {b % rank for b in axes}]
        return some(1, left) if left and r.random() < 0.4 else ()

    out = []
    kinds = ["L1", "L2", "NonNegative", "Wavelet", "LocallyLowRank"]
    kinds += ["LocallySparse"]
    if solver != "fista":
        kinds += ["TotalVariation"] * 3
    for _ in range(1 if solver == "fista" else r.choice([1, 1, 2])):
        kind, weight = r.choice(kinds), scale * r.choice([0.02, 0.1, 0.5])
        if kind == "L1":
            p = mr.priors.L1(weight, some(1) if r.random() < 0.4 else ())
        elif kind == "L2":
            p = mr.priors.L2(r.choice([0.1, 1.0]))
        elif kind == "NonNegative":
            p = mr.priors.NonNegative()
        elif kind == "Wavelet":
            axes = some(1)
            how = {"randshift": r.random() < 0.5, "seed": r.randint(0, 9)}
            short = min(shape[a] for a in axes)
            taps = {"haar": 2, "dau2": 4, "cdf44": 10}
            fits = [k for k, n in taps.items() if n <= short]
            if not fits:
                p = mr.priors.L1(weight)
                out.append(p)
                continue
            how["family"] = r.choice(fits)
            p = mr.priors.Wavelet(axes, weight, rest(axes), **how)
        elif kind == "TotalVariation":
            axes = some(1)
            scales = [r.choice([0.5, 1.0, 2.0]) for _ in axes]
            how = {"isotropic": r.random() < 0.6}
            if r.random() < 0.3:
                how["scales"] = scales
            p = mr.priors.TotalVariation(axes, weight, rest(axes), **how)
        elif kind == "LocallySparse":
            axes = some(1)
            how = {"randshift": r.random() < 0.5, "seed": r.randint(0, 9)}
            how |= {"block": r.choice([2, 3, 4]), "overlapping": r.random() < 0.3}
            p = mr.priors.LocallySparse(axes, weight, rest(axes), **how)
            if r.random() < 0.5:
                p = mr.priors.Average(p, mr.priors.L1(weight))
        else:
            axes = some(1)
            how = {"randshift": r.random() < 0.5, "seed": r.randint(0, 9)}
            how |= {"block": r.choice([2, 3, 4]), "overlapping": r.random() < 0.3}
            left = [a for a in range(rank) if a not in {b % rank for b in axes}]
            joint = some(1, left) if left and r.random() < 0.5 else None
            p = mr.priors.LocallyLowRank(axes, weight, joint, **how)
        out.append(p)
    if all(isinstance(p, mr.priors.TotalVariation) for p in out):
        out.append(mr.priors.L2(0.1))  # what no difference and no sample sees
    return out


def step_of(prior, v, step):
    """The proximal step by itself, on an array of its own; of a card on the
    processor, whose code is another."""
    return prior.prox(v.to("cpu", torch.complex64).contiguous().clone(), step).to(v)


def differences_of(prior, x):
    """``G x``: finite differences on a new first axis, or the image."""
    if not isinstance(prior, mr.priors.TotalVariation):
        return x
    s = prior.scales or [1.0] * len(prior.axes)
    three = zip(prior.axes, s, strict=True)
    return torch.stack([w * (torch.roll(x, -1, a) - x) for a, w in three])


def back_of(prior, v):
    if not isinstance(prior, mr.priors.TotalVariation):
        return v
    s = prior.scales or [1.0] * len(prior.axes)
    three = zip(v, prior.axes, s, strict=True)
    return sum(w * (torch.roll(d, 1, a) - d) for d, a, w in three)


# --- written out ----------------------------------------------------------------------


class Symmetric(torch.autograd.Function):
    """``f(v)`` for a function that is linear and its own adjoint."""

    @staticmethod
    def forward(ctx, f, v):
        ctx.f = f
        with torch.enable_grad():  # the adjoint of a sum that is written out
            return f(v.detach()).detach()

    @staticmethod
    def backward(ctx, g):
        with torch.enable_grad():
            return None, ctx.f(g.detach()).detach()


def fista(N, b, prior, steps, x0=None):
    """The first momentum has the weight zero, as in BART: its loop begins with a
    proximal step, on an image that is zero."""
    x = torch.zeros_like(b)
    if x0 is not None:
        x = step_of(prior, x0, steps[0])
    z, t = x, (1 + 5**0.5) / 2
    for step in steps:
        new = step_of(prior, z - step * (Symmetric.apply(N, z) - b), step)
        after = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z, x, t = new + (t - 1) / after * (new - x), new, after
    return x


def pogm(N, b, prior, step, shrinks, x0=None):
    """Kim and Fessler 2018, algorithm 3 without its restart, but with a limit on
    t and 0.65 of the way along the gradient; ``mr.fista`` begins with a
    proximal step on what it is given, as FISTA."""
    x = torch.zeros_like(b) if x0 is None else step_of(prior, x0, step)
    w, z, t, gamma = x, x, 1.0, 1.0
    for i in range(len(shrinks)):
        new = x - step * (N(x) - b)
        after = (1 + (1 + 4 * t * t) ** 0.5) / 2
        m, far = (t - 1) / after, 0.65 * t / after
        z = new + m * (new - w) + far * (new - x) + m * step / gamma * (z - x)
        gamma = step * (1 + m + far)
        after = min(after, max(10.0, 10 + (i - 19) / 8))
        shrink = shrinks[min(i + 1, len(shrinks) - 1)]  # the next one's, as FISTA
        x, w, t = step_of(prior, z, gamma * shrink), new, after
    return x


def solved(M, b):
    """``M x = b`` for a positive definite ``M``."""
    x, r = torch.zeros_like(b), b
    p, rr = r, torch.vdot(r.ravel(), r.ravel()).real
    size = rr
    for _ in range(400):
        if rr <= 1e-22 * size:
            break
        q = M(p)
        step = rr / torch.vdot(p.ravel(), q.ravel()).real
        x, r = x + step * p, r - step * q
        new = torch.vdot(r.ravel(), r.ravel()).real
        p, rr = r + new / rr * p, new
    return x


def admm(N, b, priors, rhos, alpha, x0=None):
    """From an image ``x0`` the splits and the duals start too, as in BART."""
    x = torch.zeros_like(b) if x0 is None else x0
    z = [differences_of(p, x) for p in priors]
    u = [torch.zeros_like(v) for v in z]
    if x0 is not None:
        v = z
        z = [step_of(p, w, 1 / rhos[0]) for p, w in zip(priors, v, strict=True)]
        u = [w - a for w, a in zip(v, z, strict=True)]

    before = rhos[0]
    for rho in rhos:
        u = [v * (before / rho) for v in u]  # they carry 1 / rho
        before = rho

        def M(v, rho=rho):
            return N(v) + rho * sum(back_of(p, differences_of(p, v)) for p in priors)

        parts = zip(priors, z, u, strict=True)
        rhs = b + rho * sum(back_of(p, a - c) for p, a, c in parts)
        x = Symmetric.apply(lambda v, M=M: solved(M, v), rhs)
        for i, p in enumerate(priors):
            w = alpha * differences_of(p, x) + (1 - alpha) * z[i] + u[i]
            z[i] = step_of(p, w, 1 / rho)
            u[i] = w - z[i]
    return x


# --- a case ---------------------------------------------------------------------------


def case(seed, draw=draw):
    at, a = draw(seed)
    r = random.Random(seed + 7)
    g = torch.Generator().manual_seed(seed + 1)
    solver = r.choice(["fista", "admm"])
    image = at["image"]
    x = torch.randn(image, dtype=torch.complex128, generator=g).to(a["maps"].device)
    exact = Written(at, a)
    normal = lambda v: exact.adjoint(exact(v), v.shape)  # noqa: E731
    b = normal(x)
    v = x
    for _ in range(12):
        v = normal(v / v.norm().clamp_min(1e-30))
    most = max(float(v.norm()), 1e-3)
    how = {"most": most, "solver": solver, "iters": r.choice([1, 2, 5, 8])}
    how["alpha"] = r.choice([1.0, 1.6])
    how["tol"] = r.random() < 0.3
    how["network"] = r.random() < 0.5
    how["start"] = r.random() < 0.3
    how["falling"] = r.random() < 0.3  # the weight, or rho, from one to the next
    priors = priors_of(r, image, solver, most if solver == "admm" else 1.0)
    how["pqr"] = r.choice(["optimized", "optimized", (1.0, 1.0, 4.0)])
    if (
        solver == "fista"
        and how["pqr"] == "optimized"
        and not how["network"]
        and r.random() < 0.3
    ):
        how["iters"] = 30  # beyond the limit on t
    return at, a, normal, b, priors, how


@contextlib.contextmanager
def around(at, b):
    """The threads, the memory and the switches of a case."""
    threads = torch.get_num_threads()
    env = {"MRLANG_LINES": at["lines"], "MRLANG_PLACES": at["places"]}
    old = {k: os.environ.get(k) for k in env}
    memory = contextlib.nullcontext()
    if at["budget"] is not None:
        memory = mr.memory(budget=int(16 * at["budget"] * b.numel()))
    try:
        os.environ.update({k: v for k, v in env.items() if v})
        torch.set_num_threads(at["threads"])
        with memory:
            yield
    finally:
        torch.set_num_threads(threads)
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def shifted(prior):
    """Whether its blocks move from one step to the next, and so from run to run."""
    if isinstance(prior, mr.priors.Average):
        return any(shifted(p) for p in prior.priors)
    return bool(getattr(prior, "randshift", False))


def gap(seed, draw=draw):
    """How far the image is off, and what is allowed.

    Where the operator is not exact, off the grid or with half precision, the
    written-out steps take that very operator: a badly posed problem enlarges what it is
    off by, ten times for 16 samples of 40 voxels, and this measures the solver.  How
    far the operator may be off is the matter of ``test_random_encodings.py``."""
    at, a, N, b, priors, how = case(seed, draw)
    # Some take their arrays in double precision, whose kernels are not shipped.
    double = seed % 4 == 0 and os.environ.get("MRLANG_JIT") == "1"
    with around(at, b):
        A = made(at, a if double else in_single(a))
    if at["kind"] == "traj" or at["half"]:

        def N(v):
            with around(at, b):
                return A.N(v.to(torch.complex64)).to(v.dtype)

    own, iters, most = copy.deepcopy(priors), how["iters"], how["most"]
    fast = how["solver"] == "fista"
    step, rho = 0.9 / (1.1 * most), 0.5 * most
    network = how["network"] and not any(shifted(p) for p in own)
    y = b.clone().requires_grad_(network)
    c = torch.sin(b * 5 / b.abs().max().clamp_min(1e-30))  # an empty mask: zeros
    x0 = b / most * torch.exp(1j * b.abs()) if how["start"] else None
    first = None if x0 is None else x0.to(torch.complex64)
    less = 0.2 if how["falling"] and how["pqr"] == "optimized" else 1.0
    if fast and (network or how["pqr"] != "optimized"):
        want = fista(N, y, own[0], [step] * iters, x0)
    elif fast:
        weights = [less ** (i / iters) for i in range(iters)]
        want = pogm(N, b, own[0], step, weights, x0)
    else:
        rhos = [rho * (0.8 if how["falling"] else 1.0) ** i for i in range(iters)]
        # A block's start is where its first solve begins, and no more.
        want = admm(N, y, own, rhos, how["alpha"], None if network else x0)
        rho = rhos if how["falling"] else rho
    exact = {"cg_iters": 60, "cg_tol": 1e-7, "alpha": how["alpha"]}
    with around(at, b):
        given = b.to(torch.complex64).requires_grad_(network)
        if network:
            if fast:
                block = mr.FISTABlock(priors[0], step=step)
            else:
                block = mr.ADMMBlock(priors, rho=rho, **exact)
            net = mr.Unrolled(block, iters)
            with torch.no_grad():
                plain = net(A.N, given, first)
            got = net(A.N, given, first)
        elif fast:
            more = {"tol": 1e-9} if how["tol"] else {}
            more |= {"step": step, "iters": iters, "x0": first}
            more |= {"pqr": how["pqr"], "continuation": less}
            got = mr.fista(A.N, given, priors[0], **more)
        else:
            exact |= {"rho": rho, "iters": iters, "x0": first}
            got = mr.admm(A.N, given, priors, **exact)
        if network:
            (pull,) = torch.autograd.grad((got * c.conj()).real.sum(), given)
    # What an image has where nothing cancels: small ones end as rounding.
    size = max(float(want.detach().norm()), 0.1 * float(b.norm()) / most, 1e-6)
    off = {"image": float((got - want).detach().norm()) / size}
    if network:
        off["plain"] = float((plain - want).detach().norm()) / size
        (true,) = torch.autograd.grad((want * c.conj()).real.sum(), y)
        size = max(float(true.norm()), 0.1 * float(c.norm()) / most, 1e-6)
        off["gradient"] = 0.1 * float((pull - true).norm()) / size
    return off, EXACT


# --- long solves with a gradient ------------------------------------------------------


def moving(r, shape, weight):
    """A prior whose step differs from one iteration to the next, or whose derivative
    is not its own adjoint, or both."""
    how = {"randshift": r.random() < 0.7, "seed": r.randint(0, 9)}
    kind = r.choice(["wavelet", "wavelet", "sparse", "rank"])
    if kind == "wavelet":
        how["family"] = r.choice(["dau2", "db4", "cdf44"])
        how["edges"] = r.choice(["mirror", "mirror", "periodic"])
        return mr.priors.Wavelet((-2, -1), weight, **how)
    how["block"] = r.choice([3, 4, 5])
    if kind == "rank":
        return mr.priors.LocallyLowRank((-2, -1), weight, 0, **how)
    return mr.priors.LocallySparse((-2, -1), weight, **how)


def long_case(seed, sides=(16, 20, 24), device="cpu"):
    """Slices or frames of an undersampled Cartesian image, large enough for the shifts
    of a wavelet to matter; the arrays, the normal operator in double precision and the
    prior."""
    r = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    shape = r.choice([1, 3]), r.choice(sides), r.choice(sides)

    def noise(*size):
        return torch.randn(size, dtype=torch.complex128, generator=g)

    def smooth(v, keep):
        k = torch.fft.fft2(v)
        for a, n in ((-2, shape[1]), (-1, shape[2])):
            far = torch.fft.fftfreq(n).abs() * n <= keep
            k = k * (far[:, None] if a == -2 else far)
        return torch.fft.ifft2(k)

    maps = smooth(noise(4, 1, *shape[1:]), 2).expand(4, *shape)
    maps = (maps / maps.abs().square().sum(0).sqrt().clamp_min(1e-6)).to(device)
    mask = (torch.rand(shape[1:], generator=g) < 1 / r.choice([2, 3, 4])).to(device)
    truth = smooth(noise(*shape), r.choice([5, 12]))
    truth = (truth / truth.abs().max()).to(device)

    taken = torch.fft.ifftshift(mask)  # the middle of k-space is in the mask's middle

    def normal(v):
        k = torch.fft.fft2(maps * v, norm="ortho") * taken
        return (maps.conj() * torch.fft.ifft2(k, norm="ortho")).sum(0)

    b = normal(truth) + 0.05 * normal(noise(*shape).to(device))
    how = {"fast": r.random() < 0.6, "iters": r.choice([40, 80, 150])}
    how["weight"] = r.choice([0.001, 0.003, 0.01])
    prior = moving(r, shape, how["weight"])
    return maps, mask, truth, normal, b, prior, how


def long_gap(seed, runs=3, **where):
    """How far the gradient of a solve of 40 steps and more is off, and what is allowed.

    The reference is that of every step of the written-out iterations.  With shifts it
    is another one for each sequence of them, hence the mean of ``runs`` sequences.
    The measure is how far they are from it, and one without the last quarter of the
    steps: neither gradient is better than its solve has converged."""
    maps, mask, truth, N, b, prior, how = long_case(seed, **where)
    step, rho, iters = 0.9, 0.2, how["iters"]

    def written(prior, iters):
        y = b.clone().requires_grad_()
        if how["fast"]:
            x = fista(N, y, prior, [step] * iters)
        else:
            x = admm(N, y, [prior], [rho] * iters, 1.0)
        return torch.autograd.grad((x - truth).abs().square().sum(), y)[0]

    pulls = [written(copy.deepcopy(prior), iters)]
    for k in range(1, runs if shifted(prior) else 1):
        own = copy.deepcopy(prior)
        own._generator.manual_seed(100 + k)
        pulls.append(written(own, iters))
    mean = sum(pulls) / len(pulls)
    before = written(copy.deepcopy(prior), 3 * iters // 4)
    A = mr.Sense(maps.to(torch.complex64), mask=mask)
    given = b.to(torch.complex64).requires_grad_()
    if how["fast"]:
        got = mr.fista(A.N, given, prior, step=step, iters=iters)
    else:
        exact = {"cg_iters": 60, "cg_tol": 1e-7}
        got = mr.admm(A.N, given, prior, rho=rho, iters=iters, **exact)
    (pull,) = torch.autograd.grad((got - truth).abs().square().sum(), given)
    size = float(mean.norm())
    spread = max(float((p - mean).norm()) / size for p in [*pulls, before])
    how |= {"prior": prior, "shape": tuple(b.shape), "spread": round(spread, 3)}
    return float((pull - mean).norm()) / size, 0.3 + 1.2 * spread, how


def told(seed, draw=draw):
    *_, priors, how = case(seed, draw)
    return f"{said(seed, draw)} {how} {priors}"


@pytest.mark.parametrize("some", range(4))
def test_random_solves_are_the_written_out_iterations(some):
    for seed in range(40 * some, 40 * (some + 1)):
        try:
            off, close = gap(seed)
        except NotImplementedError as why:
            assert str(why), told(seed)  # says what does not exist
            continue
        assert max(off.values()) < close, (off, told(seed))


#: Differentiated at one fixed shift these were 0.5 to 8 times their own size off.
LONG = [5, 7, 10, 19, 20, 22, 30, 47, 56, 87, 139]
#: Too far off, at the size of an image, while its momentum was given up too often.
LARGE = [970006, 970014, 970074, 970116]


@pytest.mark.parametrize("seed", [*LONG, *range(5)])
def test_the_gradient_of_a_long_solve(seed):
    off, close, how = long_gap(seed)
    assert off < close, (off, how)


@pytest.mark.parametrize("seed", LARGE)
def test_the_gradient_of_a_long_solve_of_an_image(seed):
    off, close, how = long_gap(seed, runs=2, sides=(64, 80, 96))
    assert off < close, (off, how)


@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_a_gradient_that_cannot_be_found_is_an_error(solver):
    """Of a step that throws the image about, so that no solve settles."""
    maps, mask, truth, _, b, *_ = long_case(0)
    A = mr.Sense(maps.to(torch.complex64), mask=mask)
    given = b.to(torch.complex64).requires_grad_()

    def wild(v, t):
        return torch.view_as_complex(torch.sin(9 * torch.view_as_real(v)))

    if solver == "fista":
        x = mr.fista(A.N, given, wild, step=0.9, iters=40)
    else:

        class Wild(mr.priors.Prior):
            def prox(self, v, step):
                return wild(v, step)

        x = mr.admm(A.N, given, Wild(), rho=0.2, iters=40)
    with pytest.raises(RuntimeError, match="gradient of this solve cannot be found"):
        x.abs().square().sum().backward()


@pytest.mark.parametrize("shape, axes", [((8, 6), 0), ((3, 2, 4, 5, 6), (0, 3))])
def test_differences_along_any_axes(shape, axes):
    """Also where there is no kernel: along the first axis of a slice, or of a frame."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    p = mr.priors.TotalVariation(axes, 0.1)
    G = p.transform(shape)
    d = differences_of(p, x)
    assert torch.allclose(G(x), d) and torch.allclose(G.H(d), back_of(p, d))


def main():
    given = [int(v) for v in sys.argv[1:]]
    if len(given) == 1:
        print(told(given[0]))
        print(gap(given[0]))
        return
    errors, wrong = collections.defaultdict(list), []
    for seed in range(*given):
        try:
            off, close = gap(seed)
        except Exception as e:  # noqa: BLE001
            last = traceback.extract_tb(e.__traceback__)[-1]
            where = f"{os.path.basename(last.filename)}:{last.lineno}"
            errors[f"{type(e).__name__} {where} {str(e)[:110]}"].append(seed)
            continue
        if seed % 4 == 0:
            far, most, how = long_gap(seed)
            if not far < most:
                wrong.append(seed)
                print(
                    f"{seed} gradient of a long solve {far:.2f}, {most:.2f} allowed",
                    how,
                )
        if not max(off.values()) < close:
            wrong.append(seed)
            print({k: f"{v:.1e}" for k, v in off.items()}, told(seed), flush=True)
    print(f"{len(wrong)} wrong: {wrong}")
    for what, seeds in sorted(errors.items(), key=lambda e: -len(e[1])):
        print(len(seeds), what, seeds[:6])


if __name__ == "__main__":
    main()
