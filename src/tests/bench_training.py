"""Small real trainings: the memory-saving way in half precision against plain PyTorch.

    python src/tests/bench_training.py [how=unrolled|pnp|deq] [net=unet|drunet|wcrr]
        [steps=300] [rate=1e-3] [device=cpu|cuda] [seed=0]

Adam, its rate falling to zero.  Both start from the same weights and see the same
synthetic volumes (ellipsoids with a smooth phase, four coils, a third of the phase
encodes, noise) in the same order:

- ours: ``mr.Unrolled`` or ``mr.FixedPoint`` of an ``mr.ADMMBlock``, implicit gradients
  of its solves, the network in bfloat16 and run again for its gradient;
- plain: ADMM written in PyTorch (``torch.fft``, conjugate gradients, the network in
  float32), all recorded; deep equilibrium by the textbook's iteration of the recorded
  step's gradient; WCRR's proximal step as gradient steps on its energy.

``how=pnp`` trains the network to take noise away, and then puts it into ``mr.admm``.
Printed: both losses on the way, the image errors of volumes not trained on, and the
parameters that got no gradient or did not move.  test_training.py is a short version.
"""

import copy
import sys
import time

import mrlang as mr
import torch
from torch import nn

SHAPE, COILS, RHO, ALPHA, LEVEL = (16, 24, 20), 4, 0.5, 1.2, 0.05
ITERS, INNER, DESCENT = 4, 12, 30


# --- data ----------------------------------------------------------------------------


def grid():
    axes = [torch.linspace(-1, 1, n) for n in SHAPE]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


def volumes(count, g):
    """Ellipsoids of random place, size and brightness, with a smooth phase."""
    at, out = grid(), []
    for _ in range(count):
        x = torch.zeros(SHAPE)
        for k in range(7):
            size = 0.85 if k == 0 else 0.1 + 0.4 * torch.rand(3, 1, 1, 1, generator=g)
            middle = 0.0 if k == 0 else torch.rand(3, 1, 1, 1, generator=g) - 0.5
            inside = (((at - middle) / size) ** 2).sum(0) < 1
            x += inside * (0.5 if k == 0 else torch.rand(1, generator=g) - 0.4)
        turn = (torch.randn(3, 1, 1, 1, generator=g) * at).sum(0)
        out.append(torch.polar(x.clamp(min=0), torch.zeros(())) * torch.exp(1j * turn))
    return torch.stack(out)


def encoding(g):
    at, maps = grid(), []
    for c in range(COILS):
        a = 2 * torch.pi * c / COILS
        middle = torch.tensor([0.0, 1.2, 0.0]) * torch.cos(torch.tensor(a))
        middle = middle + torch.tensor([0.0, 0.0, 1.2]) * torch.sin(torch.tensor(a))
        far = ((at - middle[:, None, None, None]) ** 2).sum(0)
        maps.append(torch.polar(torch.exp(-far / 2), at[0] + a))
    maps = torch.stack(maps)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = torch.rand(SHAPE[0], SHAPE[1], 1, generator=g) < 0.3
    mask[SHAPE[0] // 2 - 2 : SHAPE[0] // 2 + 2, SHAPE[1] // 2 - 3 : SHAPE[1] // 2 + 3] = True  # fmt: skip # noqa: E501
    return maps, mask.float()


# --- plain PyTorch -------------------------------------------------------------------

AXES = (-3, -2, -1)


def transform(x, inverse=False):
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    x = torch.fft.ifftshift(x, dim=AXES)
    return torch.fft.fftshift(f(x, dim=AXES, norm="ortho"), dim=AXES)


class Plain:
    def __init__(self, maps, mask):
        self.maps, self.mask = maps, mask

    def forth(self, x):
        return self.mask * transform(self.maps * x)

    def back(self, y):
        return (self.maps.conj() * transform(self.mask * y, True)).sum(0)

    def solve(self, b, rho, x, iters=INNER):
        """``(A^H A + rho) x = b`` by conjugate gradients, every operation recorded."""

        def system(p):
            return self.back(self.forth(p)) + rho * p

        def dot(a, c):
            return (a.conj() * c).sum().real

        r = b - system(x)
        p, size = r, dot(r, r)
        end = 1e-12 * float(dot(b, b).detach())
        for _ in range(iters):
            if float(size.detach()) <= end:
                break
            q = system(p)
            step = size / dot(p, q)
            x, r = x + step * p, r - step * q
            size, last = dot(r, r), size
            p = r + size / last * p
        return x

    def step(self, state, b, prior, rho, alpha, **more):
        x, z, u = state
        x = self.solve(b + rho * (z - u), rho, x, **more)
        v = alpha * x + (1 - alpha) * z + u
        z = prior(v, rho)
        return x, z, v - z

    def unrolled(self, b, prior, rho, alpha, iters=ITERS):
        state = (torch.zeros_like(b),) * 3
        for _ in range(iters - 1):
            state = self.step(state, b, prior, rho, alpha)
        x, z, u = state
        return self.solve(b + rho * (z - u), rho, x)

    def equilibrium(self, b, prior, rho, alpha, iters=60, tol=1e-4):
        """The tutorial of Kolter, Duvenaud and Johnson: the gradient at the fixed point
        goes through the recorded step again and again."""
        state = (torch.zeros_like(b),) * 3
        how = dict(iters=3 * INNER)
        with torch.no_grad():
            for _ in range(iters):
                old, state = state, self.step(state, b, prior, rho, alpha)
                if moved(state[1:], old[1:]) < tol:
                    break
        start = [v.detach().requires_grad_() for v in state]
        made = self.step(start, b, prior, rho, alpha, **how)
        out = [v.detach().requires_grad_() for v in made]

        class Point(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *values):
                return out[0].detach().clone()

            @staticmethod
            def backward(ctx, g):
                v = sent = [g, *(torch.zeros_like(g) for _ in out[1:])]
                for _ in range(iters):
                    sent = torch.autograd.grad(made, start, sent, retain_graph=True)
                    v, old = [a + c for a, c in zip(v, sent, strict=True)], v
                    if moved(v, old) < tol:
                        break
                return tuple(v)

        return Point.apply(*made)


def moved(new, old):
    far = sum((a - b).abs().square().sum() for a, b in zip(new, old, strict=True))
    return float((far / sum(a.abs().square().sum() for a in new)).sqrt())


def planes(x):
    return torch.stack([x.real, x.imag])[None]


def image(x):
    return torch.complex(x[0, 0], x[0, 1])


def energy(net, x, sigma):
    """WCRR as published: the image is turned, not the filters."""
    beta, scale = net._levels(x, sigma)
    weights, total = net._weights(), 0.0
    for dims in (None, (-3, -2), (-3, -1), (-2, -1)):
        f = x if dims is None else x.rot90(1, dims)
        for w in weights:
            f = torch.nn.functional.conv3d(f, w, padding=1)
        total = total + net._potential(f, beta, scale)[0].sum() / 4
    return total


# --- the two ways --------------------------------------------------------------------


class Less(nn.Module):
    """A network that does not expand by much, so that there is a fixed point."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *given):
        return 0.9 * self.net(*given)


def network(kind, how):
    if kind == "wcrr":
        return mr.nets.WCRR.pretrained().requires_grad_(True)
    if kind == "unet":
        net = mr.nets.UNet(2, widths=(8, 16))
    else:
        net = mr.nets.DRUNet(2, widths=(8, 16, 32), blocks=1)
        with torch.no_grad():  # a small one, untrained: begin with little of it
            for p in net.parameters():
                p.mul_(0.7)
    return Less(net) if how == "deq" else net


class Ours(nn.Module):
    def __init__(self, how, kind, net, dtype, tol=1e-4):
        super().__init__()
        self.how, self.level = how, None if kind == "unet" else LEVEL
        self.sigma = self.weight = None
        if kind == "wcrr":
            self.sigma = nn.Parameter(torch.tensor(LEVEL))
            self.weight = nn.Parameter(torch.tensor(0.05))
            self.prior = mr.priors.SmoothPrior(net, self.weight, sigma=self.sigma)
        else:
            more = dict(randshift=False, recompute=True, device=net_device(net))
            self.denoiser = mr.Denoiser(net, SHAPE, scale=None, dtype=dtype, **more)
            self.prior = mr.priors.ImplicitPrior(self.denoiser, sigma=self.level)
        if how == "pnp":
            self.net = net
            return
        block = mr.ADMMBlock(self.prior, rho=RHO, alpha=ALPHA, cg_iters=INNER)
        block.requires_grad_()
        if how == "deq":
            self.model = mr.FixedPoint(block, 60, tol)
        else:
            self.model = mr.Unrolled(block, ITERS)

    def forward(self, op, b):
        if self.how == "pnp":
            return self.prior.prox(b.clone(), 1.0)  # which may write into it
        return self.model(op.N, b)

    def reconstruct(self, op, b):
        if self.how != "pnp":
            return self(op, b)
        how = dict(rho=RHO, alpha=ALPHA, iters=8, cg_iters=INNER)
        return mr.admm(op.N, b, self.prior, **how)


def net_device(net):
    return next(net.parameters()).device


class Theirs(nn.Module):
    def __init__(self, how, kind, net):
        super().__init__()
        self.how, self.kind, self.net = how, kind, net
        if how != "pnp":
            self.rho = nn.Parameter(torch.tensor(RHO, dtype=torch.float64))
            self.alpha = nn.Parameter(torch.tensor(ALPHA, dtype=torch.float64))
        if kind == "wcrr":
            self.sigma = nn.Parameter(torch.tensor(LEVEL))
            self.weight = nn.Parameter(torch.tensor(0.05))

    def prior(self, v, rho):
        if self.kind == "unet":
            return image(self.net(planes(v)))
        if self.kind == "drunet":
            return image(self.net(planes(v), torch.tensor([LEVEL], device=v.device)))
        # Gradient steps of a fixed length.  The bound of the curvature is far from
        # reached by an image, so longer ones than it allows converge.
        v, z = planes(v), planes(v)
        step = 1 / (float(rho.detach() if isinstance(rho, torch.Tensor) else rho) + 1.8)
        for _ in range(DESCENT):
            with torch.enable_grad():
                p = z if z.requires_grad else z.detach().requires_grad_()
                e = energy(self.net, p, self.sigma)
                keep = torch.is_grad_enabled() and v.requires_grad
                (g,) = torch.autograd.grad(e, p, create_graph=keep or RECORD[0])
            z = z - (self.weight * g + rho * (z - v)) * step
        return image(z)

    def forward(self, op, b):
        if self.how == "pnp":
            return self.prior(b, 1.0)
        run = op.equilibrium if self.how == "deq" else op.unrolled
        return run(b, self.prior, self.rho, self.alpha)

    def reconstruct(self, op, b):
        if self.how != "pnp":
            return self(op, b)
        return op.unrolled(b, self.prior, RHO, ALPHA, iters=8)


#: Whether plain WCRR records its inner steps.
RECORD = [True]


# --- training ------------------------------------------------------------------------


def error(got, want):
    return float((got - want).norm() / want.norm())


def train(model, op, pairs, tests, steps, rate):
    """The losses, the errors on ``tests``, the seconds, and the names of parameters
    without a gradient, or that stay where they were."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    before = {n: p.detach().clone() for n, p in named.items()}
    seen, losses = set(), []
    learn = torch.optim.Adam(named.values(), rate)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(learn, steps)
    start = time.perf_counter()
    for k in range(steps):
        given, want = pairs[k % len(pairs)]
        learn.zero_grad(set_to_none=True)
        loss = (
            model(op, given) - want
        ).abs().square().sum() / want.abs().square().sum()
        loss.backward()
        seen |= {n for n, p in named.items() if p.grad is not None and p.grad.any()}
        learn.step()
        slower.step()
        losses.append(float(loss.detach()))
    took = time.perf_counter() - start
    RECORD[0] = False
    with torch.no_grad():
        errors = [error(model.reconstruct(op, b), x) for b, x in tests]
    RECORD[0] = True
    still = [n for n, p in named.items() if torch.equal(p.detach(), before[n])]
    return losses, errors, took, sorted(set(named) - seen), still


def train_ours(how, kind, steps, **more):
    return both(how, kind, steps, plainly=False, **more)[0]


def both(how, kind, steps, rate=1e-3, seed=0, device="cpu", dtype=torch.bfloat16, tol=1e-4, plainly=True):  # fmt: skip # noqa: E501
    """Ours, then plain: what ``train`` returns for each."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    maps, mask = (v.to(device) for v in encoding(g))
    x = volumes(10, g).to(device)
    plain = Plain(maps, mask)
    A = mr.Sense(maps, mask=mask)

    def noise(shape):
        return torch.randn(shape, dtype=torch.complex64, generator=g).to(device)

    data = [plain.back(plain.forth(v) + 0.02 * noise(maps.shape)) for v in x]
    pairs = list(zip(data[:8], x[:8], strict=True))
    if how == "pnp":
        pairs = [(v + LEVEL * noise(SHAPE), v) for v in x[:8]]
    tests = list(zip(data[8:], x[8:], strict=True))
    net = network(kind, how).to(device)
    same = copy.deepcopy(net)
    how_long = tests, steps, rate
    ours = train(Ours(how, kind, net, dtype, tol), A, pairs, *how_long)
    if not plainly:
        return (ours,)
    return ours, train(Theirs(how, kind, same), plain, pairs, *how_long)


def main():
    given = dict(a.split("=", 1) for a in sys.argv[1:])
    how, kind = given.get("how", "unrolled"), given.get("net", "unet")
    steps, rate = int(given.get("steps", 300)), float(given.get("rate", 1e-3))
    more = dict(seed=int(given.get("seed", 0)), device=given.get("device", "cpu"))
    dtype = getattr(torch, given.get("dtype", "bfloat16"))
    made = both(how, kind, steps, rate, dtype=dtype, **more)
    print(f"{how}, {kind}, {steps} steps")
    marks = sorted({0, 8, steps // 4, steps // 2, steps - 8})
    for name, (losses, errors, took, without, still) in zip(("ours", "plain"), made, strict=True):  # fmt: skip # noqa: E501
        means = " ".join(f"{sum(losses[m : m + 8]) / 8:.3e}" for m in marks)
        print(f"  {name:5} {took:6.1f} s; loss from step {marks}: {means};",
              "errors", " ".join(f"{e:.4f}" for e in errors))  # fmt: skip
        if without or still:
            print("    no gradient:", without, "; did not move:", still)


if __name__ == "__main__":
    main()
