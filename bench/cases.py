"""The main cases that every merge is timed on (bench/round.py), one list for all
benchmarks: bench/limits.py can put its counts beside them by ``name``.

Sizes can be read without a card and without any array::

    from cases import CASES
    CASES["normal-radial-256x256x256-c4"].shape

    case = CASES[name]
    run = case.build(case.data("cuda"))   # the operator, or all a solve needs
    x = run.apply()
    run.error(x)

Names are kind-shape-cCOILS-rRANK, ``k24`` where the coils are k-space kernels of that
size.  A name stands for its problem: change the problem, change the name, or rounds are
compared that cannot be.  What runs is what mrlang chooses by itself.
"""

from __future__ import annotations

import math
import pathlib
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("bench", "src/tests", "tools")]

KERNEL, FRAMES = 24, 20


@dataclass
class Run:
    """``apply()`` is timed; ``error(x)`` is how far its result is off, relative."""

    apply: Callable[[], torch.Tensor]
    error: Callable[[torch.Tensor], float] | None


@dataclass(frozen=True)
class Case:
    kind: str
    shape: tuple[int, ...]  # z, y, x
    coils: int = 0
    rank: int = 1
    iters: int = 1  # ms are of one of these
    kernels: int = 0
    budget: str | None = None  # of mr.memory, beside the data
    reference: str = ""  # what the error is against
    whole: str = "a call"  # what ms is of

    @property
    def name(self) -> str:
        name = f"{self.kind}-{'x'.join(map(str, self.shape))}"
        name += f"-c{self.coils}" if self.coils else ""
        name += f"-r{self.rank}" if self.rank > 1 else ""
        name += f"-k{self.kernels}" if self.kernels else ""
        return name + (f"-in{self.budget}" if self.budget else "")

    def small(self, by: int = 4) -> Case:
        """The same problem on a small grid, for a try on a processor."""
        shape = tuple(max(8, n // by // 2 * 2) for n in self.shape)
        return replace(self, shape=shape, kernels=min(self.kernels, 6), budget=None)

    def data(self, device) -> tuple:
        """Everything that a user would hold already."""
        return KINDS[self.kind][0](self, torch.device(device))

    def build(self, data: tuple) -> Run:
        return KINDS[self.kind][1](self, *data)


# --- data ---


def _generator():
    # On the host: the same numbers on every card.
    return torch.Generator().manual_seed(0)


def _scene(c: Case, device):
    """Smooth coils of unit root sum of squares, and an object per coefficient."""
    from bench_epi import scene

    with torch.device(device):
        maps, image = scene(c.shape, c.coils)
        if c.rank > 1:
            z = torch.linspace(-1, 1, c.shape[0])[:, None, None]
            each = [image * torch.cos((k + 1) * z) / (k + 1) for k in range(c.rank)]
            image = torch.stack(each)
    return maps, image


def _basis(rank: int, frames: int, device):
    t = torch.arange(1, frames + 1) / frames * 1.5
    signals = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
    return torch.linalg.svd(signals, full_matrices=False)[2][:rank].to(device)


def _spokes(n: int, count: int):
    """Diameters in golden means of a sphere, ``(count, 2 n, 3)``."""
    i = torch.arange(count).double()
    z = 2 * (i * 0.4656 % 1) - 1
    turn, r = 2 * math.pi * (i * 0.6823 % 1), (1 - z * z).sqrt()
    way = torch.stack([r * turn.cos(), r * turn.sin(), z], -1)
    along = torch.arange(2 * n) / 2 - n / 2
    return (way[:, None] * along[:, None]).float()


def _off(want: torch.Tensor):
    return lambda x: float((x - want).norm() / want.norm())


# --- Cartesian ------------------------------------------------------------------------


def _points(c, device):
    maps, x = _scene(c, device)
    mask = (torch.rand(c.shape, generator=_generator()) < 0.3).float()
    return maps, x, mask.to(device)


def _lines(c, device):
    """Phase encodes, the readout in full: one pattern, or one a frame."""
    maps, x = _scene(c, device)
    frames = (FRAMES,) if c.rank > 1 else ()
    kept = 0.15 if frames else 0.4
    mask = torch.rand(*frames, *c.shape[:2], 1, generator=_generator()) < kept
    nz, ny = c.shape[:2]
    mask[..., nz // 2 - 2 : nz // 2 + 2, ny // 2 - 4 : ny // 2 + 4, :] = True
    return maps, x, mask.float().to(device)


def _echo_planar(c, device):
    from bench_epi import lattice

    maps, x = _scene(c, device)
    return maps, x, lattice(c.shape, 4, 2, 0.75)[:, :, None].float().to(device)


def _written_out(maps, table, x):
    """``A^H A x`` by torch.fft, a coil at a time.  ``table``: a weight at every point
    of k-space, or a matrix across coefficients in front of it."""
    axes = tuple(range(1 - maps.dim(), 0))
    order = torch.fft.ifftshift(table, axes)
    y = torch.zeros_like(x)
    for m in maps:
        # The signs of a centred transform cancel but for the order of the pattern.
        k = torch.fft.fftn(torch.fft.ifftshift(m * x, axes), dim=axes)
        if table.dim() > maps.dim():
            k = sum(order[:, j] * k[j] for j in range(len(k)))
        else:
            k = k * order
        y += m.conj() * torch.fft.fftshift(torch.fft.ifftn(k, dim=axes), axes)
    return y


def _across(basis, count):
    """The matrix across coefficients: ``count`` samples a frame at every point."""
    return torch.einsum("af,bf,f...->ab...", basis, basis, count)


def _sense(c, maps, **how):
    import mrlang as mr

    shape = (c.rank, *c.shape) if c.rank > 1 else c.shape
    return mr.Sense(maps, shape, kernels=c.kernels or False, **how)


def _as_encoded(c, maps):
    """The maps that kernels stand for."""
    import mrlang as mr

    if not c.kernels:
        return maps
    return mr.kernels_to_maps(mr.coil_kernels(maps, c.kernels), c.shape)


def _normal(c, maps, x, mask):
    N = _sense(c, maps, mask=mask).N
    return Run(lambda: N(x), lambda y: _off(_written_out(maps, mask, x))(y))


def _gridded(c, device):
    """Samples on the grid, as after iGROG: half as many as it has points."""
    maps, x = _scene(c, device)
    count = math.prod(c.shape) // (2 * FRAMES)
    g = _generator()
    at = [torch.randint(0, n, (FRAMES, count), generator=g) for n in c.shape]
    at = torch.stack(at, -1).to(device)
    return maps, x, at, _basis(c.rank, FRAMES, device)


def _gridded_normal(c, maps, x, positions, basis):
    N = _sense(c, maps, positions=positions, basis=basis).N

    def error(y):
        nz, ny, nx = c.shape
        table = torch.zeros(c.rank, c.rank, nz * ny * nx, device=x.device)
        for f in range(FRAMES):
            z, j, i = positions[f].unbind(-1)
            seen = torch.bincount((z * ny + j) * nx + i, minlength=nz * ny * nx)
            for a in range(c.rank):
                for b in range(c.rank):
                    table[a, b].add_(seen, alpha=float(basis[a, f] * basis[b, f]))
        table = table.view(c.rank, c.rank, *c.shape)
        return _off(_written_out(_as_encoded(c, maps), table, x))(y)

    return Run(lambda: N(x), error)


def _cine(c, device):
    """Frames of a slice, each with lines of its own."""
    frames, *plane = c.shape
    maps, x = _scene(replace(c, shape=(1, *plane)), device)
    turn = torch.linspace(0, 1, frames, device=device)[:, None, None]
    mask = torch.rand(frames, plane[0], 1, generator=_generator()) < 0.3
    return maps[:, 0], x * (1 + 0.3 * turn), mask.float().to(device)


def _cine_normal(c, maps, x, mask):
    import mrlang as mr

    N = mr.Sense(maps, mask=mask, basis=(None,)).N
    return Run(lambda: N(x), lambda y: _off(_written_out(maps, mask, x))(y))


def _wave(c, device):
    import mrlang as mr

    maps, x = _scene(c, device)
    nz, ny, nx = c.shape
    psf = mr.wave_psf(3 * nx, (nz, ny), 4.0, 18000.0, 8, 5.0, 0.1).to(device)
    mask = (torch.rand(nz, ny, 1, generator=_generator()) < 0.3).float().to(device)
    return maps, x, psf, mask.expand(nz, ny, 3 * nx).contiguous()


def _wave_normal(c, maps, x, psf, mask):
    import mrlang as mr

    N = mr.Wave(maps, psf.shape[-1], psf, mask=mask).N

    def error(y):  # by torch.fft: the readout filled up, its PSF, then the other axes
        def turned(v, axes, back=False):
            f = torch.fft.ifftn if back else torch.fft.fftn
            v = f(torch.fft.ifftshift(v, axes), dim=axes, norm="ortho")
            return torch.fft.fftshift(v, axes)

        n, wide = c.shape[-1], psf.shape[-1]
        at, want = wide // 2 - n // 2, torch.zeros_like(y)
        for m in maps:
            k = torch.nn.functional.pad(m * x, (at, wide - n - at))
            k = turned(turned(k, (2,)) * psf, (0, 1)) * mask
            k = turned(turned(k, (0, 1), True) * psf.conj(), (2,), True)
            want += m.conj() * k[..., at : at + n]
        return _off(want)(y)

    return Run(lambda: N(x), error)


def _ramp(c, device):
    """A frame's readouts, sampled twice as densely (bench_partial_fourier.py)."""
    from bench_epi import lattice

    n, lines = c.shape[-1], int(lattice(c.shape, 4, 2, 0.75).sum())
    taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.4, 2 * n))
    y = torch.randn(
        c.coils, lines, 2 * n, dtype=torch.complex64, generator=_generator()
    )
    return taken, (torch.arange(n) - n // 2) / n, y.to(device)


def _ramp_resampling(c, taken, grid, y):
    import mrlang as mr

    n = c.shape[-1]
    R = mr.RampResampling(taken.to(y.device), grid.to(y.device), n, y.shape)

    def error(x):  # the definition: least squares for the object, then its transform
        at = torch.arange(n, dtype=torch.float64) - n // 2
        E, T = (
            torch.exp(-2j * math.pi * torch.outer(k.double(), at))
            for k in (taken, grid)
        )
        ridge = 1e-6 * len(taken) * torch.eye(n, dtype=E.dtype)
        W = T @ torch.linalg.solve(E.mH @ E + ridge, E.mH)
        return _off(y @ W.mT.to(y))(x)

    return Run(lambda: R(y), error)


# --- off the grid ---


def _radial(c, device):
    maps, x = _scene(c, device)
    n = c.shape[-1]
    if c.rank == 1:
        return maps, x, _spokes(n, n * n // 4).to(device), None
    traj = _spokes(n, 200 * (n // 4)).reshape(200, -1, 3).to(device)
    return maps, x, traj, _basis(c.rank, 200, device)


def _radial_normal(c, maps, x, traj, basis):
    N = _sense(c, maps, traj=traj, basis=basis).N

    def error(y):  # gridded, both ways, as exactly as single precision allows
        fine = dict(tolerance=1e-6, upsampling=2.0, toeplitz=False)
        A = _sense(c, maps, traj=traj, basis=basis, **fine)
        return _off(A.H(A(x)))(y)

    return Run(lambda: N(x), error)


def _stack(c, device):
    from stack import spokes

    maps, x = _scene(c, device)
    traj = spokes(12, c.shape[0], c.shape[-1], max(4, c.shape[-1] // 8))
    return maps, x, traj.to(device), _basis(c.rank, 12, device)


# --- solves ---


def _solve(c, encoding, solver):
    """``solver(N, b, weight, step)`` on data without noise."""
    import mrlang as mr

    A, x = encoding
    N = A.N
    # On the grid the samples of all coils and frames would be the peak of the setup.
    b = A.H(A(x)) if c.kind in ("cg-radial", "cg-stack") else N(x)
    weight = 1e-3 * float(b.abs().max())
    step = 0.95 / float(mr.max_eig(N, b)) if c.kind.startswith("fista") else None
    return Run(lambda: solver(N, b, weight, step), _off(x))


def _cg(c, maps, x, mask):
    import mrlang as mr

    A = _sense(c, maps, mask=mask)
    return _solve(c, (A, x), lambda N, b, *_: mr.cg(N, b, iters=c.iters, tol=0.0))


def _off_resonance(c, device):
    """Echo planar with a field map and the time of every line (epi_whole.py)."""
    from protocols import SPACING, field_map

    maps, x, mask = _echo_planar(c, device)
    ny = c.shape[1]
    times = SPACING["col32"] * ((torch.arange(ny) - ny // 2) / 4)[:, None]
    return maps, x, mask, (field_map(c.shape).to(device), times)


def _cg_known_phase(c, maps, x, mask, field=None):
    import mrlang as mr

    phase = torch.polar(torch.ones_like(x.real), torch.zeros_like(x.real))
    A = _sense(c, maps, mask=mask, phase=phase)
    if field is not None:
        A = mr.FieldCorrected(A, *field)
    return _solve(
        c, (A, x), lambda N, b, *_: mr.cg(N, b, lam=1e-3, iters=c.iters, tol=0.0)
    )


def _cg_off_grid(c, maps, x, traj, basis):
    import mrlang as mr

    A = _sense(c, maps, traj=traj, basis=basis)
    return _solve(c, (A, x), lambda N, b, *_: mr.cg(N, b, iters=c.iters, tol=0.0))


def _wavelet(c, maps, x, mask):
    import mrlang as mr

    A = _sense(c, maps, mask=mask)

    def solver(N, b, weight, step):
        prior = mr.priors.Wavelet((0, 1, 2), weight)
        return mr.fista(N, b, prior, step=step, iters=c.iters)

    return _solve(c, (A, x), solver)


def _total_variation(c, maps, x, mask):
    import mrlang as mr

    A = _sense(c, maps, mask=mask)

    def solver(N, b, weight, step):
        prior = mr.priors.TotalVariation((0, 1, 2), weight)
        return mr.admm(N, b, prior, iters=c.iters, cg_iters=5)

    return _solve(c, (A, x), solver)


def _low_rank(c, maps, x, mask):
    import mrlang as mr

    A = _sense(c, maps, mask=mask, basis=_basis(c.rank, FRAMES, x.device))

    def solver(N, b, weight, step):
        prior = mr.priors.LocallyLowRank((-3, -2, -1), weight, block=8)
        return mr.fista(N, b, prior, step=step, iters=c.iters)

    return _solve(c, (A, x), solver)


# --- signal models ---


def _fingerprints(c, device):
    g = _generator()
    T1 = (300 + 2700 * torch.rand(c.shape, generator=g)).to(device)
    T2 = (20 + 280 * torch.rand(c.shape, generator=g)).to(device)
    return T1, T2, 60 * torch.rand(500, generator=g)


def _fit_without_encoding(c, T1, T2, flips):
    """T1 and T2 of every voxel from 500 pulses (bench_fits.py)."""
    import mrlang as mr

    bounds = {"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
    M = mr.MRF(flips, 12.0, TI=20.0).operator(c.shape, "T1", "T2", bounds=bounds)
    truth = M.initial(1.0, T1=T1, T2=T2)
    y = M(truth)
    x0 = M.initial(1.0, T1=torch.full_like(T1, 1000), T2=torch.full_like(T2, 80))
    # The two maps; the amplitude is found in closed form.
    fit = lambda: mr.varpro(M, y, x0, iters=c.iters)[0][:2]  # noqa: E731
    return Run(fit, _off(truth[:2]))


def _scan(c, device):
    """Inversion and a balanced readout, 40 images with spokes of their own, coils
    unknown: the volume of bench_volume_bloch.py."""
    import bench_volume_bloch as bloch
    import mrlang as mr

    n = c.shape[-1]
    tissue, _, maps = (t.to(device) for t in bloch.scene(n, c.coils))
    traj = bloch.spokes(n).to(device)
    known = [[1e3 / a, 1e3 / b / bloch.T2_SCALE, m] for a, b, m in bloch.TISSUES]
    signals = bloch.model((3,))(torch.tensor(known, dtype=torch.complex64).mT)
    signals = signals.to(device)
    y = torch.empty(c.coils, *traj.shape[:2], dtype=torch.complex64, device=device)
    for t in range(len(traj)):
        image = torch.einsum("t,t...->...", signals[t], tissue.to(signals.dtype))
        A = mr.NUFFT(traj[t], maps.shape, tolerance=1e-5, upsampling=2.0)
        y[:, t] = A(maps * image)
    return y, traj, tissue


def _bloch_fit(c, y, traj, tissue):
    """The whole fit of bench_volume_bloch.py, its start by nlinv included, with
    fewer steps.  The error is that of T1 inside the tissues."""
    import bench_volume_bloch as bloch
    import mrlang as mr

    G = mr.JointCoils(bloch.model(c.shape), c.coils)
    P = mr.priors
    real = P.Parts((2, P.RealAbove(1e-3)), (1, None))
    real = P.Successive(P.Wavelet((-3, -2, -1), 1.0, joint_axes=0), real)
    prior = P.Parts((3, real), (G.pages, None))
    ridge = torch.tensor([0.0] * 3 + [1.0] * G.pages).reshape(-1, 1, 1, 1)
    how = bloch.SETTINGS | {"prior": prior, "ridge": ridge, "iters": c.iters}
    how |= {"cg_iters": 20}

    def fit():
        data, psf = bloch.scaled(y, traj, c.shape)
        x0 = bloch.start(y, traj, G, data / psf)
        F = psf * (mr.DynamicNUFFT(traj, G.oshape) @ G)
        x = mr.irgnm(F, y * data, x0, precond=mr.Voxelwise(), **how)
        return x[:3].clone()

    def error(x):
        known = torch.tensor([1e3 / t[0] for t in bloch.TISSUES], device=x.device)
        want = torch.einsum("t,t...->...", known, tissue)
        # Away from the edges of a tissue, where a voxel holds two.
        inside = torch.nn.functional.max_pool3d(-tissue, 3, 1, 1).amin(0) < 0
        return _off(want[inside])(x[0].real[inside])

    return Run(fit, error)


# --- networks ---


def _training(c, maps, x, mask):
    """A step of MoDL with a U-Net on all coefficients; its result are the gradients."""
    import mrlang as mr

    A = _sense(c, maps, mask=mask, basis=_basis(c.rank, FRAMES, x.device))
    N = A.N
    b = N(x)
    scale = float(b.abs().max())
    b, want = b / scale, x / scale
    torch.manual_seed(0)
    net = mr.nets.UNet(2 * c.rank).to(x.device)
    how = dict(device=x.device.type, dtype=torch.bfloat16, randshift=False)
    D = mr.Denoiser(net, 32, scale=None, channels=1, **how)
    prior = mr.priors.ImplicitPrior(D)
    block = mr.ADMMBlock(prior, rho=0.5, alpha=1.0, cg_iters=10, cg_tol=0.0)
    model = mr.Unrolled(block, 4)

    def step():
        net.zero_grad(set_to_none=True)
        (model(N, b) - want).abs().square().sum().backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        return torch.cat([g.flatten() for g in grads])

    return Run(step, None)


KINDS = {
    "normal-points": (_points, _normal),
    "normal-lines": (_lines, _normal),
    "normal-epi": (_echo_planar, _normal),
    "normal-igrog": (_gridded, _gridded_normal),
    "normal-cine": (_cine, _cine_normal),
    "normal-wave": (_wave, _wave_normal),
    "normal-radial": (_radial, _radial_normal),
    "ramp-epi": (_ramp, _ramp_resampling),
    "cg-lines": (_lines, _cg),
    "cg-epi": (_echo_planar, _cg_known_phase),
    "cg-epi-field": (_off_resonance, _cg_known_phase),
    "cg-radial": (_radial, _cg_off_grid),
    "cg-stack": (_stack, _cg_off_grid),
    "fista-wavelet-lines": (_lines, _wavelet),
    "admm-tv-lines": (_lines, _total_variation),
    "fista-llr-lines": (_lines, _low_rank),
    "fit-epg": (_fingerprints, _fit_without_encoding),
    "fit-bloch-radial": (_scan, _bloch_fit),
    "train-unet-lines": (_lines, _training),
}

OUT, FINE, TRUTH = "torch.fft, written out", "gridding at 1e-6", "the known image"
EACH = "an iteration"
_ALL = (
    Case("normal-points", (256, 256, 256), 8, reference=OUT),
    Case("normal-lines", (40, 256, 256), 8, reference=OUT),  # few slices
    Case("normal-cine", (20, 384, 384), 8, reference=OUT),
    Case("normal-epi", (32, 432, 496), 12, reference=OUT),
    Case("ramp-epi", (32, 432, 496), 12, reference="its definition in float64"),
    Case("normal-wave", (64, 256, 256), 8, reference=OUT),
    Case("normal-igrog", (256, 256, 256), 6, 4, kernels=KERNEL, reference=OUT),
    Case("normal-radial", (256, 256, 256), 4, reference=FINE),
    Case("normal-radial", (192, 192, 192), 4, 4, reference=FINE),
    # Solves end early once they are solved: few iterations, so that ms are of all.
    Case("cg-lines", (256, 256, 256), 8, iters=5, reference=TRUTH, whole=EACH),
    Case("cg-epi", (32, 432, 496), 12, iters=5, reference=TRUTH, whole=EACH),
    # Kernels of its own; without them it would be 8 times slower and nothing else.
    Case("cg-epi-field", (32, 432, 496), 12, iters=5, reference=TRUTH, whole=EACH),
    Case("cg-stack", (128, 256, 256), 6, 4, 5, reference=TRUTH, whole=EACH),
    Case("cg-radial", (192, 192, 192), 6, 4, 5, KERNEL, "1G", TRUTH, EACH),
    Case("fista-wavelet-lines", (256, 256, 256), 8, iters=5, reference=TRUTH,
         whole=EACH),
    Case("admm-tv-lines", (192, 192, 192), 8, iters=5, reference=TRUTH, whole=EACH),
    Case("fista-llr-lines", (192, 192, 192), 8, 4, 5, KERNEL, reference=TRUTH,
         whole=EACH),
    Case("fit-epg", (256, 256), iters=10, reference="the known T1 and T2",
         whole=EACH),
    Case("fit-bloch-radial", (64, 64, 64), 8, iters=3, reference="the known R1",
         whole="a Newton step, start included"),
    Case("train-unet-lines", (96, 96, 96), 6, 4, whole="a training step"),
)  # fmt: skip
CASES = {c.name: c for c in _ALL}
