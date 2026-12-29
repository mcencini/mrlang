"""First and second derivatives of every operator, with respect to its input and to
every array it is made of, against the same thing written out in double precision.

A new operator joins with one entry of ``CASES``: the arrays it is made of, how it is
made of them, and what it does, in plain PyTorch.  The adjoint and the normal operator
of the written-out one are its own derivative, so that they need no line.

A derivative that does not exist has to say so: an array that is not differentiated is
listed in ``fixed`` and must raise an error that names it, never be left out in silence.
"""

import dataclasses
import math
from collections.abc import Callable

import mrlang as mr
import pytest
import torch
from mrlang._rigid import _turning

PARTS = "forward", "adjoint", "normal"
CASES: dict[str, "Case"] = {}


@dataclasses.dataclass
class Case:
    arrays: dict[str, torch.Tensor]
    make: Callable  # of the arrays, in single precision: the operator
    does: Callable  # of the input and the arrays: its output, written out
    fixed: tuple[str, ...] = ()  # arrays without a derivative
    close: float = 2e-5
    real: bool = False  # linear over the real numbers only


def case(name, arrays, make, does, **how):
    CASES[name] = Case(arrays, make, does, **how)


# --- written out ----------------------------------------------------------------------

G = torch.Generator().manual_seed(1)


def single(t):
    return t.to(torch.complex64 if t.is_complex() else torch.float32)


def cplx(*shape):
    return torch.randn(*shape, dtype=torch.complex128, generator=G)


def real(*shape):
    return torch.randn(*shape, dtype=torch.float64, generator=G)


def fft(x, d, inverse=False):
    axes = tuple(range(-d, 0))
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    x = f(torch.fft.ifftshift(x, axes), dim=axes, norm="ortho")
    return torch.fft.fftshift(x, axes)


def nufft(x, traj):
    """``x`` (..., *spatial) at ``traj`` (*samples, d): the exponentials."""
    spatial = x.shape[-traj.shape[-1] :]
    r = [torch.arange(n, dtype=torch.float64) - n // 2 for n in spatial]
    r = torch.stack(torch.meshgrid(*r, indexing="ij"), -1).reshape(-1, len(spatial))
    k = traj.flip(-1) / torch.tensor(spatial, dtype=torch.float64)
    E = torch.exp(-2j * math.pi * (k @ r.T)) / math.sqrt(math.prod(spatial))
    return torch.einsum(
        "...r,sr->...s", x.flatten(-len(spatial)), E.flatten(0, -2)
    ).reshape(*x.shape[: -len(spatial)], *traj.shape[:-1])


def padded(x, shape):
    """The last axes zero-filled about the centre."""
    pad = []
    for n, m in zip(reversed(shape), reversed(x.shape), strict=False):
        pad += [n // 2 - m // 2, n - m - (n // 2 - m // 2)]
    return torch.nn.functional.pad(x, pad)


# --- the operators --------------------------------------------------------------------

S, V = (8, 10), (4, 6, 8)  # a slice, a volume
C, T, K = 3, 5, 2  # coils, frames, coefficients
MAPS, VMAPS = cplx(C, *S), cplx(C, *V)
MASK = (torch.rand(S, generator=G) < 0.6).double()
MASKS = (torch.rand(T, *S, generator=G) < 0.6).double()
BASIS = torch.linalg.qr(real(T, K))[0].T.contiguous()
TRAJ = (torch.rand(T, 40, 2, generator=G, dtype=torch.float64) - 0.5) * 7
VTRAJ = (torch.rand(60, 3, generator=G, dtype=torch.float64) - 0.5) * 4
W, FW = (
    0.5 + torch.rand(40, generator=G).double(),
    0.5 + torch.rand(T, 40, generator=G).double(),
)
OFF = 3e-3  # the error of the transform off the grid, at its default tolerance

case("Multiply", {"w": cplx(C, *S)}, lambda w: mr.Multiply(w, S), lambda x, w: w * x)
case(
    "Multiply, real weights",
    {"w": real(C, *S)},
    lambda w: mr.Multiply(w, S),
    lambda x, w: w * x,
)
case("Diagonal", {"d": cplx(*S)}, lambda d: mr.Diagonal(d), lambda x, d: d * x)
case(
    "Diagonal, broadcast",
    {"d": cplx(S[0], 1)},
    lambda d: mr.Diagonal(d, (C, *S)),
    lambda x, d: d * x,
)
case("Coils", {"maps": MAPS}, lambda maps: mr.Coils(maps, S), lambda x, maps: maps * x)
case(
    "Coils of a series",
    {"maps": MAPS},
    lambda maps: mr.Coils(maps[:, None], (T, *S)),
    lambda x, maps: maps[:, None] * x,
)


def maps_of(kernels, shape):
    return fft(padded(kernels, shape), len(shape), True)


KERNELS = cplx(C, 4, 4)
case(
    "CoilKernels",
    {"kernels": KERNELS},
    lambda kernels: mr.CoilKernels(kernels, S),
    lambda x, kernels: maps_of(kernels, S) * x,
)
case(
    "Mix",
    {"m": cplx(T, K)},
    lambda m: mr.Mix(m, (K, *S)),
    lambda x, m: torch.einsum("tk,k...->t...", m, x),
)
case(
    "Mix, real",
    {"m": real(T, K)},
    lambda m: mr.Mix(m, (K, *S)),
    lambda x, m: torch.einsum("tk,k...->t...", m + 0j, x),
)
case(
    "Mix at every voxel",
    {"m": cplx(T, K, *S)},
    lambda m: mr.Mix(m, (K, *S)),
    lambda x, m: torch.einsum("tkyx,kyx->tyx", m, x),
)


def hermitian(p):  # of rank 2: (0, 0), (0, 1), (1, 1), real on the diagonal
    a, b, d = p[0].real + 0j, p[1], p[2].real + 0j
    return torch.stack([torch.stack([a, b]), torch.stack([b.conj(), d])])


PACKED = cplx(3, *S)
PACKED[[0, 2]] = PACKED[[0, 2]].real + 0j
case(
    "Mix, packed",
    {"p": PACKED},
    lambda p: mr.Mix(p, (K, *S), packed=True),
    lambda x, p: torch.einsum("tkyx,kyx->tyx", hermitian(p), x),
)
case(
    "RealPart",
    {"scale": cplx(*S)},
    lambda scale: mr.RealPart((K, *S), 1, scale),
    lambda x, scale: torch.cat([scale * x[:1].real, x[1:]]),
    real=True,
)
case(
    "RealImage",
    {"phase": real(*S)},
    lambda phase: mr.RealImage(torch.polar(torch.ones_like(phase), phase)),
    lambda x, phase: torch.exp(1j * phase) * x.real,
    real=True,
)


def convolved(x, kernel):
    """Circular, about the kernel's middle."""
    out = 0
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            shift = i - kernel.shape[0] // 2, j - kernel.shape[1] // 2
            out = out + kernel[i, j] * x.roll(shift, (-2, -1))
    return out


case(
    "Convolve",
    {"kernel": cplx(3, 3)},
    lambda kernel: mr.Convolve(kernel, S, (0, 1), "wrap"),
    convolved,
)
case(
    "Sampling",
    {"mask": MASK},
    lambda mask: mr.Sampling(mask, (C, *S)),
    lambda x, mask: mask * x,
)
case("FFT", {}, lambda: mr.FFT((C, *S), (1, 2)), lambda x: fft(x, 2))
case(
    "Gradient",
    {},
    lambda: mr.Gradient(S),
    lambda x: torch.stack([x.roll(-1, a) - x for a in (0, 1)]),
)
case("Resize", {}, lambda: mr.Resize((12, 14), S), lambda x: padded(x, (12, 14)))
case("Roll", {}, lambda: mr.Roll(S, 3), lambda x: x.roll(3, -1))
case("Permute", {}, lambda: mr.Permute(V, (2, 0, 1)), lambda x: x.permute(2, 0, 1))
case("Reshape", {}, lambda: mr.Reshape((80,), S), lambda x: x.reshape(80))
case("Extract", {}, lambda: mr.Extract((1, 2), (5, 6), S), lambda x: x[1:6, 2:8])
case("Identity", {}, lambda: mr.Identity(S), lambda x: x * 1)
case(
    "NUFFT",
    {"traj": TRAJ[0], "weights": W},
    lambda traj, weights: mr.NUFFT(traj, S, weights=weights),
    lambda x, traj, weights: weights * nufft(x, traj),
    close=OFF,
)
case("NUFFT, 3-D", {"traj": VTRAJ}, lambda traj: mr.NUFFT(traj, V), nufft, close=OFF)


def framed(x, traj, weights, basis):  # (..., K, *spatial) -> (..., T, samples)
    each = [
        nufft(torch.einsum("k,...kyx->...yx", basis[:, t] + 0j, x), traj[t])
        for t in range(T)
    ]
    return weights * torch.stack(each, -2)


def dynamic(x, traj, weights):
    return weights * torch.stack(
        [nufft(x[..., t, :, :], traj[t]) for t in range(T)], -2
    )


SERIES = {"traj": TRAJ, "weights": FW}
case(
    "NUFFT, basis",
    {**SERIES, "basis": BASIS},
    lambda traj, weights, basis: mr.NUFFT(traj, (K, *S), weights=weights, basis=basis),
    framed,
    close=OFF,
)
case(
    "DynamicNUFFT",
    SERIES,
    lambda traj, weights: mr.DynamicNUFFT(traj, (T, *S), weights),
    dynamic,
    close=OFF,
)

# Encodings, which are products that kernels take whole.
case(
    "Sense",
    {"maps": MAPS, "mask": MASK},
    lambda maps, mask: mr.Sense(maps, mask=mask),
    lambda x, maps, mask: mask * fft(maps * x, 2),
)
case(
    "Sense, 3-D",
    {"maps": VMAPS},
    lambda maps: mr.Sense(maps, mask=torch.ones(V)),
    lambda x, maps: fft(maps * x, 3),
)
case(
    "Sense, kernels",
    {"maps": KERNELS},
    lambda maps: mr.Sense(maps, S, mask=MASK.float(), kernels=True),
    lambda x, maps: MASK * fft(maps_of(maps, S) * x, 2),
)
case(
    "Sense, basis",
    {"maps": MAPS, "mask": MASKS, "basis": BASIS},
    lambda maps, mask, basis: mr.Sense(maps, mask=mask, basis=basis),
    lambda x, maps, mask, basis: mask
    * torch.einsum("kt,ckyx->ctyx", basis + 0j, fft(maps[:, None] * x, 2)),
)
case(
    "Sense, frames",
    {"maps": MAPS},
    lambda maps: mr.Sense(maps, mask=MASKS.float(), basis=(None,)),
    lambda x, maps: MASKS * fft(maps[:, None] * x, 2),
)
case(
    "Sense, phase",
    {"maps": MAPS, "phase": real(*S)},
    lambda maps, phase: mr.Sense(
        maps, mask=MASK.float(), phase=torch.polar(torch.ones_like(phase), phase)
    ),
    lambda x, maps, phase: MASK * fft(maps * torch.exp(1j * phase) * x.real, 2),
    real=True,
)
case(
    "Sense, trajectory",
    {"maps": MAPS, "traj": TRAJ[0], "weights": W},
    lambda maps, traj, weights: mr.Sense(maps, traj=traj, weights=weights),
    lambda x, maps, traj, weights: weights * nufft(maps * x, traj),
    close=OFF,
)
case(
    "Sense, trajectory, 3-D",
    {"maps": VMAPS},
    lambda maps: mr.Sense(maps, traj=VTRAJ.float()),
    lambda x, maps: nufft(maps * x, VTRAJ),
    close=OFF,
)
case(
    "Sense, trajectory and basis",
    {"maps": MAPS, **SERIES, "basis": BASIS},
    lambda maps, traj, weights, basis: mr.Sense(
        maps, traj=traj, weights=weights, basis=basis
    ),
    lambda x, maps, *of, **k: framed(maps[:, None] * x, *of, **k),
    close=OFF,
)
case(
    "Sense, a trajectory a frame",
    {"maps": MAPS, **SERIES},
    lambda maps, traj, weights: mr.Sense(
        maps, traj=traj, weights=weights, basis=(None,)
    ),
    lambda x, maps, traj, weights: dynamic(maps[:, None] * x, traj, weights),
    close=OFF,
)
case(
    "Sense, trajectory and kernels",
    {"maps": KERNELS},
    lambda maps: mr.Sense(maps, S, traj=TRAJ[0].float(), kernels=True),
    lambda x, maps: nufft(maps_of(maps, S) * x, TRAJ[0]),
    close=OFF,
)

SHOTS = torch.stack([torch.randperm(S[0], generator=G)[:4] for _ in range(T)])[
    ..., None
]
SW = 0.5 + torch.rand(T, 4, generator=G).double()


def read(k, weights):  # (..., T, y, x) at SHOTS
    return weights[..., None] * torch.stack(
        [k[..., t, SHOTS[t, :, 0], :] for t in range(T)], -3
    )


case(
    "Sampled",
    {"weights": SW, "basis": BASIS},
    lambda weights, basis: mr.Sampled(SHOTS, (C, K, *S), 2, weights, basis),
    lambda x, weights, basis: read(
        torch.einsum("kt,ckyx->ctyx", basis + 0j, x), weights
    ),
)
case(
    "Sense, positions",
    {"maps": MAPS, "weights": SW, "basis": BASIS},
    lambda maps, weights, basis: mr.Sense(
        maps, positions=SHOTS, weights=weights, basis=basis
    ),
    lambda x, maps, weights, basis: read(
        torch.einsum("kt,ckyx->ctyx", basis + 0j, fft(maps[:, None] * x, 2)), weights
    ),
)
PSF = torch.polar(torch.ones(S[0], 14).double(), real(S[0], 14))
WMASK = (torch.rand(S[0], 1, generator=G) < 0.6).double()


def wave(x, maps, psf):
    k = psf * fft(padded(maps * x, (S[0], 14)), 1)
    return WMASK * fft(k.transpose(-1, -2), 1).transpose(-1, -2)


case(
    "Wave",
    {"maps": MAPS, "psf": PSF},
    lambda maps, psf: mr.Wave(maps, 14, psf, mask=WMASK.float()),
    wave,
)
SEG = {"b": cplx(K, S[1]), "c": cplx(K, *S)}


def segments(x, maps, b, c):
    return sum(b[i] * MASK * fft(maps * (c[i] * x), 2) for i in range(K))


case(
    "Segmented",
    {"maps": MAPS, **SEG},
    lambda maps, b, c: mr.Segmented(mr.Sense(maps, mask=MASK.float()), b, c),
    segments,
)
case(
    "FieldCorrected",
    {"maps": MAPS, **SEG},
    lambda maps, b, c: mr.FieldCorrected(
        mr.Sense(maps, mask=MASK.float()), coefficients=(b, c)
    ),
    segments,
)
case(
    "Segmented, trajectory",
    {"maps": MAPS, "b": cplx(K, 40), "c": SEG["c"]},
    lambda maps, b, c: mr.Segmented(
        mr.Sense(maps, traj=TRAJ[0].float()), b, c, "basis"
    ),
    lambda x, maps, b, c: sum(b[i] * nufft(maps * c[i] * x, TRAJ[0]) for i in range(K)),
    close=OFF,
)
case(
    "Joint",
    {"jac": cplx(T, K, *S), "images": cplx(T, *S), "maps": MAPS},
    lambda jac, images, maps: mr.Joint(jac, images, maps),
    lambda x, jac, images, maps: maps[:, None]
    * torch.einsum("tpyx,pyx->tyx", jac, x[:K])
    + images * x[K:, None],
)

# Algebra.
D = cplx(*S)
case(
    "product",
    {"a": D, "maps": MAPS},
    lambda a, maps: mr.FFT((C, *S), (1, 2)) @ mr.Coils(maps, S) @ mr.Diagonal(a),
    lambda x, a, maps: fft(maps * a * x, 2),
)
case(
    "sum",
    {"a": D, "maps": MAPS},
    lambda a, maps: mr.Sense(maps, mask=MASK.float())
    + (0.5 - 1j) * mr.Coils(maps, S) @ mr.Diagonal(a),
    lambda x, a, maps: MASK * fft(maps * x, 2) + (0.5 - 1j) * maps * a * x,
)
case(
    "normal plus identity",
    {"maps": MAPS},
    lambda maps: mr.Sense(maps, mask=MASK.float()).N + 0.1 * mr.Identity(S),
    lambda x, maps: (maps.conj() * fft(MASK * fft(maps * x, 2), 2, True)).sum(0)
    + 0.1 * x,
)
two = lambda a, b: (mr.Diagonal(a), mr.FFT(S, (0, 1)) @ mr.Diagonal(b))  # noqa: E731
AB = {"a": D, "b": cplx(*S)}
case(
    "stack",
    AB,
    lambda a, b: mr.stack(two(a, b)),
    lambda x, a, b: torch.stack([a * x, fft(b * x, 2)]),
)
case(
    "concatenate",
    AB,
    lambda a, b: mr.concatenate(two(a, b)),
    lambda x, a, b: torch.cat([a * x, fft(b * x, 2)]),
)
case(
    "hstack",
    AB,
    lambda a, b: mr.hstack(two(a, b)),
    lambda x, a, b: a * x[:8] + fft(b * x[8:], 2),
)
case(
    "block_diag",
    AB,
    lambda a, b: mr.block_diag(two(a, b)),
    lambda x, a, b: torch.cat([a * x[:8], fft(b * x[8:], 2)]),
)
case(
    "TorchOp",
    {"a": D},
    lambda a: mr.TorchOp(lambda x: a * x, S, S, lambda y: a.conj() * y),
    lambda x, a: a * x,
)


def itself(make, ishape):
    """For an operator that is tested elsewhere: its own matrix, so that what is
    tested here is whether its derivatives are those of a matrix."""

    def does(x):
        with torch.no_grad():
            A = make()
            eye = torch.eye(math.prod(ishape), dtype=torch.complex64)
            M = torch.stack([A(e.reshape(ishape)).reshape(-1) for e in eye], -1)
        return (M.to(torch.complex128) @ x.reshape(-1)).reshape(A.oshape)

    return does


def own(name, make, ishape, **how):
    case(name, {}, make, itself(make, ishape), **how)


own("Wavelet", lambda: mr.Wavelet((16, 16), levels=2), (16, 16))
own("Wavelet, any size", lambda: mr.Wavelet((12, 14), levels=1), (12, 14))
own("SmoothMaps", lambda: mr.SmoothMaps(2, S), mr.SmoothMaps(2, S).ishape)
GRID = (torch.arange(16.0) - 8) / 16
LINES = torch.zeros(12, 1)
LINES[::2] = 1
LINES = LINES.expand(12, 10)
ACS = (C, 12, 10)
case(
    "Grappa",
    {"calibration": cplx(*ACS)},
    lambda calibration: mr.Grappa(calibration, LINES, (3, 3)),
    lambda x, calibration: itself(
        lambda: mr.Grappa(single(calibration), LINES, (3, 3)), ACS
    )(x),
    fixed=("calibration",),
)
SLICES = {
    "references": cplx(2, *ACS),
    "slice_phase": torch.exp(
        1j * torch.outer(torch.tensor([0.0, math.pi]), torch.arange(12.0).double())
    ),
}
case(
    "SliceGrappa",
    SLICES,
    lambda references, slice_phase: mr.SliceGrappa(
        references, slice_phase, LINES, (3, 3)
    ),
    lambda x, **of: itself(
        lambda: mr.SliceGrappa(*(single(v) for v in of.values()), LINES, (3, 3)), ACS
    )(x),
    fixed=("references", "slice_phase"),
)


def unfolded(x, maps):
    """``(A^H A + 0.1)^-1 A^H x`` with every matrix written out."""
    n = math.prod(ACS[1:])
    eye = torch.eye(n, dtype=torch.complex128).reshape(n, 1, *ACS[1:])
    A = (LINES * fft(maps * eye, 2)).flatten(1).T
    y = A.mH @ x.reshape(-1)
    return torch.linalg.solve(A.mH @ A + 0.1 * torch.eye(n), y).reshape(ACS[1:])


case(
    "SenseUnfolding",
    {"maps": cplx(*ACS)},
    lambda maps: mr.SenseUnfolding(maps, LINES, 0.1),
    unfolded,
)
case(
    "RampResampling",
    {"taken": 0.45 * torch.sin(3 * (torch.arange(16.0).double() - 8) / 16)},
    lambda taken: mr.RampResampling(taken, GRID, 14),
    lambda x, taken: itself(lambda: mr.RampResampling(single(taken), GRID, 14), (16,))(
        x
    ),
    fixed=("taken",),
)
TURN = torch.linalg.matrix_exp(
    torch.tensor([[0.0, -0.2, 0.1], [0.2, 0.0, -0.3], [-0.1, 0.3, 0.0]])
)
own(
    "RigidTransform",
    lambda: mr.RigidTransform(V, (1.0, 1.0, 1.0), TURN, torch.tensor([0.3, 0.1, -0.4])),
    V,
)


# Poses of a scan whose coils move with the object: positions of k-space.
POSES = {"w": 0.2 * real(2, 3), "d": 0.3 * real(2, 3)}
VOXEL, EXTENT = (1.5, 1.0, 0.8), torch.tensor([8 * 0.8, 6 * 1.0, 4 * 1.5]).double()
PTRAJ = VTRAJ.reshape(2, 30, 3)
PBASIS = cplx(K, 2)


def turned(x, w, d, traj):
    """``exp(-2 pi i k . d) F[S x](R^T k)`` of every shot."""
    out = []
    for s in range(2):
        k = traj[s] / EXTENT
        R = _turning(w[s])
        seen = VMAPS * (
            x if x.dim() == 3 else torch.einsum("k,kzyx->zyx", PBASIS[:, s], x)
        )
        y = nufft(seen, k @ R * EXTENT)
        out.append(torch.exp(-2j * math.pi * (k @ d[s])) * y)
    return torch.stack(out, 1)


def posed(**given):
    def make(w, d):
        E = mr.ShotSense(single(VMAPS), voxel_size=VOXEL, coil_frame="object", **given)
        return E.posed(_turning(w.double()), d.double())

    return make


case(
    "ShotSense, coils that move",
    POSES,
    posed(traj=PTRAJ.float()),
    lambda x, w, d: turned(x, w, d, PTRAJ),
    close=OFF,
)
case(
    "ShotSense, coils that move, basis",
    POSES,
    posed(traj=PTRAJ.float(), basis=single(PBASIS)),
    lambda x, w, d: turned(x, w, d, PTRAJ),
    close=OFF,
)
PMASKS = torch.rand(V[:2], generator=G) < 0.5
PMASKS = torch.stack([PMASKS, ~PMASKS & (torch.rand(V[:2], generator=G) < 0.7)])


def turned_lines(x, w, d):
    """The same at the lines of two shots, on the grid."""
    z, y, r = (torch.arange(n) - n // 2 for n in V)
    k = torch.stack(torch.meshgrid(r, y, z, indexing="ij"), -1).permute(2, 1, 0, 3)
    all_ = turned(x, w, d, k.double().expand(2, *V, 3))
    return (all_ * PMASKS[None, ..., None]).sum(1)


case(
    "ShotSense, coils that move, lines",
    POSES,
    posed(masks=PMASKS),
    turned_lines,
    close=OFF,
)


# --- the comparison -------------------------------------------------------------------


def written_out(c: Case, part: str, ishape, x, arrays) -> torch.Tensor:
    """The adjoint of what ``does`` does is its derivative, at any input."""
    if part == "forward":
        return c.does(x, **arrays)
    at = torch.zeros(ishape, dtype=torch.complex128, requires_grad=True)
    y = c.does(x, **arrays) if part == "normal" else x
    return torch.autograd.grad(c.does(at, **arrays), at, y, create_graph=True)[0]


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("name", CASES)
def test_derivatives(name, part):
    c = CASES[name]
    A = c.make(**{k: single(v) for k, v in c.arrays.items()})
    g = torch.Generator()

    def some(like, seed):
        g.manual_seed(seed)
        return torch.randn(like, dtype=torch.complex128, generator=g)

    def made(way, by):
        """The output, and its first and second derivatives by one array."""
        given = {"x": some(A.oshape if part == "adjoint" else A.ishape, 1), **c.arrays}
        given = {k: v.clone().requires_grad_(k == by) for k, v in given.items()}
        leaf, x = given[by], given.pop("x")
        if way == "written out":
            y = written_out(c, part, A.ishape, x, given)
        else:
            B = c.make(**{k: single(v) for k, v in given.items()})
            y = {"forward": lambda: B, "adjoint": lambda: B.H, "normal": lambda: B.N}
            y = y[part]()(single(x)).to(torch.complex128)
        out = [y.detach()]
        assert y.requires_grad, f"{by} gets no gradient, and nothing says so"
        of = y.abs().square().sum() + (some(y.shape, 2).conj() * y).real.sum()
        (first,) = torch.autograd.grad(of, leaf, create_graph=True)
        weight = some(first.shape, 3)
        weight = weight if first.is_complex() else weight.real
        out.append(first.detach())
        if first.requires_grad:
            (second,) = torch.autograd.grad((weight.conj() * first).real.sum(), leaf)
            out.append(second)
        return out

    for by in ("x", *c.arrays):
        if by in c.fixed:
            with pytest.raises(NotImplementedError, match="gradient|differentiated"):
                made("operator", by)
            continue
        found, want = made("operator", by), made("written out", by)
        assert len(found) == len(want)
        size = float(want[0].norm())  # for a derivative that is zero
        for order, (a, b) in enumerate(zip(found, want, strict=True)):
            assert a.shape == b.shape
            error = float((a - b).norm() / max(float(b.norm()), size))
            assert error < 3 * c.close, (by, ("value", "first", "second")[order], error)


@pytest.mark.parametrize("by", ["x", "w"])
@pytest.mark.parametrize("backward", [False, True])
def test_a_second_derivative_that_does_not_exist_raises(by, backward):
    """PyTorch's ``once_differentiable`` raises in ``backward`` alone:
    ``torch.autograd.grad`` returns what is left without that part."""
    from mrlang._autograd import Once

    class Product(Once):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return x * x * w

        @staticmethod
        def backward(ctx, g):
            x, w = ctx.saved_tensors
            return 2 * g * x * w, g * x * x

    v = {k: torch.randn(3, requires_grad=True) for k in "xw"}
    y = Product.apply(*v.values()).square().sum()
    first = torch.autograd.grad(y, v["x"], create_graph=True)[0]
    assert torch.allclose(first, 4 * v["x"] ** 3 * v["w"] ** 2)
    with pytest.raises(RuntimeError, match="first derivative only"):
        if backward:
            first.sum().backward()
        else:
            torch.autograd.grad(first.sum(), v[by])


def test_a_network_in_the_place_of_an_operator_learns():
    """Of a ``TorchOp`` the parameters of a module are found by themselves."""
    layer = torch.nn.Linear(6, 6, bias=False, dtype=torch.complex64)
    x = torch.randn(4, 6, dtype=torch.complex64)
    A = mr.FFT((4, 6), (0, 1)) @ mr.TorchOp(layer, (4, 6), (4, 6))
    for f in (A, A.H, A.N):
        (g,) = torch.autograd.grad(f(x).abs().square().sum(), layer.weight)
        assert float(g.abs().max()) > 0


def _learned_field(kind):
    """``make(field, maps)`` and the two it starts from."""
    n = 14, 12
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, m) for m in n), indexing="ij")
    maps = torch.stack([torch.exp(-((x - a) ** 2) + 1j * a * y) for a in (-1, 0, 1)])
    field, maps = 30 * x + 20 * y * x + 5 * y, maps.to(torch.complex64)
    lines = (torch.arange(14) % 2 == 0).float()[:, None].expand(n).contiguous()
    times = torch.linspace(0, 2e-2, 14)[:, None]
    encoding, more, after = (lambda m: mr.Sense(m, mask=lines)), {}, None
    if kind == "readout":
        times = torch.linspace(0, 2e-2, 12)
    elif kind == "mask":
        times, more = torch.linspace(0, 2e-2, 12), {"mask": x**2 + y**2 < 0.8}
    elif kind == "real image":
        phase = torch.exp(1j * y)

        def encoding(m):
            return mr.Sense(m, mask=lines, phase=phase)

    elif kind in ("trajectory", "one coil"):
        g = torch.Generator().manual_seed(0)
        traj = (torch.rand(8, 30, 2, generator=g) - 0.5) * 12
        times = torch.linspace(0, 2e-2, 30).expand(8, 30)

        def encoding(m):
            return mr.Sense(m, traj=traj) if kind == "trajectory" else mr.NUFFT(traj, n)

    elif kind == "in a product":
        after = mr.Diagonal(1 + 0.5 * x, n)

    def make(field, maps):
        A = mr.FieldCorrected(encoding(maps), field, times, **more)
        return A if after is None else A @ after

    return make, field, maps


FIELDS = "echoes", "readout", "mask", "real image", "trajectory", "one coil"


@pytest.mark.parametrize("part", ["A", "H", "N", "cg"])
@pytest.mark.parametrize("kind", [*FIELDS, "in a product"])
def test_a_field_map_has_a_gradient(kind, part):
    """Against differences, with the maps learned beside it and without."""
    make, field, maps = _learned_field(kind)
    g = torch.Generator().manual_seed(3)
    A = make(field, maps)

    def some(shape):
        return torch.randn(shape, dtype=torch.complex64, generator=g)

    x, v, y = some(A.ishape), some(A.ishape), some(A.oshape)

    def loss(field, maps):
        A = make(field, maps)
        if part == "A":
            return (A(x).conj() * y).sum().real
        if part == "H":
            return (A.H(y).conj() * x).sum().real
        if part == "N":
            return (A.N(x).conj() * v).sum().real
        return (mr.cg(A.N, A.H(y), lam=1.0, iters=60, tol=1e-7).conj() * x).sum().real

    f, m = field.clone().requires_grad_(), maps.clone().requires_grad_()
    (alone,) = torch.autograd.grad(loss(f, maps), f)
    both = torch.autograd.grad(loss(f, m), (f, m), allow_unused=kind == "one coil")
    assert torch.allclose(both[0], alone, atol=2e-3 * float(alone.abs().max()))
    df = alone / alone.abs().max()
    want = (loss(field + 0.1 * df, maps) - loss(field - 0.1 * df, maps)) / 0.2
    assert float((alone * df).sum()) == pytest.approx(float(want), rel=1e-2)
    if kind != "one coil":
        dm = 1e-2 * both[1] / both[1].abs().max()
        want = (loss(field, maps + dm) - loss(field, maps - dm)) / 2
        assert float((both[1].conj() * dm).sum().real) == pytest.approx(
            float(want), rel=1e-2
        )


def test_a_field_map_has_no_second_derivative_and_the_times_none():
    make, field, maps = _learned_field("echoes")
    f = field.clone().requires_grad_()
    A = make(f, maps)
    x = torch.ones(A.ishape, dtype=torch.complex64)
    (g,) = torch.autograd.grad(A(x).abs().square().sum(), f, create_graph=True)
    with pytest.raises(RuntimeError, match="_ByField"):
        torch.autograd.grad(g.sum(), f)
    E = mr.Sense(maps, mask=torch.ones(14, 12))
    times = torch.linspace(0, 2e-2, 12).requires_grad_()
    with pytest.raises(NotImplementedError, match="readout_time"):
        mr.FieldCorrected(E, field, times)
