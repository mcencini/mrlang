"""Checked CPU two-level correction for masked, screened face diffusion."""

import math
from dataclasses import KW_ONLY, dataclass
from typing import NamedTuple

import torch

from ._autograd import tracked
from ._face_flux import _faces
from ._solvers import _cg_in_python


@dataclass(frozen=True, eq=False)
class ScreenedPoisson:
    """Fixed 2D CPU equation (shift I + D.H W D) x = active * load.

    D takes forward differences along both axes. Supply positive shift,
    real nonnegative weights of shape (2,) or (2, *load.shape), and
    "closed" or "periodic" per axis. The optional Boolean mask closes
    every face with a missing endpoint. The inactive solution is zero.
    Weights incorporate any inverse squared grid spacing. Use real or
    complex single or double precision, with matching real weights.

    With solve(method="cg"), pin precond="two_level" for a symmetric
    Jacobi / Galerkin / Jacobi cycle or "jacobi" for diagonal scaling.
    Only precond="auto" authorizes automatic two-level selection.
    """

    load: torch.Tensor
    weights: torch.Tensor
    _: KW_ONLY
    shift: float
    boundary: tuple[str, str]
    active: torch.Tensor | None = None


class ScreenedResult(NamedTuple):
    x: torch.Tensor
    method: str
    reason: str
    preconditioner: str | None
    coarse_size: int
    iterations: int
    fine_products: int
    residual: float
    initial_residual: float
    state_bytes: int
    converged: bool = True


def _laplace(x, weights):
    out = torch.zeros_like(x)
    for axis, w in enumerate(weights):
        flux = w * (x.roll(-1, axis) - x)
        out.add_(flux.roll(1, axis)).sub_(flux)
    return out


def _aggregates(active, weights):
    """Connected components within geometric 4x4 tiles, including ragged edges."""
    n = active.numel()
    index = torch.arange(n, device=active.device).reshape_as(active)
    i, j = index // active.size(1), index % active.size(1)
    tile = (i // 4) * active.size(1) + j // 4
    edges = [(w > 0) & (tile == tile.roll(-1, a)) for a, w in enumerate(weights)]
    label = torch.where(active, index, n)
    # A shortest path inside a tile has at most 15 edges.
    for _ in range(15):
        prev = label
        for a, edge in enumerate(edges):
            other = label.roll(-1, a)
            small = torch.minimum(label, other)
            label = torch.minimum(
                torch.where(edge, small, label),
                torch.where(edge, small, other).roll(1, a),
            )
        if torch.equal(label, prev):
            break
    ids, inverse = torch.unique(label, sorted=True, return_inverse=True)
    # Inactive pixels map to a trailing, permanently zero entry.
    return inverse, len(ids) - int(ids[-1] == n)


def _galerkin(labels, size, weights, shift):
    """Accumulate each crossing face once. Internal faces have zero difference."""
    c = weights.new_zeros((size + 1, size + 1))
    c.diagonal().copy_(torch.bincount(labels.flatten(), minlength=size + 1))
    c.diagonal().mul_(shift)
    for axis, w in enumerate(weights):
        other = labels.roll(-1, axis)
        cross = labels != other
        i, j, v = labels[cross], other[cross], w[cross]
        c.index_put_((i, i), v, accumulate=True)
        c.index_put_((j, j), v, accumulate=True)
        c.index_put_((i, j), -v, accumulate=True)
        c.index_put_((j, i), -v, accumulate=True)
    return c[:size, :size]


class _Coarse:
    def __init__(self, labels, size, factor):
        self.labels, self.size, self.factor = labels, size, factor

    def restrict(self, r):
        rhs = r.new_zeros(self.size + 1)
        rhs.scatter_add_(0, self.labels.flatten(), r.flatten())
        return rhs[:-1]

    def prolong(self, x):
        return torch.cat((x, x.new_zeros(1)))[self.labels]

    def __call__(self, r):
        rhs = self.restrict(r)
        columns = torch.view_as_real(rhs) if rhs.is_complex() else rhs[:, None]
        y = torch.cholesky_solve(columns, self.factor)
        return self.prolong(
            torch.complex(y[:, 0], y[:, 1]) if rhs.is_complex() else y[:, 0]
        )


class _Scaling:
    def __init__(self, diagonal, fine, coarse):
        self.coarse, self.fine = coarse, fine
        self.step = (1.0 if coarse is None else 2 / 3) / diagonal

    def set(self, rho, lam):
        pass  # The fixed diagonal and coarse matrix already include the shift.

    def op(self, r):
        z = self.step * r
        if self.coarse is not None:
            z += self.coarse(r - self.fine(z))
            z += self.step * (r - self.fine(z))
        return z


def _setup(active, weights, shift, diagonal, cap, base, automatic, minimal):
    peak = base

    def refuse(reason, error=ValueError):
        if not automatic:
            raise error(reason)
        return None, peak, (reason,)

    if automatic and (
        minimal or active.count_nonzero() < 64 or diagonal.max() <= 64 * shift
    ):
        return refuse(
            "two_level needs latency priority and a larger, weakly shifted grid"
        )
    transfer = base + 192 * active.numel()
    if transfer > cap:
        return refuse("two_level transfers exceed the memory budget", MemoryError)
    peak = transfer
    labels, size = _aggregates(active, weights)
    if size >= active.count_nonzero() or size > 512:
        return refuse(
            "two_level requires a smaller coarse grid with at most 512 unknowns"
        )
    dense = transfer + 32 * (size + 1) ** 2
    if dense > cap:
        return refuse("two_level coarse factor exceeds the memory budget", MemoryError)
    peak = dense
    c = _galerkin(labels, size, weights, shift)
    # Bound the smallest eigenvalue by shift and the largest by twice
    # the maximum diagonal, including on disconnected components.
    if shift <= 32 * size * torch.finfo(c.dtype).eps * c.diagonal().max():
        return refuse("two_level coarse matrix is poorly conditioned")
    factor, info = torch.linalg.cholesky_ex(c)
    if info or not torch.isfinite(factor).all():
        return refuse("two_level coarse factorization failed")
    return _Coarse(labels, size, factor), peak, ()


def solve(problem, accuracy, iters, check, precond, minimal, cap, *, preview=False):
    y, w, shift = problem.load, problem.weights, problem.shift
    if (
        not isinstance(y, torch.Tensor)
        or not isinstance(w, torch.Tensor)
        or y.ndim != 2
        or y.dtype
        not in (torch.float32, torch.float64, torch.complex64, torch.complex128)
        or tracked(y)
        or tracked(w)
        or torch._C._are_functorch_transforms_active()
    ):
        raise ValueError(
            "need a fixed real or complex 2D CPU load and fixed face weights"
        )
    if type(shift) not in (int, float) or not 0 < shift < math.inf:
        raise ValueError("need a finite positive shift")
    # Conservative per-pixel envelopes for wide Krylov vectors, operator
    # scratch and validation. Transfer setup and dense arrays are separate.
    refusals = ()
    if precond == "auto" and 352 * y.numel() > cap:
        precond = None
        refusals = ("two_level diagonal exceeds the memory budget",)
    peak = (320 if precond is None else 352) * y.numel()
    if peak > cap:
        raise MemoryError("fine solve exceeds the memory budget")
    _, active, _, w = _faces(y, w, (0, 1), (1, 1), problem.boundary, problem.active)
    if not (torch.isfinite(w) & (w >= 0)).all():
        raise ValueError("need finite nonnegative weights on enabled faces")
    w = w.double()
    for axis, length in enumerate(y.shape):
        if length == 1:
            w[axis].zero_()
    rhs = torch.where(active, y, 0).to(
        torch.complex128 if y.is_complex() else torch.float64
    )
    initial = float(rhs.norm())
    if not math.isfinite(initial) or initial == 0 and rhs.count_nonzero():
        raise ValueError("need a representable finite norm for the active load")

    products = iterations = 0

    def laplace(x):
        nonlocal products
        products += 1
        return _laplace(x, w)

    def fine(x):
        return laplace(x).add_(x, alpha=shift)

    def counted(x):
        nonlocal iterations
        iterations += 1
        return laplace(x)

    coarse, scaling = None, None
    if precond is not None:
        diagonal = shift + sum(face + face.roll(1, a) for a, face in enumerate(w))
        if precond != "jacobi":
            coarse, peak, refusals = _setup(
                active, w, shift, diagonal, cap, peak, precond == "auto", minimal
            )
        if precond == "auto":
            precond = "two_level" if coarse else None
        if precond is not None:
            scaling = _Scaling(diagonal, fine, coarse)
    if preview:
        from ._precision_solve import _Proposal

        return _Proposal("cg", "screened face diffusion", peak, precond), refusals
    x = (
        _cg_in_python(counted, rhs, shift, None, iters, accuracy, check, scaling)
        if initial
        else rhs
    )
    x = x.to(y.dtype)
    residual = float((fine(x.to(rhs.dtype)) - rhs).norm())
    if not residual <= accuracy * initial:
        raise RuntimeError(
            f"fine residual {residual:g} exceeds requested {accuracy * initial:g}"
        )
    reason = "screened face diffusion with " + (precond or "plain CG")
    return (
        ScreenedResult(
            x,
            "cg",
            reason,
            precond,
            coarse.size if coarse else 0,
            iterations,
            products,
            residual,
            initial,
            peak,
        ),
        refusals,
    )
