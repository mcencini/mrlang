"""Checked field-split and Schur factors for sampled Cartesian field maps."""

import math
from typing import NamedTuple

import torch

from . import _least_squares as ls
from . import _stream
from ._algebra import Identity, concatenate
from ._jacobi_solve import Attempt
from ._linop import FFT, Diagonal, LinearOperator, Mix, Sampling, _Compose, as_given


def eligible(a):
    if type(a) is not _Compose:
        return False
    factors = a._factors()
    if tuple(map(type, factors)) not in (
        (Sampling, FFT, Mix),
        (Diagonal, FFT, Mix),
    ):
        return False
    _, fft, mix = factors
    return (
        mix.axis == 0
        and 2 <= mix.ishape[0] <= 8
        and len(mix.ishape) in (3, 4)
        and fft.axes == tuple(range(1, len(mix.ishape)))
    )


def _tiles(shape, width):
    """Coordinates of at most width positions, even for an expanded view."""
    count = math.prod(shape)
    for start in range(0, count, width):
        at = torch.arange(start, min(start + width, count), device="cpu")
        yield torch.unravel_index(at, shape)


class _Layout(NamedTuple):
    tile: int
    peak: int
    state: int


def _layout(a, cap, *, solve):
    fields, *shape = a.ishape
    rows = a.oshape[0]
    sites = math.prod(shape)
    factors = 8 * fields**2 * sites
    # Hold the single-precision factors, a double row-energy reduction
    # and a tile of indices, input rows, weighted rows and local matrices.
    fixed = factors + 32 * (rows + fields**2)
    panel = 16 * (4 * rows * fields + 14 * fields**2 + 8 * rows + 16)
    # Native CG vectors, recovered images, augmented row and check buffers.
    state = factors + 8 * sites * (10 * fields + 3 * rows) if solve else 0
    need = max(fixed + panel, state)
    if cap < need:
        raise MemoryError(f"field split needs at least {need} bytes")
    tile = min(sites, 4096, (cap - fixed) // panel)
    return _Layout(tile, max(state, fixed + tile * panel), state)


def _factor(h, schur):
    # For H = [A B; B* C], eliminate the first field. The independent
    # split sets B to zero only in the preconditioner.
    if not schur:
        h[:, :1, 1:] = 0
        h[:, 1:, :1] = 0
    a = h[:, :1, :1].real
    b = h[:, :1, 1:]
    if not torch.all(a > 0):
        raise ValueError("nonpositive first field pivot")
    reduced = h[:, 1:, 1:] - b.mH @ (b / a)
    lower, info = torch.linalg.cholesky_ex(reduced)
    if info.any():
        raise ValueError("field Schur complement is not positive definite")
    # P = L^-H for H = L L*. Recover the eliminated field with -A^-1 B.
    eye = torch.eye(h.shape[-1], dtype=h.dtype, device=h.device)
    p = torch.zeros_like(h)
    p[:, :1, :1] = a.rsqrt()
    p[:, 1:, 1:] = torch.linalg.solve_triangular(lower.mH, eye[1:, 1:], upper=True)
    p[:, :1, 1:] = -(b / a) @ p[:, 1:, 1:]
    # Check the factor the native Mix will actually use. The Frobenius
    # defect also bounds the spectral defect, giving a lower bound for
    # sigma_min(P) from lambda_max(H) <= trace(H).
    saved = p.cfloat()
    rounded = saved.cdouble()
    defect = torch.linalg.matrix_norm(rounded.mH @ h @ rounded - eye)
    if not torch.all(defect <= 1e-3):
        raise ValueError("unsafe rounded field factor")
    trace = h.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    return saved, float(((1 - defect) / trace).min().sqrt())


def _build(a, damp, schur, tile, *, automatic=False):
    mask, _, mix = a._factors()
    fields, *shape = mix.ishape
    rows = mix.oshape[0]
    weights = as_given(mask).expand(mask.oshape)
    power = torch.zeros(rows, device="cpu", dtype=torch.float64)
    for index in _tiles(shape, tile):
        power += weights[(slice(None), *index)].cdouble().abs().square().sum(1)
    power /= math.prod(shape)
    maps = as_given(mix)
    maps = maps.reshape(
        rows, fields, *(1,) * (len(shape) + 2 - maps.ndim), *maps.shape[2:]
    )
    maps = maps.expand(rows, fields, *shape)
    factors = torch.empty(fields, fields, *shape, device="cpu", dtype=torch.complex64)
    smallest = lo = math.inf
    hi = 0.0
    for index in _tiles(shape, tile):
        at = (slice(None), slice(None), *index)
        w = maps[at].movedim(-1, 0).cdouble()
        h = w.mH @ (power[:, None] * w)
        diagonal = h.diagonal(dim1=-2, dim2=-1).real
        diagonal.add_(damp**2)
        if not torch.isfinite(h).all():
            raise ValueError("nonfinite field Gram")
        if automatic:
            # Gershgorin bounds screen nearly scalar blocks. They do
            # not bound the full spatially coupled normal.
            radius = h.abs().sum(-1) - diagonal
            hi = max(hi, float((diagonal + radius).max()))
            lo = min(lo, float((diagonal - radius).min()))
        p, bound = _factor(h, schur)
        smallest = min(smallest, bound)
        factors[at] = p.movedim(0, -1)
    if automatic and hi <= 2 * lo:
        raise ValueError("field block spread bounded by two")
    return Mix(factors, mix.ishape, axis=0), smallest


@torch.no_grad()
def field_split(
    encoding: LinearOperator,
    *,
    damp: float,
    schur: bool = False,
    memory: int | str | None = None,
) -> LinearOperator:
    """A fixed inverse for CG on encoding.H @ encoding + damp² I.

    Supply Sampling or Diagonal after spatial FFT after dense Mix on
    two to eight fields. Split the first field from the others. With
    schur=True retain the cross terms of each voxel block by elimination
    and back substitution. The returned operator is a snapshot. Rebuild
    after changing weights or damping. No spatial coupling is removed
    from the original objective.
    """
    from ._precision_solve import _budget

    if not isinstance(encoding, LinearOperator) or not isinstance(schur, bool):
        raise TypeError("expected an encoding and Boolean schur")
    ls._settings(damp, 1e-5, 1, 1, None, False, False)
    if not damp:
        raise ValueError("need positive damping")
    encoding._renew()
    if not eligible(encoding):
        raise ValueError(
            "field split needs sampled spatial FFT after a two to eight field Mix"
        )
    fake = torch.empty((), dtype=torch.complex64, device="cpu").expand(encoding.oshape)
    ls._validate(encoding, fake, False)
    with _stream.memory(budget=_budget(memory), device="cpu"):
        layout = _layout(encoding, _stream.budget(fake.device), solve=False)
        factor, _ = _build(encoding, damp, schur, layout.tile)
    return _Compose([factor, factor.H], simple=True)


@torch.no_grad()
def attempt(a, b, policy, cap):
    if not eligible(a):
        return Attempt(
            None, "field split needs sampled spatial FFT after a two to eight field Mix"
        )
    automatic = policy.split is None
    if automatic and policy.minimal:
        return Attempt(None, "field split skipped for memory optimization")
    try:
        layout = _layout(a, cap, solve=True)
    except MemoryError as error:
        return Attempt(None, str(error), over_budget=True)
    schur = policy.split != "field_split"
    try:
        p, lower = _build(a, policy.damp, schur, layout.tile, automatic=automatic)
    except ValueError as error:
        return Attempt(None, str(error), layout.peak)
    reason = "Schur field split" if schur else "independent field split"
    if policy.preview:
        from ._precision_solve import _Proposal

        return Attempt(
            _Proposal("cg", reason),
            "",
            layout.peak,
            tile=layout.tile,
            gram=16 * a.ishape[0] ** 2 * layout.tile,
        )
    with _stream.reserve(b, layout.state / b.nbytes):
        rhs = a.H(b)
        initial = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        transformed = p.H(rhs).contiguous()
        size = float(torch.linalg.vector_norm(transformed, dtype=torch.complex128))
        if initial == 0:
            x, steps = torch.zeros_like(rhs), 0
        elif not 0 < size < math.inf:
            raise FloatingPointError("unsafe field-split right hand side")
        else:
            # x = P y. Both rows act on x, including the damping row.
            # The original normal residual g satisfies ||P* g|| >= lower ||g||.
            augmented = concatenate([a, policy.damp * Identity(a.ishape)]) @ p
            tol = policy.tol * lower * initial / size
            y, steps = ls._cg(
                augmented, transformed, 0.0, tol, policy.iters, policy.check
            )
            x = p(y)
        residual = a(x) - b
        normal = torch.add(a.H(residual), x, alpha=policy.damp**2)
        r = float(torch.linalg.vector_norm(residual, dtype=torch.complex128))
        g = float(torch.linalg.vector_norm(normal, dtype=torch.complex128))
        if not math.isfinite(r) or not g <= policy.tol * initial:
            raise FloatingPointError(f"{reason} failed original normal residual")
    result = ls.LeastSquaresResult(
        x,
        "cg",
        reason,
        steps,
        True,
        r,
        g,
        initial,
        steps + 1,
        steps + 2,
        layout.state,
    )
    return Attempt(
        result,
        "",
        layout.peak,
        tile=layout.tile,
        gram=16 * a.ishape[0] ** 2 * layout.tile,
    )
