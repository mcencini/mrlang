"""A private pointwise solve for one fixed dense Mix encoding on the CPU."""

from __future__ import annotations

import math
from typing import Literal

import torch

from ._autograd import live, tracked
from ._linop import Mix, _Adjoint, as_given


def _tiles(shape, width):
    """Coordinates of at most width positions, even for an expanded view."""
    count = math.prod(shape)
    for start in range(0, count, width):
        at = torch.arange(start, min(start + width, count), device="cpu")
        yield torch.unravel_index(at, shape)


def matrix_layout(weights):
    """One view per matrix, and its varying axes relative to the data end."""
    trailing = range(2 - weights.ndim, 0)
    varying = tuple(i for i in trailing if weights.stride(i) != 0)
    # Only structural broadcasts are shared. Do not compare values or
    # flatten a noncontiguous view, which can materialize all repetitions.
    index = tuple(slice(None) if i in varying else 0 for i in trailing)
    return weights[(slice(None), slice(None), *index)], varying


def shifted(
    encoding: Mix | _Adjoint,
    b: torch.Tensor,
    *,
    lam: float,
    tol: float = 1e-5,
    tile: int = 1024,
    normal_divisor: int = 1,
    row_gain: torch.Tensor | None = None,
    project: Literal["rhs", "solution"] | None = None,
    single: bool = False,
) -> torch.Tensor:
    """Solve (A* A + lam I) x = b in complex128 by default.

    With single=True use complex64 Gram, Cholesky and triangular solves
    only for projected right sides. Retain the complex128 projection
    and check the returned solution against the complex128 operator.

    For alias groups divide A* A by normal_divisor in both equations,
    leaving the projection itself unscaled. Optional row_gain G replaces
    the Gram by (G A)* (G A) while projecting with the original A.
    With project="rhs" solve against A* b instead. With project="solution"
    return A x and check its shifted normal equation against A b.
    Round only the returned vector. For these two least-squares cases,
    switch from Cholesky to thin SVD when the shift is small relative
    to the Gram. Treat directions below their roundoff scale as null.
    At most tile vectors at once. Check each complex64 answer against the
    original local equation at relative tolerance tol. No iterative fallback.
    """
    if (
        isinstance(normal_divisor, bool)
        or not isinstance(normal_divisor, int)
        or normal_divisor < 1
    ):
        raise ValueError("need a positive integer normal divisor")
    if single and project != "rhs":
        raise ValueError("single precision requires projected data")
    adjoint = type(encoding) is _Adjoint
    if adjoint:
        encoding = encoding.op
    if type(encoding) is not Mix:  # noqa: E721
        raise TypeError("expected a Mix encoding")
    encoding._renew()
    domain, codomain = encoding.ishape, encoding.oshape
    if adjoint:
        domain, codomain = codomain, domain
    shape = codomain if project == "rhs" else domain
    if (
        encoding.packed
        or encoding.places is not None
        or encoding.runs
        or encoding.mirrored
        or getattr(encoding, "_rewritten", False)
    ):
        raise ValueError("need a fixed dense uncompressed Mix")
    bounds = torch.finfo(torch.float32)
    if type(lam) not in (int, float) or not bounds.tiny <= lam <= bounds.max:
        raise ValueError("need a positive normal-range FP32 shift")
    if type(tol) not in (int, float) or not 0 < tol < 1:
        raise ValueError("relative tolerance must be between zero and one")
    if isinstance(tile, bool) or not isinstance(tile, int) or tile < 1:
        raise ValueError("need a positive integer tile")
    w = as_given(encoding)
    if tuple(b.shape) != shape or not b.numel() or not w.numel():
        raise ValueError("need a nonempty right side matching the input shape")
    if live(encoding) or tracked(w) or tracked(b):
        raise ValueError("need fixed inputs")
    if (
        w.dtype not in (torch.float32, torch.complex64)
        or b.dtype != torch.complex64
        or any(t.device.type != "cpu" or t.layout != torch.strided for t in (w, b))
    ):
        raise ValueError("need CPU FP32 weights and a complex64 right side")

    if row_gain is not None:
        if (
            row_gain.shape != (codomain[encoding.axis],)
            or row_gain.device.type != "cpu"
            or row_gain.dtype != torch.float64
            or tracked(row_gain)
            or not bool((torch.isfinite(row_gain) & (row_gain > 0)).all())
        ):
            raise ValueError("need fixed positive CPU gains for each row")
        row_gain = row_gain[:, None]

    compact, varying = matrix_layout(w)
    matrices = compact.movedim((0, 1), (-2, -1)).unsqueeze(-3)
    places = matrices.shape[:-2]

    def vectors(x):
        # Shared axes first, then the varying matrix axes and channels.
        # Move axes on both the input and output via views. The extra
        # singleton axes keep both sets of tile coordinates nonempty.
        order = (*varying, encoding.axis)
        view = x.movedim(order, tuple(range(-len(order), 0)))
        return view.unsqueeze(0).unsqueeze(-2)

    rhs = vectors(b)
    shared = rhs.shape[: -len(places) - 1]
    result = b.new_empty(codomain if project == "solution" else domain)
    out = vectors(result)
    for pos in _tiles(places, tile):
        a = matrices[pos].cdouble()
        if not bool(torch.isfinite(a).all()):
            raise FloatingPointError("nonfinite Mix matrix")
        if adjoint:
            a = a.mH
        if row_gain is not None:
            a = a * row_gain
        matrix = a.cfloat() if single else a
        gram = matrix.mH @ matrix
        del matrix
        if normal_divisor != 1:
            gram.div_(normal_divisor)
        diag = gram.diagonal(dim1=-2, dim2=-1)
        if single and (
            not bool(torch.isfinite(gram).all())
            or lam <= math.sqrt(bounds.eps) * float(diag.real.amax())
        ):
            raise FloatingPointError("unsafe single-precision Gram or weak shift")
        # Gram roundoff of order eps * scale can dominate a weak shift.
        # Keep roughly half of double precision in reserve. Only the
        # projected solves have the original data needed for the SVD.
        spectral = project is not None and lam <= (
            math.sqrt(torch.finfo(torch.float64).eps) * float(diag.real.amax())
        )
        op = a.mH if project == "solution" else a
        if spectral:
            # Release the Gram panel before forming the thin SVD and its
            # rank test. Both branches budget two square panels.
            del diag, gram
            # Factor the same tall matrix in both solve directions. Exact
            # dependencies can produce a tiny nonzero sigma, magnified by
            # 1 / lam. Scale the rank test by the columns used in A v so a
            # small, independent channel retains its own precision.
            u, sigma, vh = torch.linalg.svd(a, full_matrices=False)
            norms = torch.linalg.vector_norm(a, dim=-2)
            scale = (vh.abs() @ norms.unsqueeze(-1)).squeeze(-1)
            eps = max(a.shape[-2:]) * torch.finfo(sigma.dtype).eps
            gain = sigma / (sigma.square() / normal_divisor + lam)
            gain = gain.masked_fill(sigma <= eps * scale, 0).unsqueeze(-1)
            if project == "solution":
                u, vh = vh.mH, u.mH
        else:
            diag.add_(lam)
            factor, info = torch.linalg.cholesky_ex(gram)
            if bool(info.any()):
                raise FloatingPointError("shifted Mix block failed Cholesky")
        for group in _tiles(shared, tile // len(a)):
            index = (*[i[:, None] for i in group], *pos)
            target = rhs[index].permute(1, 2, 0).cdouble()
            # The input already contains the adjoint sample weights.
            # (G A)* (G^-1 b) = A* b, without rounding weighted maps.
            if row_gain is not None and project == "rhs":
                target.div_(row_gain)
            if not bool(torch.isfinite(target).all()):
                raise FloatingPointError("nonfinite Mix right side")
            if spectral:
                solution = vh.mH @ (gain * (u.mH @ target))
                target = op.mH @ target
            else:
                if project == "rhs":
                    # Rounding A* b can amplify errors by up to 1 / lam.
                    target = a.mH @ target
                solution = torch.cholesky_solve(target.to(factor.dtype), factor)
                if project == "solution":
                    # Cancel the null-space component before rounding.
                    solution = a @ solution
                    target = a @ target
            # The caller applies the original weights after a dual solve.
            # Check the rounded result in the weighted coordinates.
            if row_gain is not None and project == "solution":
                solution.div_(row_gain)
            solution = solution.cfloat()
            x = solution.cdouble()
            if row_gain is not None and project == "solution":
                x.mul_(row_gain)
            normal = op.mH @ (op @ x)
            if normal_divisor != 1:
                normal.div_(normal_divisor)
            residual = normal + lam * x - target
            if not bool((residual.norm(dim=1) <= tol * target.norm(dim=1)).all()):
                raise FloatingPointError("Mix block failed the original residual check")
            if single:
                # The exact shifted solution differs by at most ||r||/lam.
                # Use ||x_exact|| >= ||x|| - ||r||/lam for a relative test.
                limit = lam * (tol / (1 + tol)) * x.norm(dim=1)
                if not bool((residual.norm(dim=1) <= limit).all()):
                    raise FloatingPointError("single-precision local image error")
            out[index] = solution.permute(2, 0, 1)
            del target, solution, x, normal, residual
        # Do not keep the previous panel or factors alive during the
        # next allocation. Adjacent tiles can take different branches.
        del a, op
        if spectral:
            del u, sigma, vh, norms, scale, gain
        else:
            del diag, gram, factor, info
    return result
