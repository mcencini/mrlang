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


def shifted(
    encoding: Mix | _Adjoint,
    b: torch.Tensor,
    *,
    lam: float,
    tol: float = 1e-5,
    tile: int = 1024,
    normal_divisor: int = 1,
    project: Literal["rhs", "solution"] | None = None,
) -> torch.Tensor:
    """Solve (A* A + lam I) x = b in complex128.

    For alias groups divide A* A by normal_divisor in both equations,
    leaving the projection itself unscaled.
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

    # Trailing weight axes index matrices. All other image axes except the
    # contraction index independent right sides sharing each factorization.
    # The singleton axes keep both sets of coordinates nonempty.
    matrices = w.movedim((0, 1), (-2, -1)).unsqueeze(-3)
    places = matrices.shape[:-2]
    rhs = b.movedim(encoding.axis, -1).unsqueeze(0).unsqueeze(-2)
    shared = rhs.shape[: -len(places) - 1]
    result = b.new_empty(codomain if project == "solution" else domain)
    out = result.movedim(encoding.axis, -1).unsqueeze(0).unsqueeze(-2)
    for pos in _tiles(places, tile):
        a = matrices[pos].cdouble()
        if not bool(torch.isfinite(a).all()):
            raise FloatingPointError("nonfinite Mix matrix")
        if adjoint:
            a = a.mH
        gram = a.mH @ a
        if normal_divisor != 1:
            gram.div_(normal_divisor)
        diag = gram.diagonal(dim1=-2, dim2=-1)
        # Gram roundoff of order eps * scale can dominate a weak shift.
        # Keep roughly half of double precision in reserve. Only the
        # projected solves have the original data needed for the SVD.
        spectral = project is not None and lam <= (
            math.sqrt(torch.finfo(torch.float64).eps) * float(diag.real.amax())
        )
        op = a.mH if project == "solution" else a
        if spectral:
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
            if not bool(torch.isfinite(target).all()):
                raise FloatingPointError("nonfinite Mix right side")
            if spectral:
                solution = vh.mH @ (gain * (u.mH @ target))
                target = op.mH @ target
            else:
                if project == "rhs":
                    # Rounding A* b can amplify errors by up to 1 / lam.
                    target = a.mH @ target
                solution = torch.cholesky_solve(target, factor)
                if project == "solution":
                    # Cancel the null-space component before rounding.
                    solution = a @ solution
                    target = a @ target
            solution = solution.cfloat()
            x = solution.cdouble()
            normal = op.mH @ (op @ x)
            if normal_divisor != 1:
                normal.div_(normal_divisor)
            residual = normal + lam * x - target
            if not bool((residual.norm(dim=1) <= tol * target.norm(dim=1)).all()):
                raise FloatingPointError("Mix block failed the original residual check")
            out[index] = solution.permute(2, 0, 1)
    return result
