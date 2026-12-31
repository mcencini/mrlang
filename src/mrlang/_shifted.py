"""Opt-in CPU solution of a fixed shifted normal equation."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from . import _diagonal, _mix_solve, _precond, _solvers
from ._algebra import Identity
from ._autograd import live, tracked
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Sampling,
    _Adjoint,
    _Compose,
    _once,
    as_given,
)
from ._nufft import NUFFT


class Result(NamedTuple):
    x: torch.Tensor
    method: str
    preconditioner: str
    reason: str
    residual: float


_LOCAL = (Diagonal, Sampling, Multiply, Coils, Mix)

#: Where the weights of an encoding may lie for ``mr.least_squares``.
KINDS = ("cpu", "cuda")


def _unitary_fft(transform):
    forward = transform.op if type(transform) is _Adjoint else transform
    return type(forward) is FFT and transform._unitary()[2:] == (True, True)


def _power(z):
    """Exact squared magnitude of finite complex64 as two doubles."""
    # Each square fits exactly. FastTwoSum recovers the rounding error
    # of their sum, including tiny components lost even in float64.
    a = z.real.double().square()
    b = z.imag.double().square()
    total = a + b
    error = torch.minimum(a, b) - (total - torch.maximum(a, b))
    return total, error


def _equal_power(x, y):
    """Compare magnitudes against a broadcast slice with bounded scratch."""
    if x.numel() > (65536 if x.device.type == "cpu" else 1 << 24):
        dim = max(range(x.ndim), key=x.size)
        return all(
            _equal_power(a, b)
            for a, b in zip(x.chunk(2, dim), y.chunk(2, dim), strict=True)
        )
    if not x.is_complex():
        return torch.equal(x.abs(), y.abs())
    a, ea = _power(x)
    b, eb = _power(y)
    return torch.equal(a, b) and torch.equal(ea, eb)


def _weighted_coils(mask, transform, coils):
    """Cancel each FFT axis through D* D or move it through C."""
    _structure(mask)
    _structure(coils)
    w = _once(as_given(mask).expand(mask.oshape))
    if not bool(torch.isfinite(w).all()):
        raise ValueError("need finite Fourier weights")
    inverse = type(transform) is _Adjoint
    forward = transform.op if inverse else transform
    # For complex weights defer rounding the magnitude until after selection.
    gain = w if w.is_complex() else w.abs()
    equal = _equal_power if w.is_complex() else torch.equal
    maps = _once(as_given(coils).expand(coils.oshape))
    axes = []
    for axis in forward.axes:
        if gain.size(axis) == 1:
            continue
        first = gain.narrow(axis, 0, 1)
        if equal(gain, first.expand_as(gain)):
            gain = first
            continue
        # F C = C F_image requires constant complex maps, including phase.
        # The leading coil axis has no counterpart in the input image.
        if axis == 0:
            raise ValueError("varying magnitude along the transformed coil axis")
        if not torch.equal(maps, maps.narrow(axis, 0, 1).expand_as(maps)):
            raise ValueError("varying magnitude and coil maps along an FFT axis")
        axes.append(axis - 1)
    if gain.is_complex():
        gain = gain.abs()
        if not bool(torch.isfinite(gain).all()):
            raise ValueError("Fourier magnitude exceeds float32 range")
    elif gain.numel() < w.numel():
        gain = gain.clone()
    change = (
        FFT(coils.ishape, axes, inverse=inverse, centred=forward.centered)
        if axes
        else None
    )
    return coils, change, gain.expand(mask.oshape[0], *gain.shape[1:])


def _coordinates(a):
    """Return local encoding, input coordinate change and optional coil gain."""
    if type(a) is _Compose:
        factors = a._factors()
        if len(factors) == 2:
            left, right = factors
            if type(left) in _LOCAL and _unitary_fft(right):
                return left, right, None
            # A = F B. The output transform cancels in A* A = B* F* F B.
            if type(right) in _LOCAL and _unitary_fft(left):
                return right, None, None
        if len(factors) == 3:
            mask, transform, coils = factors
            if (
                type(mask) in (Diagonal, Sampling)
                and type(coils) is Coils
                and _unitary_fft(transform)
            ):
                return _weighted_coils(mask, transform, coils)
    return a, None, None


def _structure(a):
    """Recognize the encoding itself, before asking for a normal."""
    kind = type(a)
    if kind in (NUFFT, _Compose):
        factors = a._factors()
        if (
            tuple(map(type, factors)) not in ((NUFFT,), (NUFFT, Coils))
            or factors[0].toeplitz
            or not _precond._direct_encoding(a, a.N, kinds=KINDS)
        ):
            raise ValueError("need a direct NUFFT with a verified paired adjoint")
        return "nufft"
    if kind not in _LOCAL:
        raise TypeError("expected a pointwise, dense Mix or direct NUFFT encoding")
    if kind is Mix:
        if a.packed or a.mirrored or a.places is not None or a.runs:
            raise ValueError("need a dense uncompressed Mix")
    elif a.pairs or a._rounded or (kind is Multiply and a.ishape != a.oshape):
        raise ValueError("need full-precision diagonal or coil maps")
    w = as_given(a)
    if (
        w.device.type not in KINDS
        or w.dtype not in (torch.float32, torch.complex64)
        or not w.numel()
        or tracked(w)
        or getattr(a, "_rewritten", False)
    ):
        raise ValueError("need fixed single-precision weights")
    return "mix" if kind is Mix else "diagonal"


def devices(a):
    """Where the weights and points of an encoding lie."""
    found = set()
    for factor in a._factors():
        op = factor.op if type(factor) is _Adjoint else factor
        if type(op) is NUFFT:
            found.add(op.traj.device)
        elif type(op) is not FFT:
            found.add(as_given(op).device)
    return found


def _image(x, shape):
    if (
        tuple(x.shape) != shape
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.dtype != torch.complex64
        or tracked(x)
        or not bool(torch.isfinite(x).all())
    ):
        raise ValueError("need a finite fixed complex64 CPU image of the input shape")


def _pinned(precond):
    if isinstance(precond, str):
        if precond != "auto":
            raise ValueError("unknown preconditioner request")
        return False
    if precond is None:
        return False
    if type(precond) is Diagonal:
        w = as_given(precond)
        if (
            w.device.type != "cpu"
            or w.dtype != torch.float32
            or live(precond)
            or tracked(w)
            or getattr(precond, "_rewritten", False)
            or not bool((torch.isfinite(w) & (w > 0)).all())
        ):
            raise ValueError("need a fixed positive real CPU diagonal")
    elif isinstance(precond, _precond.Circulant):
        if precond.spectrum.device.type != "cpu":
            raise ValueError("need a CPU circulant")
    elif not isinstance(precond, Identity):
        raise TypeError("unsupported fixed preconditioner")
    return True


def solve(
    encoding,
    b,
    *,
    lam,
    method,
    precond=None,
    tol=1e-5,
    iters=None,
    check=None,
    x0=None,
    top=None,
):
    """Return a checked solution of (A* A + lam I) x = b.

    Request direct, cg or auto. A supplied CG setting or concrete
    preconditioner requires CG. Only precond="auto" delegates its choice.
    The original equation must meet tol, to the rounding of FP32, even if CG itself
    stopped earlier.
    """
    if method not in ("auto", "direct", "cg"):
        raise ValueError("method must be auto, direct or cg")
    bounds = torch.finfo(torch.float32)
    if type(lam) not in (int, float) or not bounds.tiny <= lam <= bounds.max:
        raise ValueError("need a positive normal-range FP32 shift")
    if type(tol) not in (int, float) or not 0 < tol < 1:
        raise ValueError("need a relative tolerance between zero and one")
    pinned = _pinned(precond)
    settings = pinned or any(t is not None for t in (iters, check, x0))
    if method == "direct" and settings:
        raise ValueError("explicit CG settings conflict with a direct solve")
    # Comparing Fourier gains and cancelling axes must see the same
    # source revision as the original-equation check at the end.
    if isinstance(encoding, LinearOperator):
        encoding._renew()
    local, transform, gain = _coordinates(encoding)
    if any(d.type != "cpu" for d in devices(encoding)):
        raise ValueError("need an encoding in host memory")
    kind = _structure(local)
    if live(encoding):
        raise ValueError("need a fixed encoding")
    _image(b, encoding.ishape)
    norm = float(torch.linalg.vector_norm(b, dtype=torch.complex128))
    if not norm:
        raise ValueError("relative residual needs a nonzero right side")
    if method == "direct" and kind == "nufft":
        raise ValueError("no verified direct reduction for this encoding")

    label = "none"
    if method == "cg" or settings or kind == "nufft":
        iters = 30 if iters is None else iters
        check = 5 if check is None else check
        if any(
            isinstance(i, bool) or not isinstance(i, int) or i <= 0
            for i in (iters, check)
        ):
            raise ValueError("need positive CG iteration and check counts")
        if x0 is not None:
            _image(x0, encoding.ishape)
        plan = _precond.cg_plan(
            encoding, b, lam=lam, iters=iters, precond=precond, top=top
        )
        if live(plan.normal):
            raise ValueError("need a fixed normal")
        if plan.precond is not None:
            label = type(plan.precond).__name__
        chosen = "cg"
        why = "direct NUFFT pair"
        if method == "cg":
            why = "requested CG"
        elif settings:
            why = "explicit CG settings"
        reason = f"{why}, {plan.reason}"
        x = _solvers.cg(
            plan.normal,
            b,
            lam=lam,
            tol=tol,
            iters=iters,
            check=check,
            x0=x0,
            precond=plan.precond,
        )
    else:
        x, chosen, reason = _direct(encoding, b, lam, tol, local, transform, gain, kind)

    r = encoding.H(encoding(x)) + lam * x - b
    error = float(torch.linalg.vector_norm(r, dtype=torch.complex128)) / norm
    # Neither this residual nor the one that CG updates is known better than FP32
    # rounds: where CG ended just below ``tol``, it was chance on which side this fell.
    if not math.isfinite(error) or error > tol + torch.finfo(torch.float32).eps:
        raise FloatingPointError(
            f"{chosen} ({reason}) missed original residual {error} > {tol}"
        )
    return Result(x, chosen, label, reason, error)


def _direct(encoding, b, lam, tol, local, transform, gain, kind):
    """Apply a verified local reduction before the caller checks its residual."""
    # A = B F. In coordinates y = F x, solve (B* B + lam I) y = F b.
    rhs = b if transform is None else transform(b)
    if kind == "mix":
        chosen, reason = "mix", "independent dense Mix blocks"
        x = _mix_solve.shifted(local, rhs, lam=lam, tol=tol)
    else:
        chosen, reason = "diagonal", "pointwise normal"
        x = _diagonal.shifted(local, rhs, lam=lam, gain=gain)
    if transform is not None:
        chosen, reason = "fft_" + chosen, reason + " in Fourier coordinates"
        if gain is not None:
            reason += " with constant coil maps on retained FFT axes"
        x = transform.H(x)
    elif gain is not None:
        reason += " with constant-magnitude weights along FFT axes"
    elif local is not encoding:
        reason += " after cancelling unitary output FFT"
    return x, chosen, reason
