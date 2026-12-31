"""CPU periodic gradient systems with an explicitly chosen representative."""

import math
from dataclasses import KW_ONLY, dataclass
from typing import NamedTuple

import torch

from ._autograd import tracked
from ._linop import Gradient


@dataclass(frozen=True, eq=False)
class PeriodicPoisson:
    """A fixed periodic gradient G and data on CPU, for :func:`solve`.

    With formulation="system", solve G.H G x = data. With "least_squares",
    minimize ||G x - data||². Supply float32 or complex64 data. Choose
    gauge="mean_zero" or "minimum_norm" for zero mean on every connected
    component, or gauge="mean" and mean= for prescribed component means.
    A scalar mean applies everywhere. A mean tensor has the data dtype
    and the image shape with the active difference axes removed.

    A Boolean mask M can select whole components, replacing G by M G.
    Each excluded pixel then has its own null mode. Its target mean is
    the prescribed scalar or the mean for its original component.

    The system rejects nonzero constant components by default. A positive
    compatibility_rtol explicitly allows a relative defect on each component
    up to that tolerance. The original equation must still pass accuracy.
    """

    gradient: Gradient
    data: torch.Tensor
    _: KW_ONLY
    gauge: str
    mean: float | complex | torch.Tensor | None = None
    formulation: str = "system"
    compatibility_rtol: float = 0.0
    mask: torch.Tensor | None = None


class PoissonResult(NamedTuple):
    x: torch.Tensor
    method: str
    reason: str
    formulation: str
    gauge: str
    axes: tuple[int, ...]
    nullity: int
    unobserved: int
    compatibility_defect: float
    gauge_defect: float
    residual: float
    normal_residual: float
    initial_normal_residual: float
    state_bytes: int
    converged: bool = True
    iterations: int = 0


def _means(problem, axes):
    g, y, mean = problem.gradient, problem.data, problem.mean
    if problem.gauge in ("minimum_norm", "mean_zero"):
        if mean is not None:
            raise ValueError("specifying a mean requires gauge='mean'")
        return y.new_zeros(())
    if problem.gauge != "mean" or mean is None:
        raise ValueError("choose mean_zero, minimum_norm or mean with a target")
    if type(mean) in (float, int, complex):
        if isinstance(mean, complex) and not y.is_complex():
            raise ValueError("a real image requires a real mean")
        mean = y.new_tensor(mean)
    shape = tuple(n for i, n in enumerate(g.ishape) if i not in axes)
    if (
        not isinstance(mean, torch.Tensor)
        or mean.device != y.device
        or mean.dtype != y.dtype
        or mean.layout != torch.strided
        or (mean.ndim and mean.shape != shape)
        or tracked(mean)
        or not torch.isfinite(mean).all()
    ):
        raise ValueError(f"expected a fixed finite scalar or mean of shape {shape}")
    return (
        mean.reshape(tuple(1 if i in axes else n for i, n in enumerate(g.ishape)))
        if mean.ndim
        else mean
    )


def _observation_mask(problem, axes):
    mask = problem.mask
    if mask is None:
        return None, 0
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.device.type != "cpu"
        or mask.layout != torch.strided
    ):
        raise TypeError("expected a Boolean CPU observation mask")
    try:
        mask = torch.broadcast_to(mask, problem.gradient.ishape)
    except RuntimeError as err:
        raise ValueError("mask must broadcast to the image shape") from err
    first = tuple(slice(0, 1) if i in axes else slice(None) for i in range(mask.ndim))
    if not torch.equal(mask, mask[first].expand_as(mask)):
        raise ValueError("mask must select whole periodic components")
    return mask, mask.numel() - int(mask.count_nonzero())


def _constant_defect(rhs, axes, size):
    """Norm of each projection onto a unit constant, before any FFT."""
    if not axes:
        return rhs.abs()
    # The RHS is widened from float32. If the exponent spread plus the
    # growth of a sum fits in the extra 29 bits, every partial sum is exact.
    # Otherwise use compensated summation, separately on real and imaginary
    # parts. A naive reduction can miss a small but incompatible component.
    weights = (torch.view_as_real(rhs) if rhs.is_complex() else rhs).abs()
    largest = float(weights.max())
    weights.masked_fill_(weights == 0, math.inf)
    smallest = float(weights.min())
    if largest * size < smallest * 2**28:
        return rhs.sum(axes, keepdim=True).abs() / math.sqrt(size)
    order = tuple(i for i in range(rhs.ndim) if i not in axes) + axes
    rows = rhs.permute(order).reshape(-1, size)
    defect = rhs.real.new_empty(rows.shape[0])
    for i in range(len(rows)):
        row = rows[i]
        total = math.fsum(row.real.tolist())
        if row.is_complex():
            total = math.hypot(total, math.fsum(row.imag.tolist()))
        defect[i] = abs(total) / math.sqrt(size)
    return defect.reshape(tuple(1 if i in axes else n for i, n in enumerate(rhs.shape)))


def _inverse(rhs, axes, scales):
    # The spectrum is zero exactly when every active frequency is zero.
    # Build it from one-dimensional vectors, without probing basis images.
    if not axes:
        return torch.zeros_like(rhs)
    spectrum = 0
    for axis in axes:
        n = rhs.shape[axis]
        k = torch.arange(n, dtype=torch.float64, device=rhs.device)
        value = 4 * scales[axis] * torch.sin(torch.pi * k / n).square()
        spectrum = spectrum + value.reshape(n, *(1,) * (rhs.ndim - axis - 1))
    dc = tuple(0 if i in axes else slice(None) for i in range(rhs.ndim))
    freq = torch.fft.fftn(rhs, dim=axes)
    freq[dc] = 0
    spectrum[(0,) * spectrum.ndim] = 1
    freq.div_(spectrum)
    x = torch.fft.ifftn(freq, dim=axes)
    return x if rhs.is_complex() else x.real


def solve(problem, accuracy, cap, *, preview=False):
    g, y = problem.gradient, problem.data
    if type(g) is not Gradient:
        raise TypeError("expected a periodic Gradient")
    if problem.formulation not in ("system", "least_squares"):
        raise ValueError("expected system or least_squares")
    fit = problem.formulation == "least_squares"
    rtol = problem.compatibility_rtol
    if type(rtol) not in (int, float) or not 0 <= rtol < 1 or (fit and rtol):
        raise ValueError("compatibility_rtol in [0, 1) applies to systems only")
    shape = g.oshape if fit else g.ishape
    if (
        not isinstance(y, torch.Tensor)
        or y.device.type != "cpu"
        or y.dtype not in (torch.float32, torch.complex64)
        or y.layout != torch.strided
        or y.shape != shape
        or not y.numel()
        or not g.ishape
        or tracked(y)
        or torch._C._are_functorch_transforms_active()
    ):
        raise ValueError(f"need fixed float32 or complex64 CPU data of shape {shape}")

    # Stream one gradient channel at a time. Charge twelve complex128
    # images for transfer, FFT, reductions, result and stencil checks.
    peak = 12 * 16 * math.prod(g.ishape)
    if peak > cap:
        raise MemoryError(f"periodic direct solve needs {peak} bytes")
    scales = {}
    for axis, s in zip(g.axes, g.scales, strict=True):
        if (
            not math.isfinite(s)
            or abs(s) > torch.finfo(torch.float32).max
            or (s and abs(s) < torch.finfo(torch.float32).tiny)
        ):
            raise ValueError("expected finite normal float32 scales or zero")
        if s and g.ishape[axis] > 1:
            scales[axis] = scales.get(axis, 0) + s * s
    axes = tuple(scales)
    size = math.prod(g.ishape[i] for i in axes)
    target = _means(problem, axes)
    mask, unobserved = _observation_mask(problem, axes)
    dtype = torch.complex128 if y.is_complex() else torch.float64

    def mean(z):
        return z.mean(axes, keepdim=True) if axes else z

    def norm(z):
        return torch.linalg.vector_norm(z, dim=axes, keepdim=True) if axes else z.abs()

    rows = tuple(zip(g.axes, g.scales, strict=True))
    if fit:
        rhs = y.new_zeros(g.ishape, dtype=dtype)
        for channel, (axis, scale) in enumerate(rows):
            row = y[channel].to(dtype)
            if mask is not None:
                row = row * mask
            rhs.add_(torch.roll(row, 1, axis) - row, alpha=scale)
        del row
    else:
        rhs = y.to(dtype)
    if not torch.isfinite(rhs).all():
        raise ValueError("expected finite data")
    # Each excluded pixel is its own component. Its relative defect
    # would be one for any nonzero value, including opposite pairs.
    if unobserved:
        missing = rhs[~mask].norm()
        if missing:
            raise ValueError(
                f"incompatible periodic system, unobserved defect {float(missing):.8g}"
            )
    initial = norm(rhs)
    defect = (
        math.sqrt(size) * mean(rhs).abs() if fit else _constant_defect(rhs, axes, size)
    )
    if not fit and (defect > rtol * initial).any():
        raise ValueError(
            f"incompatible periodic system, constant defect {float(defect.norm()):.8g}"
        )

    if preview:
        from ._precision_solve import _Proposal

        return _Proposal(
            "direct",
            f"periodic inversion on axes {axes} with {problem.gauge} gauge",
            peak,
        )
    x = (_inverse(rhs, axes, scales) + target).to(y.dtype)
    point = x.to(dtype)
    gauge_error = (mean(point) - target).abs()
    if unobserved:
        gauge_error = torch.where(mask, gauge_error, (point - target).abs())
    if not (gauge_error <= accuracy * target.to(dtype).abs().clamp_min(1)).all():
        raise FloatingPointError("periodic solution failed its mean constraint")

    # Re-evaluate the spatial stencil on the returned (rounded) image.
    # For least squares the original data residual may legitimately persist.
    error = torch.zeros_like(rhs) if fit else -rhs
    data_error = 0.0
    for channel, (axis, scale) in enumerate(rows):
        diff = (torch.roll(point, -1, axis) - point) * scale
        if mask is not None:
            diff.mul_(mask)
        if fit:
            diff -= y[channel]
            data_error = math.hypot(data_error, float(diff.norm()))
            if mask is not None:
                diff.mul_(mask)
        error.add_(torch.roll(diff, 1, axis) - diff, alpha=scale)
    if not (norm(error) <= accuracy * initial).all():
        raise FloatingPointError("periodic solution failed original residual check")
    residual = float(error.norm())
    return PoissonResult(
        x,
        "direct",
        "periodic gradient diagonal in Fourier coordinates",
        problem.formulation,
        problem.gauge,
        axes,
        (point.numel() - unobserved) // size + unobserved,
        unobserved,
        float(defect.norm()),
        float(gauge_error.max()),
        data_error if fit else residual,
        residual,
        float(initial.norm()),
        peak,
    )
