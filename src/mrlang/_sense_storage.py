"""Opt-in compact storage for fixed CPU Cartesian SENSE reconstructions."""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from . import _least_squares as ls
from ._autograd import tracked
from ._linop import FFT, Coils, LinearOperator, Sampling, as_given
from ._precision_solve import LeastSquares
from ._solvers import cg


class StorageSolution(NamedTuple):
    x: torch.Tensor
    relative_bound: float
    products: int | None


class ImageStorageSolution(NamedTuple):
    x: torch.Tensor
    relative_bound: float
    products: int | None
    image_bound: float


def _transform(x, inverse=False):
    fft = torch.fft.ifft2 if inverse else torch.fft.fft2
    return torch.fft.fftshift(fft(torch.fft.ifftshift(x), norm="ortho"))


class _Fold(NamedTuple):
    axis: int
    sign: int

    def __call__(self, x):
        first, second = x.chunk(2, dim=self.axis)
        first.add_(second, alpha=self.sign).mul_(0.5)
        second.copy_(first)
        if self.sign < 0:
            second.neg_()
        return x


class _Fourier(NamedTuple):
    keep: torch.Tensor
    axes: tuple[int, ...]

    def __call__(self, x):
        y = torch.fft.fftn(x, dim=self.axes, norm="ortho")
        return torch.fft.ifftn(y.mul_(self.keep), dim=self.axes, norm="ortho")


def _projector(mask):
    """Apply F.H mask F to a private 2D coil image, consuming its storage."""
    # The uncentered Fourier normal commutes with spatial translation.
    # Shift the mask once and omit the two spatial shifts on every call.
    keep = torch.fft.ifftshift(mask)
    axes = tuple(
        axis
        for axis in (0, 1)
        if not torch.equal(keep, keep.narrow(axis, 0, 1).expand_as(keep))
    )
    if not axes:
        return (lambda x: x) if bool(keep[0, 0]) else (lambda x: x.zero_())
    if len(axes) == 1:
        axis = axes[0]
        line = keep.select(1 - axis, 0)
        if len(line) % 2 == 0:
            parity = int(not line[0])
            if line[parity::2].all() and not line[1 - parity :: 2].any():
                # Even lines average a pair of aliases. Odd lines take
                # their half difference and negate it at the second site.
                return _Fold(axis, 1 if parity == 0 else -1)

    return _Fourier(keep, axes)


@dataclass(frozen=True, eq=False)
class _Maps:
    codes: torch.Tensor
    scales: torch.Tensor | None
    mask: torch.Tensor

    def coil(self, i):
        parts = self.codes[i].float()
        if self.scales is not None:
            parts.mul_(self.scales[i])
        return torch.view_as_complex(parts)

    def adjoint(self, data, x=None, *, need_norm=True):
        # FP64 check of Q.H y or Q.H (Q x - y), one coil at a time.
        total = data.new_zeros(self.mask.shape, dtype=torch.complex128)
        square = 0.0
        for i, y in enumerate(data):
            c = self.coil(i).cdouble()
            signal = y.cdouble() if x is None else _transform(c * x) - y
            signal.mul_(self.mask)
            if need_norm:
                square += float(signal.abs().square().sum())
            total.addcmul_(c.conj(), _transform(signal, inverse=True))
        return total, math.sqrt(square) if need_norm else None

    def normal(self, x, project):
        result = torch.zeros_like(x)
        for i in range(len(self.codes)):
            c = self.coil(i)
            result.addcmul_(c.conj(), project(c * x))
        return result


def _pack(maps, mask, storage):
    pairs = torch.view_as_real(maps.resolve_conj().resolve_neg())
    scales = None
    if storage == "int8":
        scales = pairs.abs().flatten(1).amax(1) / 127
        scales.masked_fill_(scales == 0, 1)
        codes = torch.empty_like(
            pairs, dtype=torch.int8, memory_format=torch.contiguous_format
        )
        for i, values in enumerate(pairs):
            codes[i].copy_((values / scales[i]).round().clamp_(-127, 127))
    else:
        dtype = torch.float16 if storage == "fp16" else torch.float32
        codes = pairs.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)
    return _measure(maps, _Maps(codes, scales, mask))


def _measure(maps, packed):
    mask = packed.mask
    error = maps.real.new_zeros(mask.shape, dtype=torch.float64)
    power = torch.zeros_like(error)
    for i, m in enumerate(maps):
        exact = m.cdouble()
        power.add_(exact.abs().square())
        error.add_((exact - packed.coil(i)).abs().square())
    delta = math.sqrt(float(error.max()))
    norm = math.sqrt(float(power.max()))
    if not math.isfinite(delta):
        raise FloatingPointError("storage overflow")
    return packed, delta, norm


def _generated(maps, mask, storage):
    """Build the normal from the very same snapshot used for verification."""
    from . import _composed, _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("generated CPU SENSE requires the native CPU solver")

    if storage == "bf16":
        coils = Coils(
            maps.resolve_conj().resolve_neg(), mask.shape, storage=torch.bfloat16
        )
        codes = coils.weights
    else:
        snapshot = maps.clone(memory_format=torch.contiguous_format)
        coils = Coils(snapshot, mask.shape)
        codes = torch.view_as_real(coils.weights)
    packed, delta, norm = _measure(maps, _Maps(codes, None, mask))
    encoding = Sampling(mask, maps.shape) @ FFT(maps.shape, axes=(1, 2)) @ coils
    normal = _composed.composed(encoding.N, maps.device)
    if isinstance(normal, str):
        return normal
    if normal.called is None:
        return "no native CPU call for generated passes"
    return packed, delta, norm, normal


def _tolerance(accuracy, image_accuracy, shift, delta, norm):
    if image_accuracy is None:
        return min(accuracy / 4, 1e-5)
    # Every upper estimate of the form below already includes delta * norm
    # per unit image norm. No CG iteration can reduce that term.
    margin = shift * (image_accuracy / (1 + image_accuracy)) - delta * norm
    if margin <= 0:
        raise FloatingPointError("map perturbation exhausts image error allowance")
    # If ||r|| <= t ||Q.H y||, then ||r||/||x|| <= L t/(1-t).
    # Aim for half the remaining allowance. Always audit the returned x.
    upper = (norm + delta) ** 2 + shift
    return min(accuracy / 4, margin / (2 * upper + margin))


def _solve(packed, data, damp, accuracy, iters, delta, norm, image_accuracy, passes):
    tol = _tolerance(accuracy, image_accuracy, damp**2, delta, norm)
    rhs, magnitude = packed.adjoint(data)
    # With ||A-Q|| <= delta, bound ||A.H y|| from below and
    # ||A.H(Ax-y) - Q.H(Qx-y)|| by splitting at A.H(Qx-y).
    lower = float(rhs.norm()) - delta * magnitude
    if not lower > 0:
        raise FloatingPointError("no positive lower bound on original RHS")
    project = _projector(packed.mask) if passes is None else None
    products = 0

    def normal(x):
        nonlocal products
        products += 1
        return packed.normal(x, project)

    x = cg(
        normal if passes is None else passes,
        rhs.cfloat(),
        lam=damp**2,
        iters=iters,
        tol=tol,
        check=1,
        device="cpu",
    )
    image = x.cdouble()
    gradient, residual = packed.adjoint(data, image)
    raw = float((gradient + damp**2 * image).norm())
    length = float(image.norm())
    upper = raw + delta * (residual + norm * length)
    bound = upper / lower
    if not bound <= accuracy:
        raise FloatingPointError(f"original relative residual bound {bound:g} failed")
    count = products if passes is None else None
    if image_accuracy is None:
        return StorageSolution(x, bound, count)
    # The original normal is bounded below by damp² I. Reverse triangle
    # inequality gives ||x*|| >= ||x|| - upper/damp².
    denominator = damp**2 * length - upper
    image_bound = upper / denominator if denominator > 0 else math.inf
    if not image_bound <= image_accuracy:
        raise FloatingPointError(f"relative image bound {image_bound:g} failed")
    return ImageStorageSolution(x, bound, count, image_bound)


@dataclass(frozen=True, eq=False)
class SenseStoragePlan:
    """Fixed snapshot with a checked replay on new complex64 CPU data."""

    storage: str
    retained_bytes: int
    accuracy: float
    damp: float
    iters: int
    original_relative_residual: float
    calibration_bound: float
    refusals: tuple[str, ...]
    _maps: _Maps = field(repr=False)
    _delta: float = field(repr=False)
    _norm: float = field(repr=False)

    image_accuracy: float | None = None
    calibration_image_bound: float | None = None
    _passes: LinearOperator | None = field(default=None, repr=False)

    @property
    def generated(self) -> bool:
        return self._passes is not None

    def solve(self, data: torch.Tensor) -> StorageSolution | ImageStorageSolution:
        """Run CG and reject replay if either requested accuracy check fails."""
        if (
            not isinstance(data, torch.Tensor)
            or data.shape != self._maps.codes.shape[:-1]
            or data.dtype != torch.complex64
            or data.device.type != "cpu"
            or data.layout != torch.strided
            or tracked(data)
            or torch._C._are_functorch_transforms_active()
            or not torch.isfinite(data).all()
        ):
            raise ValueError(
                "need finite fixed complex64 CPU data of the calibrated shape"
            )
        return _solve(
            self._maps,
            data,
            self.damp,
            self.accuracy,
            self.iters,
            self._delta,
            self._norm,
            self.image_accuracy,
            self._passes,
        )


def _inputs(problem):
    if not isinstance(problem, LeastSquares):
        raise TypeError("expected a LeastSquares problem")
    a, b = problem.encoding, problem.data
    ls._validate(a, b, False)
    factors = a._factors()
    if tuple(map(type, factors)) == (FFT, Coils):
        mask = None
    elif tuple(map(type, factors)) == (Sampling, FFT, Coils):
        mask = as_given(factors[0]).expand(a.oshape)
    else:
        raise ValueError("need Cartesian FFT and Coils with optional Sampling")
    fft, coils = factors[-2:]
    maps = as_given(coils)
    if (
        len(a.ishape) != 2
        or maps.shape != a.oshape
        or maps.dtype != torch.complex64
        or fft.axes != (1, 2)
        or not fft.centered
        or not torch.isfinite(maps).all()
        or not torch.isfinite(b).all()
    ):
        raise ValueError(
            "need finite full complex64 maps and data with centered 2D FFT"
        )
    if mask is None:
        mask = b.new_ones(a.ishape, dtype=torch.bool)
    else:
        shared = mask[0].to(
            dtype=torch.bool, copy=True, memory_format=torch.contiguous_format
        )
        if not torch.equal(mask, shared.expand_as(mask)):
            raise ValueError("need one binary mask shared by all coils")
        mask = shared
    return maps, mask, b


def tune_sense_storage(
    problem: LeastSquares,
    *,
    accuracy: float,
    image_accuracy: float | None = None,
    generated: bool = False,
    max_storage_bytes: int | None = None,
    storage: str = "auto",
    iters: int = 100,
) -> SenseStoragePlan:
    """Choose retained coil storage for repeated fixed CPU SENSE CG solves.

    Require positively damped, centered Cartesian 2D SENSE with optional
    shared binary Sampling. Try per-coil scaled int8, fp16 and fp32 in
    increasing payload order, or pin storage to one of these strings.
    With generated=True use the existing CPU passes with bf16 or fp32 maps.
    image_accuracy additionally bounds relative image error against the
    original damped solution, including on replay. The inequalities are
    evaluated numerically, without directed rounding.
    Check the original relative normal residual on the example and a
    map perturbation estimate on every solve. Release caller-owned inputs
    separately. max_storage_bytes covers retained tensor payload plus two
    error scalars, excluding setup, CG and FFT workspace. No derivatives.
    """
    if not isinstance(generated, bool):
        raise TypeError("generated must be a bool")
    formats = ("bf16", "fp32") if generated else ("int8", "fp16", "fp32")
    if storage not in ("auto", *formats):
        raise ValueError(f"expected auto or one of {formats}")
    if image_accuracy is not None and (
        type(image_accuracy) not in (int, float) or not 0 < image_accuracy < 1
    ):
        raise ValueError("need image_accuracy between zero and one")
    if max_storage_bytes is not None and (
        not isinstance(max_storage_bytes, int)
        or isinstance(max_storage_bytes, bool)
        or max_storage_bytes < 0
    ):
        raise ValueError("need a nonnegative integer storage budget")
    maps, mask, data = _inputs(problem)
    damp = problem.damp
    ls._settings(damp, accuracy, iters, 1, None, False, False)
    if not damp:
        raise ValueError("need positive damping")
    n = maps.numel()
    if generated:
        mask = mask.float()
        sizes = dict(bf16=4 * n, fp32=8 * n)
    else:
        sizes = dict(int8=2 * n + 4 * len(maps), fp16=4 * n, fp32=8 * n)
    refusals = []
    initial = None
    failed_accuracy = False
    original = _Maps(torch.view_as_real(maps.resolve_conj().resolve_neg()), None, mask)
    for kind in sorted(sizes, key=sizes.get):
        if storage not in ("auto", kind):
            continue
        size = sizes[kind] + mask.nbytes + 16
        if max_storage_bytes is not None and size > max_storage_bytes:
            refusals.append(f"{kind} needs {size} bytes")
            continue
        if initial is None:
            rhs, _ = original.adjoint(data, need_norm=False)
            initial = float(rhs.norm())
            del rhs
            if not initial > 0:
                raise ValueError("need a nonzero original RHS")
        try:
            passes = None
            if generated:
                candidate = _generated(maps, mask, kind)
                if isinstance(candidate, str):
                    refusals.append(f"{kind}: {candidate}")
                    continue
                packed, delta, norm, passes = candidate
                del candidate
            else:
                packed, delta, norm = _pack(maps, mask, kind)
            out = _solve(
                packed, data, damp, accuracy, iters, delta, norm, image_accuracy, passes
            )
            image = out.x.cdouble()
            gradient, _ = original.adjoint(data, image, need_norm=False)
            relative = float((gradient + damp**2 * image).norm()) / initial
            if not relative <= accuracy:
                raise FloatingPointError(
                    f"original relative residual {relative:g} failed"
                )
            return SenseStoragePlan(
                kind,
                size,
                accuracy,
                damp,
                iters,
                relative,
                out.relative_bound,
                tuple(refusals),
                packed,
                delta,
                norm,
                image_accuracy,
                out.image_bound if image_accuracy is not None else None,
                passes,
            )
        except FloatingPointError as error:
            failed_accuracy = True
            refusals.append(f"{kind}: {error}")
            packed = passes = None
    message = ", ".join(refusals)
    if initial is None:
        raise MemoryError(message)
    if not failed_accuracy:
        raise RuntimeError(f"generated CPU SENSE passes unavailable: {message}")
    raise FloatingPointError(message)
