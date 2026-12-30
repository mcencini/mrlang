"""Implicit products for the original damped SENSE equation."""

from typing import NamedTuple

import torch

from ._adaptive_cg import _solve
from ._autograd import live
from ._linop import FFT, Coils, LinearOperator, Sampling, _Compose, as_given
from ._precision_solve import LeastSquares


class _Settings(NamedTuple):
    shift: float
    accuracy: float
    image_accuracy: float | None
    iters: int
    storage: torch.dtype | None
    map_policy: str
    precond: str | LinearOperator | None


def _fft(x, inverse=False):
    axes = (-2, -1)
    fft = torch.fft.ifft2 if inverse else torch.fft.fft2
    y = fft(torch.fft.ifftshift(x, dim=axes), norm="ortho")
    return torch.fft.fftshift(y, dim=axes)


class _Implicit(torch.autograd.Function):
    """H x = A.H data on the first call, H x = rhs on recursive calls."""

    @staticmethod
    def forward(ctx, maps, source, mask, settings, primal):
        ctx.settings = settings
        ctx.primal = primal is not None
        if ctx.primal:
            x = primal.clone()
        else:
            # Build from saved original maps and the exact mask snapshot.
            m = maps.detach()
            a = _Compose(
                [
                    Sampling(mask, m.shape),
                    FFT(m.shape, axes=(1, 2)),
                    Coils(m, m.shape[1:], storage=settings.storage),
                ],
                simple=True,
            )
            x = _solve(
                a,
                m,
                mask,
                settings.shift,
                settings.accuracy,
                settings.image_accuracy,
                settings.iters,
                rhs=source.detach(),
                map_policy=settings.map_policy,
                precond=settings.precond,
            ).x
        # Saving the output preserves its implicit edge for higher orders.
        ctx.save_for_backward(maps, source, mask, x)
        ctx.save_for_forward(maps, source, mask, x)
        return x

    @staticmethod
    def backward(ctx, grad):
        maps, source, mask, x = ctx.saved_tensors
        z = _Implicit.apply(maps, grad, mask, ctx.settings, None)
        # Re <z, db - dH x>. Both occurrences of the maps contribute.
        az = mask * _fft(maps * z)
        dm = None
        if ctx.needs_input_grad[0]:
            r = -_fft(maps * x)
            if ctx.primal:
                r = r + source
            dm = (
                _fft(mask * r, inverse=True) * z.conj()
                - _fft(az, inverse=True) * x.conj()
            )
            dm = dm.to(maps.dtype)
        ds = az.to(source.dtype) if ctx.primal else z
        return dm, ds, None, None, None

    @staticmethod
    def jvp(ctx, dm, ds, _mask, _settings, _primal):
        maps, source, mask, x = ctx.saved_tensors
        r = -_fft(maps * x)
        dr = -_fft(dm * x)
        if ctx.primal:
            r = r + source
            dr = dr + ds
        rhs = (
            dm.conj() * _fft(mask * r, inverse=True)
            + maps.conj() * _fft(mask * dr, inverse=True)
        ).sum(0)
        if not ctx.primal:
            rhs = rhs + ds
        return _Implicit.apply(maps, rhs, mask, ctx.settings, None)


def detach(problem):
    if (
        not isinstance(problem, LeastSquares)
        or not isinstance(problem.encoding, LinearOperator)
        or not isinstance(problem.data, torch.Tensor)
    ):
        raise TypeError("expected a LeastSquares problem with an encoding and data")
    if torch._C._are_functorch_transforms_active():
        raise ValueError("adaptive_cg does not support torch.func transforms")
    a = problem.encoding
    a._renew()
    factors = list(a._factors())
    if tuple(map(type, factors)) not in ((Sampling, FFT, Coils), (FFT, Coils)):
        raise ValueError("need Cartesian FFT and Coils with optional Sampling")
    if any(live(f) for f in factors[:-1]):
        raise ValueError("need fixed sampling")
    coils = factors[-1]
    if (
        coils.pairs
        or coils._rounded
        or getattr(coils, "_rewritten", False)
        or "_written" in vars(coils)
    ):
        raise ValueError("need original full-precision coil maps")
    maps = coils._live_weights() if "_live" in vars(coils) else as_given(coils)
    storage = torch.complex64 if coils._asked else None
    factors[-1] = Coils(maps.detach(), a.ishape, storage=storage)
    fixed = LeastSquares(
        _Compose(factors, simple=True), problem.data.detach(), problem.damp
    )
    return fixed, (maps, problem.data, storage)


def bind(
    out, trainable, mask, shift, accuracy, image_accuracy, iters, map_policy, precond
):
    maps, data, storage = trainable
    settings = _Settings(
        shift, min(accuracy, 1e-10), image_accuracy, iters, storage, map_policy, precond
    )
    x = _Implicit.apply(maps, data, mask, settings, out.x)
    return out._replace(x=x)
