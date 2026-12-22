# ruff: noqa: B023, E501, F821, UP038
"""Regularisers.

A prior is ``lam * g(T x)`` for a linear transform ``T`` (identity when
absent) and a function ``g`` with a known proximal operator.  Solvers use
:meth:`Prior.prox` on the transformed variable and :meth:`Prior.transform`
to build ``T`` for a given image shape.

Signatures follow the bartorch convention: axes first, then the weight,
e.g. ``priors.Wavelet((-1, -2), 0.005)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from mrlang import linop

__all__ = ["Prior", "L1", "L2", "Wavelet", "TV", "NonNegative", "Denoiser"]


def soft_threshold(x: torch.Tensor, t) -> torch.Tensor:
    """Complex soft thresholding: shrink the magnitude by ``t``, keep the phase."""
    mag = x.abs()
    scale = torch.clamp(mag - t, min=0) / torch.clamp(
        mag, min=torch.finfo(mag.dtype).tiny
    )
    return x * scale


class Prior:
    """Base class for ``lam * g(T x)``.

    Attributes
    ----------
    lam : float
        Regularisation weight.
    """

    lam: float = 0.0
    #: ``True`` when the prior is a function with a real value (not a
    #: plug-in denoiser).
    has_value: bool = True

    def transform(self, shape) -> linop.Linop | None:
        """The transform ``T`` for images of trailing shape ``shape`` (or ``None``)."""
        return None

    def prox(self, z: torch.Tensor, step: float) -> torch.Tensor:
        """``argmin_u 0.5 * ||u - z||^2 + step * lam * g(u)`` in the transformed domain."""
        raise NotImplementedError

    def value(self, z: torch.Tensor) -> torch.Tensor:
        """``lam * g(z)`` in the transformed domain."""
        raise NotImplementedError

    def __repr__(self):
        return f"<{type(self).__name__} lam={self.lam}>"


class L1(Prior):
    """``lam * ||x||_1``."""

    def __init__(self, lam: float):
        self.lam = float(lam)

    def prox(self, z, step):
        return soft_threshold(z, step * self.lam)

    def value(self, z):
        return self.lam * z.abs().sum()


class L2(Prior):
    """Tikhonov ``0.5 * lam * ||x||_2^2``."""

    def __init__(self, lam: float):
        self.lam = float(lam)

    def prox(self, z, step):
        return z / (1.0 + step * self.lam)

    def value(self, z):
        return (
            0.5 * self.lam * (z.real**2 + z.imag**2).sum()
            if z.is_complex()
            else (0.5 * self.lam * (z**2).sum())
        )


class Wavelet(L1):
    """``lam * ||W x||_1`` with an orthogonal wavelet transform over ``axes``."""

    def __init__(
        self, axes: Sequence[int], lam: float, wavelet: str = "db4", levels=None
    ):
        super().__init__(lam)
        self.axes = tuple(axes)
        self.wavelet = wavelet
        self.levels = levels

    def transform(self, shape):
        return linop.Wavelet(shape, self.axes, self.wavelet, self.levels)


class TV(Prior):
    """Isotropic total variation ``lam * sum |grad x|_2`` over ``axes``.

    Its transform (the finite difference gradient) is not unitary, so use
    it with :class:`mrlang.optim.ADMM`.
    """

    def __init__(self, axes: Sequence[int], lam: float):
        self.lam = float(lam)
        self.axes = tuple(axes)

    def transform(self, shape):
        return linop.FiniteDifference(shape, self.axes)

    def _norm(self, z):
        # Joint magnitude over the stacked difference directions.
        return torch.sqrt(
            (z.real**2 + z.imag**2 if z.is_complex() else z ** 2).sum(0, keepdim=True)
        )

    def prox(self, z, step):
        mag = self._norm(z)
        scale = torch.clamp(mag - step * self.lam, min=0) / torch.clamp(
            mag, min=torch.finfo(mag.dtype).tiny
        )
        return z * scale

    def value(self, z):
        return self.lam * self._norm(z).sum()


class NonNegative(Prior):
    """Indicator of real, non-negative images (projection)."""

    def prox(self, z, step):
        if z.is_complex():
            return torch.complex(torch.clamp(z.real, min=0), torch.zeros_like(z.real))
        return torch.clamp(z, min=0)

    def value(self, z):
        return z.real.sum() * 0


class Denoiser(Prior):
    """Plug-and-play prior: an arbitrary denoiser used in place of a prox.

    Parameters
    ----------
    fn : callable
        ``fn(z)`` or ``fn(z, sigma)`` returning the denoised tensor.  Any
        Python callable works, including a ``torch.nn.Module``.
    lam : float
        Passed through ``step * lam`` as the noise level ``sigma`` when
        ``pass_sigma`` is true.
    pass_sigma : bool
        Whether ``fn`` takes the noise level as second argument.

    No convergence guarantee is implied; a denoiser need not be a proximal
    operator.
    """

    has_value = False

    def __init__(self, fn: Callable, lam: float = 1.0, pass_sigma: bool = False):
        self.fn = fn
        self.lam = float(lam)
        self.pass_sigma = bool(pass_sigma)

    def prox(self, z, step):
        if self.pass_sigma:
            return self.fn(z, (step * self.lam) ** 0.5)
        return self.fn(z)

    def value(self, z):
        raise NotImplementedError("a plug-in denoiser has no objective value")
