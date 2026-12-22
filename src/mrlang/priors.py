"""Priors: what is known about the image, with how much it counts.

A prior is ``g(G x)``: a functional ``g`` with its weight, and a linear
transform ``G`` (the identity for most).  Solvers take priors in place of a
proximal function::

    x = mr.fista(A.N, A.H(y), mr.priors.Wavelet((-2, -1), 2e-3))
    x = mr.admm(A.N, A.H(y), [mr.priors.TotalVariation((-2, -1), 1e-3),
                              mr.priors.L2(1e-4)])

Names and arguments follow bartorch's, and a weight means the same; the
classes note where results differ, and src/tests/test_against_bartorch.py
compares them where bartorch is installed.  Any object with ``prox(v, step)``
and ``transform(shape)`` can be used, so a prior of one's own is a small class.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

from ._linop import Gradient, LinearOperator
from ._priors import Wavelet as _WaveletTransform
from ._priors import _shrink_in_place, low_rank_threshold, singular_values
from ._solvers import soft_threshold

__all__ = [
    "Prior",
    "L1",
    "L2",
    "Wavelet",
    "TotalVariation",
    "LocallyLowRank",
    "NonNegative",
    "ImplicitPrior",
]


def _axes(axes: int | Sequence[int] | None) -> tuple[int, ...]:
    return () if axes is None else (axes,) if isinstance(axes, int) else tuple(axes)


def _magnitude(x: torch.Tensor, joint_axes: tuple[int, ...]) -> torch.Tensor:
    if joint_axes:
        return torch.linalg.vector_norm(x, dim=joint_axes)
    return x.abs()


class Prior:
    """``g(G x)``.  Subclasses give ``prox`` and, unless ``G`` is the
    identity, ``transform``."""

    def transform(self, shape: Sequence[int]) -> LinearOperator | None:
        """``G`` for an image of ``shape``; None for the identity."""
        return None

    def prox(self, v: torch.Tensor, step: float) -> torch.Tensor:
        """``argmin_z g(z) + ||z - v||^2 / (2 step)``.  May overwrite ``v``
        and return it."""
        raise NotImplementedError

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The value ``g(G x)``, as a real scalar tensor."""
        raise NotImplementedError

    def __repr__(self) -> str:
        shown = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        inside = ", ".join(f"{k}={v}" for k, v in shown.items() if v != ())
        return f"{type(self).__name__}({inside})"


class L1(Prior):
    """``weight * ||x||_1``.  Entries along ``joint_axes`` are kept or
    shrunk together, as one 2-norm."""

    def __init__(self, weight: float, joint_axes: int | Sequence[int] = ()) -> None:
        self.weight = float(weight)
        self.joint_axes = _axes(joint_axes)

    def prox(self, v, step):
        return soft_threshold(v, self.weight * step, self.joint_axes)

    def __call__(self, x):
        return self.weight * _magnitude(x, self.joint_axes).sum()


class L2(Prior):
    """``weight / 2 * ||x||^2`` (Tikhonov)."""

    def __init__(self, weight: float) -> None:
        self.weight = float(weight)

    def prox(self, v, step):
        return v.mul_(1.0 / (1.0 + self.weight * step))

    def __call__(self, x):
        return 0.5 * self.weight * torch.linalg.vector_norm(x) ** 2


class Wavelet(Prior):
    """``weight * ||W x||_1`` with ``W`` an orthogonal wavelet transform over
    ``axes``.

    ``W`` is inside the proximal step (transform, shrink, transform back), so
    the prior works with ``fista`` as well as ``admm``.  ``"haar"`` equals
    BART's; ``"dau2"`` does except near the edges of the image, where BART keeps
    a few extra coefficients and this transform is periodic.

    Parameters
    ----------
    axes, weight, joint_axes
        ``joint_axes``: coefficients along them are shrunk together.
    family : ``"dau2"`` (default), ``"haar"``, ``"db4"``
    levels : int, optional
        By default BART's: another level as long as the band it splits has 16
        entries or more, and the sizes are divisible.
    randshift : bool
        Shift the image by a random offset before each transform and back
        after it (cycle spinning), which avoids blocky artefacts.
    """

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float,
        joint_axes: int | Sequence[int] = (),
        *,
        family: str = "dau2",
        levels: int | None = None,
        randshift: bool = True,
        seed: int = 0,
    ) -> None:
        self.axes = _axes(axes)
        self.weight = float(weight)
        self.joint_axes = _axes(joint_axes)
        self.family, self.levels, self.randshift = family, levels, bool(randshift)
        self._generator = torch.Generator().manual_seed(seed)
        self._transforms: dict[tuple[int, ...], LinearOperator] = {}

    def wavelet(self, shape: Sequence[int]) -> LinearOperator:
        """The transform ``W`` for an image of ``shape``."""
        shape = tuple(shape)
        if shape not in self._transforms:
            levels = self.levels
            if levels is None:
                # BART's rule (wavelet_filter_flags in src/wavelet/wavelet.c, with
                # the minimum size of 16 of src/grecon/optreg.c): split again
                # while the band is not below 16.  Halving must come out even.
                sizes = [shape[a] for a in self.axes]
                levels = 1
                while all(
                    n >> levels >= 16 and n % 2 ** (levels + 1) == 0 for n in sizes
                ):
                    levels += 1
            name = {"dau2": "db2"}.get(self.family, self.family)
            self._transforms[shape] = _WaveletTransform(shape, self.axes, levels, name)
        return self._transforms[shape]

    def prox(self, v, step):
        W = self.wavelet(v.shape)
        shifts = None
        if self.randshift:
            shifts = torch.randint(0, 2**W.levels, (len(self.axes),), generator=self._generator).tolist()  # fmt: skip # noqa: E501
            v = torch.roll(v, shifts, self.axes)
        c = soft_threshold(W(v), self.weight * step, self.joint_axes)
        del v
        out = W.H(c)
        if shifts is not None:
            out = torch.roll(out, [-s for s in shifts], self.axes)
        return out

    def __call__(self, x):
        c = self.wavelet(x.shape)(x)
        return self.weight * _magnitude(c, self.joint_axes).sum()


class TotalVariation(Prior):
    """``weight * sum_r ||(grad x)_r||_2``: isotropic total variation over
    ``axes``.  Its transform is ``Gradient``, so it needs ``admm``.

    Differences along ``joint_axes`` of the image (contrasts, say) are shrunk
    together.  ``isotropic=False`` shrinks each direction on its own.
    """

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float,
        joint_axes: int | Sequence[int] = (),
        *,
        isotropic: bool = True,
    ) -> None:
        self.axes = _axes(axes)
        self.weight = float(weight)
        self.joint_axes = _axes(joint_axes)
        self.isotropic = bool(isotropic)

    def transform(self, shape):
        return Gradient(shape, self.axes)

    def _joint(self, ndim: int) -> tuple[int, ...]:
        # The differences are stacked on a new axis in front of the image's.
        joint = tuple(1 + a % (ndim - 1) for a in self.joint_axes)
        return (0, *joint) if self.isotropic else joint

    def prox(self, v, step):
        return soft_threshold(v, self.weight * step, self._joint(v.dim()))

    def __call__(self, x):
        d = self.transform(x.shape)(x)
        return self.weight * _magnitude(d, self._joint(d.dim())).sum()


class LocallyLowRank(Prior):
    """``weight`` times the sum of the singular values of every image block,
    as in BART (``src/lowrank/lrthresh.c``).

    A block spans ``block`` entries along each of ``axes``; with
    ``joint_axes`` (echoes, frames, coefficients) it is a matrix of those by
    the block's voxels.  They default to every axis not in ``axes``; axes in
    neither are treated independently.  ``randshift`` moves the grid of
    blocks at random at each application.  An axis that ``block`` does not
    divide is extended periodically, and one shorter than ``block`` is
    covered by one block.

    As in BART, ``weight`` is multiplied by ``sqrt(m) + sqrt(n) +
    sqrt(log(B min(m, n)))`` for ``B`` blocks of ``m`` by ``n``, about the
    largest singular value of unit noise, so that one weight serves blocks of
    any size (``scaled=False`` leaves it out).

    The arguments follow bartorch's documentation.  In bartorch 0.0.63 the
    blocks extend over ``joint_axes`` instead: its ``LocallyLowRank(axes=s,
    joint_axes=s)`` is ``LocallyLowRank(s)`` here.
    """

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float,
        joint_axes: int | Sequence[int] | None = None,
        *,
        block: int = 8,
        randshift: bool = True,
        scaled: bool = True,
        seed: int = 0,
    ) -> None:
        self.axes = _axes(axes)
        self.weight = float(weight)
        self.joint_axes = None if joint_axes is None else _axes(joint_axes)
        self.block, self.randshift = int(block), bool(randshift)
        self.scaled = bool(scaled)
        self._generator = torch.Generator().manual_seed(seed)

    def _grid(self, shape: Sequence[int]) -> tuple[list[int], list[int], float]:
        """The block's size along each of ``axes``, the sizes the axes are
        extended to, and the weight for blocks of that size."""
        rank = len(shape)
        axes = [a % rank for a in self.axes]
        block = [min(self.block, shape[a]) for a in axes]
        sizes = [-(-shape[a] // b) * b for a, b in zip(axes, block, strict=True)]
        if not self.scaled:
            return block, sizes, self.weight
        if self.joint_axes is None:
            joint = [a for a in range(rank) if a not in axes]
        else:
            joint = [a % rank for a in self.joint_axes]
        m, n = math.prod(shape[a] for a in joint), math.prod(block)
        rest = [d for a, d in enumerate(shape) if a not in axes and a not in joint]
        count = math.prod(rest) * math.prod(sizes) // n
        width = m**0.5 + n**0.5 + math.log(max(count * min(m, n), 1)) ** 0.5
        return block, sizes, self.weight * width

    def _extended(self, x: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
        for a, size in zip(self.axes, sizes, strict=True):
            if size > x.shape[a]:
                x = torch.cat([x, x.narrow(a, 0, size - x.shape[a])], dim=a)
        return x

    def prox(self, v, step):
        block, sizes, weight = self._grid(v.shape)
        shape, t = v.shape, weight * step
        v = self._extended(v, sizes)
        shifts = None
        if self.randshift:
            shifts = [
                int(torch.randint(0, b, (), generator=self._generator)) for b in block
            ]
        if t > 0 and _shrink_in_place(
            v, t, block, self.axes, self.joint_axes, shifts and [-s for s in shifts]
        ):
            out = v
        else:
            if shifts is not None:
                v = torch.roll(v, shifts, self.axes)
            out = low_rank_threshold(v, t, block, self.axes, self.joint_axes)
            if shifts is not None:
                out = torch.roll(out, [-s for s in shifts], self.axes)
        if out.shape != shape:
            for a in self.axes:
                out = out.narrow(a, 0, shape[a])
            out = out.contiguous()
        return out

    def __call__(self, x):
        block, sizes, weight = self._grid(x.shape)
        s = singular_values(self._extended(x, sizes), block, self.axes, self.joint_axes)
        return weight * s.sum()


class NonNegative(Prior):
    """The real and the imaginary part are each at least zero."""

    def prox(self, v, step):
        (torch.view_as_real(v) if v.is_complex() else v).clamp_(min=0)
        return v

    def __call__(self, x):
        parts = torch.view_as_real(x) if x.is_complex() else x
        inside = (parts >= 0).all()
        return torch.where(inside, 0.0, torch.inf)


class ImplicitPrior(Prior):
    """A denoiser used as the proximal step (plug and play).

    ``denoiser(x)``, or ``denoiser(x, sigma)`` when ``sigma`` is given, on the
    complex image; it does not depend on the solver's step size.  With
    ``transform`` (a linear operator) it works on ``transform(x)``, which
    needs ``admm``.
    """

    def __init__(
        self,
        denoiser: Callable[..., torch.Tensor],
        sigma: float | None = None,
        *,
        transform: LinearOperator | None = None,
    ) -> None:
        self.denoiser, self.sigma = denoiser, sigma
        self._transform = transform

    def transform(self, shape):
        if self._transform is not None and self._transform.ishape != tuple(shape):
            raise ValueError(
                f"the prior's transform takes {self._transform.ishape}, not {tuple(shape)}"  # noqa: E501
            )
        return self._transform

    def prox(self, v, step):
        return self.denoiser(v) if self.sigma is None else self.denoiser(v, self.sigma)
