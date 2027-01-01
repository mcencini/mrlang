"""Priors: what is known about the image, with how much it counts.

A prior is ``g(G x)``: a functional ``g`` with its weight, and a linear
transform ``G`` (the identity for most).  Solvers take priors in place of a
proximal function::

    x = mr.fista(A.N, A.H(y), mr.priors.Wavelet((-2, -1), 2e-3))
    x = mr.admm(A.N, A.H(y), [mr.priors.TotalVariation((-2, -1), 1e-3),
                              mr.priors.L2(1e-4)])

Names and arguments follow bartorch's, and a weight means the same; the
classes note where results differ, and src/tests/test_against_bartorch.py
compares them where bartorch is installed.  A weight may be a scalar tensor
that requires a gradient, and every proximal step is differentiable.  Any
object with ``prox(v, step)`` and ``transform(shape)`` can be used, so a prior
of one's own is a small class.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable, Sequence

import torch
import torch.autograd.forward_ad as fwAD

from . import _native, _steps, _stream
from ._autograd import LINEAR, Linearized, plain, recorded, tracked
from ._denoiser import Denoiser
from ._dictionary import Dictionary, Projected
from ._equation import Unreadable
from ._field import Strained
from ._infimal import Pair
from ._linop import Gradient, LinearOperator
from ._priors import (
    LOWER,
    SOFTEN,
    TURN,
    BlockStep,
    _block_steps_table,
    _BlockListStep,
    _blockwise,
    _fits,
    _in_place,
    _joint,
    _low_rank_room,
    _low_rank_table,
    _LowRankStep,
    _shrink_in_place,
    block_threshold,
    cosines,
    low_rank_threshold,
    mirrored,
    singular_values,
)
from ._runtime import block_steps_library
from ._similar import Search, Shrunk
from ._smooth import proximal
from ._solvers import soft_threshold
from ._wavelet import AnyWavelet

__all__ = [
    "Prior",
    "L1",
    "L2",
    "Wavelet",
    "TotalVariation",
    "TotalGeneralizedVariation",
    "LocallyLowRank",
    "LocallySparse",
    "Blockwise",
    "SimilarPatches",
    "NonNegative",
    "RealAbove",
    "InDictionary",
    "Successive",
    "Average",
    "Parts",
    "ImplicitPrior",
    "SmoothPrior",
]


def _axes(axes: int | Sequence[int] | None) -> tuple[int, ...]:
    return () if axes is None else (axes,) if isinstance(axes, int) else tuple(axes)


def _scales(scales, axes) -> tuple[float, ...] | None:
    if scales is None:
        return None
    scales = tuple(float(s) for s in scales)
    if len(scales) != len(axes) or min(scales, default=1.0) <= 0:
        raise ValueError(f"scales: a positive number for each of the axes {axes}")
    return scales


def _rescaled(prior, s: float):
    """The same prior of finite differences that are ``s`` times as large."""
    other = copy.copy(prior)
    other.__dict__.pop("_gradient", None)
    other.scales = tuple(s * c for c in prior.scales or (1.0,) * len(prior.axes))
    other.weight = prior.weight / s
    return other


def _weight(w: float | torch.Tensor) -> float | torch.Tensor:
    """A weight: a number, or a real scalar tensor to be differentiated in."""
    return w if isinstance(w, torch.Tensor) else float(w)


def _where(w: torch.Tensor | None) -> torch.Tensor | None:
    """Factors of a weight as the kernels read them: those that are true or false in
    16 bits, others as they are given."""
    if w is None:
        return None
    if w.requires_grad:
        raise ValueError("where: there is no gradient by these factors, only by weight")
    if w.is_complex():
        raise TypeError("where: factors are real numbers from 0 to 1")
    if w.dtype not in (torch.float32, torch.bfloat16):
        w = w.to(torch.bfloat16 if w.dtype == torch.bool else torch.float32)
    low, high = (float(v) for v in w.aminmax())
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError(f"where: factors from 0 to 1, not from {low:g} to {high:g}")
    return w


def _version(t: torch.Tensor | None) -> int:
    """How often ``t`` was written into."""
    return 0 if t is None or t.is_inference() else t._version


class _Placed:
    """A soft threshold that may be a part of its weight, ``where``, in each place."""

    #: The factors as they were given and as they are read, and how often either was
    #: written into by then.
    _places: tuple = (None, None, 0, 0)

    @property
    def where(self) -> torch.Tensor | None:
        given, read, *then = self._places
        if read is not None and [_version(given), _version(read)] != then:
            for made in ("_written", "_there", "_average"):
                self.__dict__.pop(made, None)
            self._place(read if _version(read) != then[1] else given)
        return self._places[1]

    @where.setter
    def where(self, read: torch.Tensor | None) -> None:
        self._places = read, read, _version(read), _version(read)

    def _place(self, given: torch.Tensor | None) -> None:
        read = _where(given)
        self._places = given, read, _version(given), _version(read)

    def _factors(self, shape, joint) -> torch.Tensor:
        """See ``_native.factors``; kept for the next step."""
        where = self.where  # first: it lets go of what was written since
        made = self.__dict__.setdefault("_written", {})
        if shape not in made:
            made.clear()
            made[shape] = _native.factors(where, shape, joint)
        return made[shape]

    def _on_device(self, device: torch.device):
        """This prior with its factors on ``device``."""
        if self.where is None or self.where.device == device:
            return self
        kept = self.__dict__.get("_there")
        if kept is None or kept.where.device != device:
            kept = copy.copy(self)
            kept.__dict__.pop("_written", None)
            kept.where = self.where.to(device)
            self._there = kept
        return kept

    def _mean(self) -> float:
        """How large the factors are on average, for ADMM's choice of ``rho``."""
        if self.where is None:
            return 1.0
        if "_average" not in self.__dict__:
            self._average = float(self.where.mean(dtype=torch.float32))
        return self._average

    def _placed(self, size: torch.Tensor, joint) -> torch.Tensor:
        """The magnitudes ``size``, without their joint axes, times the factors."""
        if self.where is None:
            return size
        rank = size.dim() + len(joint)
        w = self.where.reshape((1,) * (rank - self.where.dim()) + self.where.shape)
        return size * w.squeeze(joint).to(size.device, size.dtype)


def _magnitude(x: torch.Tensor, joint_axes: tuple[int, ...]) -> torch.Tensor:
    if joint_axes:
        return torch.linalg.vector_norm(x, dim=joint_axes)
    return x.abs()


def _applied(prior, v: torch.Tensor, step) -> torch.Tensor | None:
    """The proximal step of ``prior`` in the memory of ``v``, by the kernels that a
    solve runs; None where a derivative is recorded or there are none."""
    from . import _loops

    weight = getattr(prior, "prior", prior).weight
    if tracked(v) or recorded(step, weight) or v.dtype != torch.complex64:
        return None
    return _loops.applied(prior, v.resolve_conj().contiguous(), step)


class Prior:
    """``g(G x)``.  Subclasses give ``prox`` and, unless ``G`` is the
    identity, ``transform``."""

    _symmetric = True  # the derivative of ``prox``, as that of a convex function

    def _self_adjoint(self, shape: Sequence[int]) -> bool:
        """The same for an image of ``shape``."""
        return self._symmetric

    def transform(self, shape: Sequence[int]) -> LinearOperator | None:
        """``G`` for an image of ``shape``; None for the identity."""
        return None

    def prox(self, v: torch.Tensor, step: float) -> torch.Tensor:
        """``argmin_z g(z) + ||z - v||^2 / (2 step)``.  May overwrite ``v``
        and return it."""
        raise NotImplementedError

    def _only_reads(self) -> bool:
        """Whether ``prox``, called now, leaves ``v`` as it is: then nobody has to copy
        it who needs it again."""
        return False

    #: The attributes that name axes of the image, for ``moved``; None where
    #: another order of the axes is not the same prior, or is not known to be.
    _named: tuple[str, ...] | None = None

    def moved(self, order: Sequence[int]) -> Prior | None:
        """This prior on an image whose axis ``i`` is axis ``order[i]`` of the
        one it was made for; None where it cannot say.  A solver may keep its
        arrays in another order than the caller's (``_layout.py``)."""
        if self._named is None:
            return None
        rank = len(order)
        other = copy.copy(self)
        for name in self._named:
            axes = getattr(self, name)
            if axes is not None:
                to = tuple(order.index(a % rank) for a in axes)
                setattr(other, name, to)
        # What was made for the shape it had; a generator stays the same one.
        other.__dict__.pop("_gradient", None)
        if "_transforms" in other.__dict__:
            other._transforms = {}
        return other

    def _strength(self, shape: Sequence[int]) -> float | None:
        """The threshold of ``prox(v, 1)`` for an image of ``shape``, over the size
        that what is compared with it has where every entry of the image is one: for
        ADMM's choice of ``rho``.  None where there is no such number."""
        return None

    def _looks_along(self, shape) -> tuple[int, ...]:
        """The axes of an image with ``_strength`` that belong together."""
        axes = getattr(self, "axes", None)
        if axes is None or getattr(self, "joint_axes", ()) is None:
            return tuple(range(len(shape)))
        return tuple(sorted({a % len(shape) for a in (*axes, *self.joint_axes)}))

    def _thresholds(self, shape, axes) -> float:
        """The same, where entries along ``axes`` are shrunk together."""
        together = math.prod(shape[a] for a in axes)
        return float(self.weight) / together**0.5

    def _draws(self) -> bool:
        """Whether each proximal step moves its blocks or its transform at random."""
        moves = getattr(self, "randshift", False)
        return moves and not getattr(self, "overlapping", False)

    def _over(self, change: Callable[[Prior], Prior]) -> Prior:
        """This prior with ``change`` made to each of those that it is made of."""
        return self

    def _counted(self) -> Prior:
        """The prior of one run of a solver: a network in it counts the steps."""
        return self._over(lambda p: p._counted() if hasattr(p, "_counted") else p)

    def _like(self, change: Callable[[Prior], Prior]) -> Prior:
        """This prior for a derivative, with ``change`` made to each one in it that
        draws shifts, and a network at its last level."""
        if hasattr(self, "randshift"):
            return change(self) if self._draws() else self
        return self._over(lambda p: p._like(change) if hasattr(p, "_like") else p)

    def _steady(self) -> Prior:
        """This prior without random shifts, whose steps are the same every time."""

        def still(p):
            other = copy.copy(p)
            other.randshift = False
            return other

        return self._like(still)

    def _drawing(self) -> Prior:
        """This prior with random shifts of its own, so that whoever uses it leaves
        those of this one as they are."""

        def apart(p):
            other = copy.copy(p)
            other._generator = torch.Generator()
            other._generator.set_state(p._generator.get_state())
            return other

        return self._like(apart)

    def _near(self, x: torch.Tensor) -> Prior:
        """This prior near ``x``: with what it takes from its argument, such as a
        norm, taken from ``x``, for solvers that give ``prox`` other things than
        images."""
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The value ``g(G x)``, as a real scalar tensor."""
        raise NotImplementedError

    def _cost(self, x: torch.Tensor) -> torch.Tensor | float:
        """The value without the constraints, for a search between points that keep
        them, where rounding may cross one."""
        return self(x)

    def __repr__(self) -> str:
        shown = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        inside = ", ".join(f"{k}={v}" for k, v in shown.items() if v != ())
        return f"{type(self).__name__}({inside})"


class L1(_Placed, Prior):
    """``weight * ||x||_1``.  Entries along ``joint_axes`` are kept or
    shrunk together, as one 2-norm.  ``where``: factors of the weight from 0 to 1, or
    true and false, that broadcast with the image."""

    _named = ("joint_axes",)

    def __init__(
        self,
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] = (),
        *,
        where: torch.Tensor | None = None,
    ) -> None:
        self.weight = _weight(weight)
        self.joint_axes = _axes(joint_axes)
        self._place(where)

    def moved(self, order):
        return super().moved(order) if self.where is None else None

    def prox(self, v, step):
        return soft_threshold(v, self.weight * step, self.joint_axes, self.where)

    def _strength(self, shape):
        return self._mean() * self._thresholds(shape, self.joint_axes)

    def __call__(self, x):
        joint = tuple(a % x.dim() for a in self.joint_axes)
        return self.weight * self._placed(_magnitude(x, joint), joint).sum()


class L2(Prior):
    """``weight / 2 * ||x||^2`` (Tikhonov)."""

    _named = ()

    def __init__(self, weight: float | torch.Tensor) -> None:
        self.weight = _weight(weight)

    def prox(self, v, step):
        scale = 1.0 / (1.0 + self.weight * step)
        return v * scale if recorded(v, self.weight, step) else v.mul_(scale)

    def __call__(self, x):
        return 0.5 * self.weight * torch.linalg.vector_norm(x) ** 2


class Wavelet(Prior):
    """``weight * ||W x||_1`` with ``W`` a wavelet transform over ``axes``, of
    any size: BART's, edges included.

    ``W`` is inside the proximal step (transform, shrink, transform back), so
    the prior works with ``fista`` as well as ``admm``.

    Parameters
    ----------
    axes, weight, joint_axes
        ``joint_axes``: coefficients along them are shrunk together.
    family : ``"dau2"`` (default), ``"haar"``, ``"cdf44"``, ``"db4"``
    levels : int, optional
        By default BART's rule: an axis is split again as long as the band to
        split has 16 entries or more along it.
    randshift : bool
        Shift the image by a random offset before each transform and back
        after it (cycle spinning), which avoids blocky artefacts.
    edges : ``"mirror"``, as BART, or ``"periodic"``
        With ``"mirror"`` there are a few more coefficients than entries of the
        image, so near the edges the step is not exactly the proximal step of
        the prior's value, and ``fista`` and ``admm`` may differ slightly: by
        0.6 % for an image of 16 x 16.  ``"periodic"`` is exact for ``"haar"``,
        ``"dau2"`` and ``"db4"``, and joins opposite edges; sizes must be even.
    """

    _named = ("axes", "joint_axes")

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] = (),
        *,
        family: str = "dau2",
        levels: int | None = None,
        randshift: bool = True,
        seed: int = 0,
        edges: str = "mirror",
    ) -> None:
        self.axes = _axes(axes)
        self.weight = _weight(weight)
        self.joint_axes = _axes(joint_axes)
        self.edges = edges
        # Of the derivative of the step.
        self._symmetric = edges == "periodic" and family != "cdf44"
        self.family, self.levels, self.randshift = family, levels, bool(randshift)
        self._generator = torch.Generator().manual_seed(seed)
        self._transforms: dict[tuple[int, ...], LinearOperator] = {}

    def wavelet(self, shape: Sequence[int]) -> LinearOperator:
        """The transform ``W`` for an image of ``shape``."""
        shape = tuple(shape)
        if shape not in self._transforms:
            self._transforms[shape] = AnyWavelet(
                shape, self.axes, self.levels, self.family, edges=self.edges
            )
        return self._transforms[shape]

    def _shifts(self, W) -> list[int]:
        """The next random shift of the image, along each of ``axes``."""
        n = (len(self.axes),)
        return torch.randint(0, 2**W.levels, n, generator=self._generator).tolist()

    def prox(self, v, step):
        made = _applied(self, v, step)
        if made is not None:
            return made
        W = self.wavelet(v.shape)
        shifts = None
        if self.randshift:
            shifts = self._shifts(W)
            v = torch.roll(v, shifts, self.axes)
        c = soft_threshold(W(v), self.weight * step, self.joint_axes)
        del v
        out = W.inverse(c)
        if shifts is not None:
            out = torch.roll(out, [-s for s in shifts], self.axes)
        return out

    def _strengths(self, shape):
        """The threshold of ``prox(v, 1)``."""
        return self.weight

    def _strength(self, shape):
        return self._thresholds(shape, self.joint_axes)

    def __call__(self, x):
        c = self.wavelet(x.shape)(x)
        return self.weight * _magnitude(c, self.joint_axes).sum()


class TotalVariation(_Placed, Prior):
    """``weight * sum_r ||(grad x)_r||_2``: isotropic total variation over
    ``axes``.  Its transform is ``Gradient``, so it needs ``admm``.

    Differences along ``joint_axes`` of the image (contrasts, say) are shrunk
    together.  ``isotropic=False`` shrinks each direction on its own.

    ``scales`` multiplies the differences along each of ``axes``, as BART's
    ``--tvscales``: a large one for time makes changes in time dear.

    ``where`` keeps edges that are known: factors of the weight from 0 to 1, or true
    and false, one for each voxel, or with ``isotropic=False`` one for each direction
    too, ``(len(axes), *image)``.  ``mr.tools.smooth_where`` takes them from an
    anatomical image.
    """

    _named = ("axes", "joint_axes")

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] = (),
        *,
        isotropic: bool = True,
        scales: Sequence[float] | None = None,
        where: torch.Tensor | None = None,
    ) -> None:
        self.axes = _axes(axes)
        self._place(where)
        self.scales = _scales(scales, self.axes)
        self.weight = _weight(weight)
        self.joint_axes = _axes(joint_axes)
        self.isotropic = bool(isotropic)

    def transform(self, shape):
        # Kept, with its plans, for the next solve.
        made = self.__dict__.get("_gradient")
        if made is None or made.ishape != tuple(shape):
            made = self._gradient = Gradient(shape, self.axes, self.scales)
        return made

    def _joint(self, ndim: int) -> tuple[int, ...]:
        # The differences are stacked on a new axis in front of the image's.
        joint = tuple(1 + a % (ndim - 1) for a in self.joint_axes)
        return (0, *joint) if self.isotropic else joint

    _rescaled = _rescaled

    def prox(self, v, step):
        joint = self._joint(v.dim())
        return soft_threshold(v, self.weight * step, joint, self.where)

    def moved(self, order):
        return super().moved(order) if self.where is None else None

    def _strength(self, shape):
        return self._mean() * self._thresholds(shape, self.joint_axes)

    def __call__(self, x):
        d = self.transform(x.shape)(x)
        joint = self._joint(d.dim())
        return self.weight * self._placed(_magnitude(d, joint), joint).sum()


class TotalGeneralizedVariation(Prior):
    """``min_v weight sum_r (a1 ||(grad x + v)_r||_2 + a0 ||(E v)_r||_2)`` over
    ``axes``: total generalized variation of second order, as in BART
    (``tgv_reg`` in ``src/iter/tgv.c``) and bartorch.  A slope of the image goes
    into the field ``v`` and costs nothing, so that smooth shading stays smooth
    where total variation makes steps of it.  ``E v`` are the symmetrized
    differences of ``v``, and ``alpha`` is ``(a1, a0)``.

    For ``admm``, which solves for the field beside the image, holding it
    once.  Entries along ``joint_axes`` are shrunk together.  ``scales``
    multiplies the differences along each of ``axes``, those of the image and those
    of the field, as BART's ``--tvscales``.

    Knoll et al., Magn Reson Med 2010; 65:480-491.
    """

    _named = ("axes", "joint_axes")

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] = (),
        *,
        alpha: tuple[float, float] = (1.0, 3.0**0.5),
        scales: Sequence[float] | None = None,
    ) -> None:
        self.axes = _axes(axes)
        self.scales = _scales(scales, self.axes)
        self.weight = _weight(weight)
        self.joint_axes = _axes(joint_axes)
        self.alpha = tuple(float(a) for a in alpha)
        if len(self.alpha) != 2 or min(self.alpha) <= 0:
            raise ValueError("alpha: two positive numbers")

    def transform(self, shape):
        made = self.__dict__.get("_gradient")
        if made is None or made.ishape != tuple(shape):
            made = self._gradient = Strained(shape, self.axes, self.scales)
        return made

    def _parts(self, shape: Sequence[int]) -> Parts:
        """The steps on the two parts of a split of ``shape``."""
        joint = (0, *(1 + a % (len(shape) - 1) for a in self.joint_axes))
        first = len(self.axes)
        sizes = first, shape[0] - first
        steps = (L1(self.weight * a, joint) for a in self.alpha)
        return Parts(*zip(sizes, steps, strict=True))

    _rescaled = _rescaled

    def prox(self, v, step):
        return self._parts(v.shape).prox(v, step)

    def _strength(self, shape):
        return self._thresholds(shape, self.joint_axes)

    def __call__(self, x, field):
        """The value for one field, which is at least that of the prior."""
        G = self.transform(x.shape)
        w = G.add(field, G(x))
        return self._parts(w.shape)(w)


class InfimalConvolution(Prior):
    """``min_z first(x - z) + second(z)``: the image is taken for a sum of two, each
    with a prior of its own.

    With ``TotalVariation`` or ``TotalGeneralizedVariation`` over time and space for
    both, and other ``scales``, a dynamic series is split into a part that hardly
    changes in time, with fine detail, and one that is smooth in space and free to
    move: BART's ``ictv_reg`` and ``ictgv_reg`` (src/iter/tgv.c), its ``--tvscales``
    and ``--tvscales2``, with the weights of the two priors for its ``gamma``::

        P = mr.priors
        prior = P.InfimalConvolution(
            P.TotalVariation((0, 2, 3), 0.01, scales=(5, 1, 1)),
            P.TotalVariation((0, 2, 3), 0.02, scales=(0.5, 1, 1)),
        )
        image = mr.admm(A.N, A.H(y), prior)

    With the same scales in both it is the prior of smaller weight alone.  Either
    may also be a prior without a transform, such as ``L1`` or ``LocallyLowRank``.

    For ``admm`` and ``ADMMBlock``, where the second image is no unknown of the
    linear solves: it follows from the first by a Fourier transform, and they have
    one there and one back a step for it.

    Holler and Kunisch, SIAM J Imaging Sci 2014; 7:2258-2300.  Schloegl et al., Magn
    Reson Med 2017; 78:142-155.
    """

    def __init__(self, first: Prior, second: Prior) -> None:
        self.convolved = first, second

    def moved(self, order):
        both = [p.moved(order) for p in self.convolved]
        return None if any(p is None for p in both) else InfimalConvolution(*both)

    def transform(self, shape):
        G = [p.transform(shape) for p in self.convolved]
        made = self.__dict__.get("_pair")
        new = made is None or made.N.ishape != tuple(shape)
        if new or any(a is not b for a, b in zip(made.parts, G, strict=True)):
            made = self._pair = Pair(shape, *G)
        return made

    def prox(self, v, step):
        raise TypeError("an infimal convolution has no proximal step: use mr.admm")

    def _strength(self, shape):
        both = [p._strength(shape) for p in self.convolved]
        return math.prod(both) ** 0.5 if all(both) else None

    def _looks_along(self, shape):
        return self.convolved[0]._looks_along(shape)

    def __call__(self, x, second):
        """The value for one second image, which is at least that of the prior."""
        a, b = self.convolved
        return a(x - second) + b(second)


class _OnBlocks(Prior):
    """What priors on the blocks of an image share: the grid of blocks, its random
    shift, the mean over every grid, and blocks that do not divide the image.

    A subclass says what is done to a block: ``_grid`` (the sides, and the
    threshold), ``_compiled`` (in C++, without a gradient), ``_derivable`` (with one)
    and ``_in_pytorch`` (one grid that divides the image, in PyTorch)."""

    _named = ("axes", "joint_axes")
    window: int | None = None

    def _on_blocks(self, axes, weight, block, randshift, overlapping, seed) -> None:
        self.axes = _axes(axes)
        self.weight = _weight(weight)
        one = isinstance(block, int)
        self.block = (block,) * len(self.axes) if one else tuple(map(int, block))
        if len(self.block) != len(self.axes):
            raise ValueError(f"{len(self.block)} sides of a block of {self.axes}")
        self.randshift, self.overlapping = bool(randshift), bool(overlapping)
        self._generator = torch.Generator().manual_seed(seed)

    def _cut(self, shape: Sequence[int]) -> tuple[list[int], list[int], list[int]]:
        """The block's size along each of ``axes``, the steps from one to the next,
        and the sizes the axes are extended to."""
        rank = len(shape)
        axes = [a % rank for a in self.axes]
        block = [min(b, shape[a]) for a, b in zip(axes, self.block, strict=True)]
        steps = [min(self.window or b, b) for b in block]
        sizes = [-(-shape[a] // s) * s for a, s in zip(axes, steps, strict=True)]
        return block, steps, sizes

    def _strengths(self, shape):
        """The threshold of ``prox(v, 1)``."""
        return self._grid(shape)[2]

    def _self_adjoint(self, shape):
        """Not where a block only gives the middle of what it reads, or reads the
        image's first entries again to be full."""
        whole = [shape[a] for a in self.axes] == self._grid(shape)[1]
        return self.overlapping or (self.window is None and whole)

    def _shifts(self, block: Sequence[int], shape: Sequence[int]) -> list[int]:
        """The next random shift of the grid of blocks, along each of ``axes``."""
        return [int(torch.randint(0, b, (), generator=self._generator)) for b in block]

    def _extended(self, x: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
        for a, size in zip(self.axes, sizes, strict=True):
            if size > x.shape[a]:
                x = torch.cat([x, x.narrow(a, 0, size - x.shape[a])], dim=a)
        return x

    def _grids(self, x: torch.Tensor, block: Sequence[int]):
        """For overlapping blocks: the image with its first entries once more behind
        its last, and for every place of the grid the part of that which it covers.
        Each block of the image, those over an edge too, is in one of them.  An axis
        that a block spans has one place."""
        sides = list(zip(self.axes, block, strict=True))
        places = [b if b < x.shape[a] else 1 for a, b in sides]
        sizes = [x.shape[a] + n - 1 for (a, _), n in zip(sides, places, strict=True)]
        parts = []
        for shift in itertools.product(*map(range, places)):
            part = [slice(None)] * x.dim()
            for a, b, s in zip(self.axes, block, shift, strict=True):
                part[a] = slice(s, s + (x.shape[a] - s + b - 1) // b * b)
            parts.append(tuple(part))
        return self._extended(x, sizes), parts

    def _folded(self, x: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        """What was found for entries beyond the image, added to them."""
        for a in self.axes:
            n = shape[a]
            head, again, rest = x.split((x.shape[a] - n, 2 * n - x.shape[a], x.shape[a] - n), a)  # fmt: skip # noqa: E501
            x = torch.cat([head + rest, again], a)
        return x

    def _mean(self, v, t, block) -> torch.Tensor:
        """Overlapping blocks, one grid after another."""
        wide, parts = self._grids(v, block)
        out = torch.zeros_like(wide)
        for part in parts:
            if wide[part].numel():
                out[part] = out[part] + self._in_pytorch(wide[part], t, block)
        return self._folded(out, v.shape) / len(parts)

    def prox(self, v, step):
        block, sizes, weight = self._grid(v.shape)
        shifts, t = None, weight * step
        if self.randshift and not self.overlapping:
            shifts = self._shifts(block, v.shape)
        return self._blockwise(v, t, block, sizes, shifts)

    def _blockwise(self, v, t, block, sizes, shifts):
        """The step for blocks from ``_grid`` that were moved by ``shifts``; ``v`` may
        be some of them (``_across.py``)."""
        shape = v.shape
        out = self._compiled(v, t, block, shifts)
        if out is None and self.overlapping:
            return self._mean(v, t, block)
        if out is None and sizes != [shape[a] for a in self.axes]:
            v = self._extended(v, sizes)
            out = self._compiled(v, t, block, shifts)
        if out is None:
            if shifts is not None:
                v = torch.roll(v, shifts, self.axes)
            out, middle = self._apart(v, block)
            out = middle(self._in_pytorch(out, t, block))
            if shifts is not None:
                out = torch.roll(out, [-s for s in shifts], self.axes)
        if out.shape != shape:
            for a in self.axes:
                out = out.narrow(a, 0, shape[a])
            out = out.contiguous()
        return out

    def _recorded(self, v, t, block, shifts) -> torch.Tensor | None:
        """The compiled step with its derivative, where only that for a backward
        pass is asked for."""
        given = [a for a in (v, t) if isinstance(a, torch.Tensor)]
        if not torch.is_grad_enabled() or not any(a.requires_grad for a in given):
            return None
        if LINEAR.get():
            return None
        if any(fwAD.unpack_dual(a).tangent is not None for a in given):
            return None
        return self._derivable(v, t, block, shifts and [-s for s in shifts])

    def _apart(self, x: torch.Tensor, block: Sequence[int]):
        """The blocks side by side, and the function that takes the result from them."""
        return x, lambda out: out

    def __call__(self, x):
        block, sizes, weight = self._grid(x.shape)
        if self.overlapping:
            wide, parts = self._grids(x, block)
            values = sum(self._value(wide[p], block) for p in parts if wide[p].numel())
            return weight * values / len(parts)
        x = self._extended(x, sizes)
        apart = self._apart(x, block)[0]
        return weight * self._value(apart, block) * (x.numel() / apart.numel())


class LocallyLowRank(_OnBlocks):
    """``weight`` times the sum of the singular values of every image block,
    as in BART (``src/lowrank/lrthresh.c``).

    A block spans ``block`` entries along each of ``axes``; with
    ``joint_axes`` (echoes, frames, coefficients) it is a matrix of those by
    the block's voxels.  They default to every axis not in ``axes``; axes in
    neither are treated independently.  ``randshift`` moves the grid of
    blocks at random at each application.  On an axis that ``block`` does not
    divide, the last block goes on at the image's beginning, as in BART, and one
    shorter than ``block`` is covered by one block.

    ``block`` may differ from axis to axis, as voxels do: ``(4, 8, 8)``.

    With ``window``, blocks stand that many entries apart and each only gives
    the ``window`` entries in its middle, as in riesling (``llr.cpp``, 5 and 3
    there): softer block edges for ``(block / window) ** len(axes)`` times the
    work.  Unlike the other forms it is not the proximal step of a function.

    ``overlapping`` takes the mean over every place the grid can have instead:
    no block edges, and no randomness.  The compiled step sums over all blocks
    of a voxel at once, at the price of a small eigenvalue problem a voxel.
    Blocks continue at the opposite edge of the image, so that every voxel is
    in as many blocks.  BART's do not, and its images fade towards the edges;
    elsewhere the two are equal.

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
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] | None = None,
        *,
        block: int | Sequence[int] = 8,
        randshift: bool = True,
        overlapping: bool = False,
        window: int | None = None,
        scaled: bool = True,
        seed: int = 0,
    ) -> None:
        self._on_blocks(axes, weight, block, randshift, overlapping, seed)
        self.joint_axes = None if joint_axes is None else _axes(joint_axes)
        if window is not None and (overlapping or window < 1):
            raise ValueError("window: 1 or more, and not with overlapping=True")
        self.window, self.scaled = window, bool(scaled)

    def _grid(self, shape: Sequence[int]) -> tuple[list[int], list[int], float]:
        """The block's size along each of ``axes``, the sizes the axes are
        extended to, and the weight for blocks of that size."""
        block, steps, sizes = self._cut(shape)
        if not self.scaled:
            return block, sizes, self.weight
        rank = len(shape)
        axes = [a % rank for a in self.axes]
        if self.joint_axes is None:
            joint = [a for a in range(rank) if a not in axes]
        else:
            joint = [a % rank for a in self.joint_axes]
        m, n = math.prod(shape[a] for a in joint), math.prod(block)
        rest = [d for a, d in enumerate(shape) if a not in axes and a not in joint]
        count = math.prod(rest) * math.prod(sizes) // math.prod(steps)
        if self.overlapping and count > 1:  # BART's: those over no edge
            places = [s - b + 1 for s, b in zip(sizes, block, strict=True)]
            count = math.prod(rest) * math.prod(places)
        width = m**0.5 + n**0.5 + math.log(max(count * min(m, n), 1)) ** 0.5
        return block, sizes, self.weight * width

    def _derived(self, shape, device) -> tuple[int, ...] | None:
        """The shape of the array that the compiled derivative works in, or None
        where there is none."""
        block = self._grid(shape)[0]
        how = shape, device.type, block, self.axes, self.joint_axes
        table = _low_rank_table(*how, window=self._window())
        if not _LowRankStep.covers(device.type, table, self._window()):
            return None
        if self._window() is None:
            return ()
        return (_low_rank_room(device.type, table, True),)

    def _strength(self, shape):
        block, _, weight = self._grid(shape)
        if self.joint_axes is None:
            axes = [a % len(shape) for a in self.axes]
            joint = [a for a in range(len(shape)) if a not in axes]
        else:
            joint = self.joint_axes
        entries = math.prod(block) * math.prod(shape[a] for a in joint)
        # The first singular value of a block is far above the others: with twice the
        # ``rho`` that entries get, a quarter fewer products (docs/design/solvers.md).
        return 2**0.5 * float(weight) / entries**0.5

    def _window(self) -> int | None:
        """As the compiled shrinkage takes it: 0 for overlapping blocks."""
        return 0 if self.overlapping else self.window

    def _table(self, shape: Sequence[int], kind: str):
        """The compiled shrinkage's description of an image, or None."""
        axes, block = self.axes, self._grid(shape)[0]
        return _low_rank_table(
            *(shape, kind, block, axes, self.joint_axes), window=self._window()
        )

    def _compiled(self, v, t, block, shifts) -> torch.Tensor | None:
        """The step in the storage of ``v``, or where a gradient is asked for, in new
        memory with its derivative; None where the compiled module does not apply."""
        if t > 0 and not recorded(v, t):
            back = shifts and [-s for s in shifts]
            at = (block, self.axes, self.joint_axes, back, self._window())
            return v if _shrink_in_place(v, t, *at) else None
        return self._recorded(v, t, block, shifts) if t > 0 else None

    def _derivable(self, v, t, block, shifts) -> torch.Tensor | None:
        """The compiled step with its derivative, or None."""
        table = _low_rank_table(
            *(v.shape, v.device.type, block, self.axes, self.joint_axes),
            *(None, shifts, self._window()),
        )
        if not _LowRankStep.applies(v, table, self._window()):
            return None
        return _LowRankStep.apply(v, t, table, self._window())

    def _in_pytorch(self, x, t, block) -> torch.Tensor:
        return low_rank_threshold(x, t, block, self.axes, self.joint_axes)

    def _apart(self, x: torch.Tensor, block: Sequence[int]):
        """The blocks around every window side by side, and the function that
        takes their middles."""
        if self.window is None:
            return x, lambda out: out
        middles = []
        for a, b in zip(self.axes, block, strict=True):
            w = min(self.window, b)
            first = torch.arange(0, x.shape[a], w, device=x.device) - (b - w) // 2
            entries = first[:, None] + torch.arange(b, device=x.device)
            x = x.index_select(a, entries.flatten() % x.shape[a])
            middles.append((a, b, w))

        def middle(out: torch.Tensor) -> torch.Tensor:
            for a, b, w in middles:
                at = torch.arange(out.shape[a], device=out.device)
                i = at % b - (b - w) // 2
                out = out.index_select(a, at[(i >= 0) & (i < w)])
            return out

        return x, middle

    def _value(self, x, block):
        return singular_values(x, block, self.axes, self.joint_axes).sum()


class _Listed(_OnBlocks):
    """A prior whose step is a list of steps on every block, ``_steps(shape)``, or None
    where there is no such list."""

    def _shifts(self, block, shape):
        drawn = super()._shifts(block, shape)
        sides = zip(self.axes, block, drawn, strict=True)
        return [s if b < shape[a] else 0 for a, b, s in sides]

    def _window(self) -> int | None:
        return 0 if self.overlapping else None

    def _table(self, shape, kind, strides=None, shifts=None):
        """The compiled step's description of an image, or None."""
        steps = self._steps(shape)
        if steps is None:
            return None
        how = shape, kind, self._grid(shape)[0], self.axes, self.joint_axes, steps
        return _block_steps_table(*how, strides, shifts, self.overlapping)

    def _room(self, shape) -> int | None:
        """The numbers that the compiled step works in."""
        return math.prod(shape) if self.overlapping else None

    def _derived(self, shape, device):
        table = self._table(shape, device.type)
        if table is None or not _BlockListStep.covers(device.type, len(shape), table):
            return None
        return (self._room(shape),) if self.overlapping else ()

    def _compiled(self, v, t, block, shifts):
        if t <= 0:
            return None
        if recorded(v, t):
            return self._recorded(v, t, block, shifts)
        kind, back = v.device.type, shifts and [-s for s in shifts]
        if not _fits(v, self._window()):
            return None
        table = self._table(v.shape, kind, v.stride(), back)
        if table is None:
            return None
        lib = block_steps_library(kind)
        _in_place("block_steps", lib, v, table, float(t), self._room(v.shape))
        return v

    def _derivable(self, v, t, block, shifts):
        if v.dtype != torch.complex64:
            return None
        table = self._table(v.shape, v.device.type, None, shifts)
        if table is None or not _BlockListStep.covers(v.device.type, v.dim(), table):
            return None
        return _BlockListStep.apply(v, t, table, self._room(v.shape))


class LocallySparse(_Listed):
    """``weight * ||T x_b||_1`` summed over image blocks ``b``, with ``T`` an
    orthonormal transform of a block: the discrete cosine transform, or a matrix of
    one's own.

    A block spans ``block`` entries along each of ``axes`` and is transformed along all
    of them.  Coefficients along ``joint_axes`` (coils, echoes) are shrunk together.
    ``randshift`` moves the grid of blocks at random at each application, and
    ``overlapping`` takes the mean over every place it can have, one after the other:
    64 times the work for blocks of 8 x 8.  Along an axis that a block spans, echoes
    say, the grid stays where it is.

    Beside ``LocallyLowRank((-2, -1), w, 0)`` across coils, with ``joint_axes=0``, it
    is CLEAR with its sparsity penalty (Trzasko and Manduca, ISMRM 2012, abstract 517).
    With echoes among the axes, ``LocallySparse((0, -2, -1), w, block=(necho, 8, 8))``,
    it stands in for the locally-low-rank prior where these change smoothly.

    Parameters
    ----------
    basis : ``"dct"`` (default), or orthonormal real matrices, one for each of ``axes``
        A row for each coefficient, ``block`` by ``block`` entries.  A Haar wavelet in
        blocks of 8 is that of the whole image with three levels:
        ``Wavelet(axes, weight, family="haar", levels=3)`` does it.

    On an axis that ``block`` does not divide, the last block goes on at the image's
    beginning, as in ``LocallyLowRank``.
    """

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] = (),
        *,
        block: int | Sequence[int] = 8,
        basis: str | Sequence[torch.Tensor] = "dct",
        randshift: bool = True,
        overlapping: bool = False,
        seed: int = 0,
    ) -> None:
        self._on_blocks(axes, weight, block, randshift, overlapping, seed)
        self.joint_axes = _axes(joint_axes)
        self.basis = basis
        if isinstance(basis, str):
            if basis != "dct":
                raise ValueError(f"basis {basis!r}: 'dct', or matrices")
            return
        self.basis = tuple(m.detach().to("cpu", torch.float64) for m in basis)
        if [m.shape for m in self.basis] != [(b, b) for b in self.block]:
            raise ValueError(f"basis: a matrix for each side of {self.block}")
        for m in self.basis:
            if not torch.allclose(m @ m.T, torch.eye(len(m), dtype=m.dtype), atol=1e-5):
                raise ValueError("basis: the matrices have to be orthonormal")

    def _matrices(self, block: Sequence[int]) -> list[torch.Tensor]:
        if self.basis == "dct":
            return [cosines(b) for b in block]
        if list(block) != [len(m) for m in self.basis]:
            raise ValueError(f"the image is smaller than a block of {self.block}")
        return list(self.basis)

    def _grid(self, shape):
        block, _, sizes = self._cut(shape)
        return block, sizes, self.weight

    def _strength(self, shape):
        return self._thresholds(shape, self.joint_axes)

    def _steps(self, shape):
        block = self._grid(shape)[0]
        turns = [BlockStep(TURN, d, m) for d, m in enumerate(self._matrices(block))]
        back = [s._replace(back=True) for s in turns]
        return [*turns, BlockStep(SOFTEN, together=True), *back]

    def _in_pytorch(self, x, t, block):
        how = block, self.axes, self.joint_axes, self._matrices(block)
        return block_threshold(x, t, *how, soft_threshold)

    def _value(self, x, block):
        size = []

        def seen(c, _, joint):
            size.append(_magnitude(c, joint).sum())
            return c

        block_threshold(x, 0.0, block, self.axes, self.joint_axes, self._matrices(block), seen)  # fmt: skip # noqa: E501
        return size[0]


class BlockSteps(_Listed):
    """``Blockwise`` once its function is read, with a list of steps for every
    threshold."""

    _named = ("axes", "joint_axes")

    def __init__(self, of: Blockwise, steps: list[BlockStep]) -> None:
        self.__dict__.update(of.__dict__)
        self._list = steps

    def _grid(self, shape):
        block, _, sizes = self._cut(shape)
        return block, sizes, self.weight

    def _steps(self, shape):
        return self._list

    def _self_adjoint(self, shape):
        return super()._self_adjoint(shape) and mirrored(self._list)

    def _in_pytorch(self, x, t, block):
        return _blockwise(self.function, x, t, block, self.axes, self.joint_axes)


class Blockwise(Prior):
    """A step of one's own on every block of the image: ``function(x, t)`` in PyTorch.

    It is given one block ``x``, complex, with ``joint_axes`` first and then ``block``
    entries along each of ``axes``, and the threshold ``t`` as a real scalar tensor: the
    solver's step times ``weight``.  It returns what the block becomes.  Low rank across
    echoes after a cosine transform of the voxels::

        def step(x, t):  # (echoes, 8, 8)
            x = D @ x @ D.mT
            u, s, v = torch.linalg.svd(x.flatten(1), full_matrices=False)
            x = ((u * (s - t).clamp(min=0)) @ v).view(x.shape)
            return D.mT @ x @ D

        prior = mr.priors.Blockwise(step, (-2, -1), 0.01, 0)

    A function made of these, in any order, is compiled as a whole, with its derivative:

    - a real matrix along one of the block's axes;
    - the size of entries, or of all joint entries of a voxel together, lowered by a
      multiple of ``t`` down to zero;
    - the same for the singular values of joint entries by voxels;
    - or either times ``a + b (t / s) + c (t / s)^2`` of their size ``s``, with other
      numbers between a few sizes: hard and firm thresholds, a largest size.

    It does not matter how they are written.  Every other function runs in PyTorch, some
    blocks at a time (``torch.vmap``).

    ``joint_axes`` are by default all that are not in ``axes``; axes in neither are
    treated one by one.  ``block``, ``randshift`` and ``overlapping`` are those of
    ``LocallyLowRank``.  There is no value ``prior(x)``: it is not known of which
    function this is the proximal step, if of any.
    """

    _symmetric = False

    def __init__(
        self,
        function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        axes: int | Sequence[int],
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] | None = None,
        *,
        block: int | Sequence[int] = 8,
        randshift: bool = True,
        overlapping: bool = False,
        seed: int = 0,
    ) -> None:
        _OnBlocks._on_blocks(self, axes, weight, block, randshift, overlapping, seed)
        self.function = function
        self.joint_axes = None if joint_axes is None else _axes(joint_axes)

    def moved(self, order):
        # The function is given the joint axes in the order of the image as it was.
        axes = tuple(a % len(order) for a in self.axes)
        other = copy.copy(self)
        joint = _joint(len(order), axes, self.joint_axes)
        other.axes = tuple(order.index(a) for a in axes)
        other.joint_axes = tuple(order.index(a) for a in joint)
        return other

    def _read(self, shape, t: float | None = None) -> _OnBlocks:
        """The prior whose steps the function has, for every threshold or for ``t``;
        without a list where it can only be run."""
        as_is = BlockSteps(self, None)
        axes = [a % len(shape) for a in self.axes]
        joint = [shape[a] for a in _joint(len(shape), axes, self.joint_axes)]
        try:
            steps = _steps.read(self.function, joint, as_is._cut(shape)[0], t)
        except Unreadable:
            return as_is
        if [s.what for s in steps] != [LOWER] or steps[0].shape:
            return BlockSteps(self, steps)
        weight, how = self.weight * steps[0].per, dict(block=self.block, scaled=False)
        how |= dict(randshift=self.randshift, overlapping=self.overlapping)
        low = LocallyLowRank(self.axes, weight, self.joint_axes, **how)
        low._generator = self._generator
        return low

    def prox(self, v, step):
        prior, t = self._read(v.shape), self.weight * step
        learned = isinstance(t, torch.Tensor) and t.requires_grad
        if type(prior) is BlockSteps and prior._list is None and t > 0 and not learned:
            once = copy.copy(self)
            once.weight = 1.0
            known = once._read(v.shape, float(t))
            if type(known) is not BlockSteps or known._list is not None:
                return known.prox(v, 1.0)
        return prior.prox(v, step)

    def _cost(self, x):
        raise NotImplementedError("mr.priors.Blockwise is a step without a value")

    __call__ = _cost


def in_cpp(prior, shape):
    """``prior``, or where a user's function on blocks could be read what it is."""
    if type(prior) is not Blockwise or len(shape) < len(prior.axes):
        return prior
    found = prior._read(shape)
    return prior if type(found) is BlockSteps and found._list is None else found


#: Priors whose step is a compiled module's, with a derivative of its own.
STEPS = Wavelet, LocallyLowRank, LocallySparse, BlockSteps


class SimilarPatches(Prior):
    """Low rank among similar patches of the image, wherever they are: PROST and HD-
    PROST (Bustin et al., Magn Reson Med 81:102 and 81:3705, 2019).

    Around every ``step``-th voxel along each of ``axes``, a patch of ``block`` voxels
    is compared with those at most ``search`` voxels away. The ``similar`` nearest ones,
    with all of their ``joint_axes`` (contrasts, shots, coefficients; every axis not in
    ``axes`` by default), are made low-rank twice: as a matrix with a row for each
    patch, and as one with a row for each joint entry. A voxel is the mean over all
    patches that it is in. One joint entry is allowed: a single image is denoised by its
    similar patches. Axes in neither are treated independently.

    Patches are looked for anew in every step. ``like`` is an image to compare them in
    instead, ``(*space)`` or ``(channels, *space)`` with the axes of ``space`` in the
    order of ``axes``: a reconstruction from before, or a contrast with little noise.
    Then they are looked for once, and the step is the same function every time.

    ``weight`` times ``step`` is about the noise of a voxel that is removed: the two
    thresholds are that times ``sqrt(m) + sqrt(n)`` for a matrix of ``m`` by ``n``, the
    largest singular value of such noise. Singular values are lowered, as in
    ``LocallyLowRank``; the papers cut them off, along the patch's voxels as well.

    The derivative is the one where every patch keeps its place.
    """

    _symmetric = False  # one shrinkage follows the other

    def __init__(
        self,
        axes: int | Sequence[int],
        weight: float | torch.Tensor,
        joint_axes: int | Sequence[int] | None = None,
        *,
        block: int | Sequence[int] = 5,
        similar: int = 20,
        search: int | Sequence[int] = 7,
        step: int = 3,
        like: torch.Tensor | None = None,
    ) -> None:
        self.axes, self.weight = _axes(axes), _weight(weight)
        self.joint_axes = None if joint_axes is None else _axes(joint_axes)
        self.block, self.search = (
            (v,) * len(self.axes) if isinstance(v, int) else tuple(map(int, v))
            for v in (block, search)
        )
        for v in (self.block, self.search):
            if len(v) != len(self.axes):
                raise ValueError(f"{len(v)} sides for the axes {self.axes}")
        self.similar, self.step, self.like = int(similar), int(step), like
        self._searches: dict[tuple, Search] = {}
        self._found: dict[tuple, list[torch.Tensor]] = {}

    def moved(self, order):
        other, rank = copy.copy(self), len(order)
        for name in ("axes", "joint_axes"):
            if (axes := getattr(self, name)) is not None:
                setattr(other, name, tuple(order.index(a % rank) for a in axes))
        other._searches, other._found = {}, {}
        return other

    def _joint(self, shape) -> list[int]:
        axes = [a % len(shape) for a in self.axes]
        if self.joint_axes is None:
            return [a for a in range(len(shape)) if a not in axes]
        return [a % len(shape) for a in self.joint_axes]

    def _search(self, shape) -> Search:
        shape = tuple(shape)
        if shape not in self._searches:
            how = self.block, self.search, self.step, self.similar
            search = Search(shape, self.axes, self._joint(shape), *how)
            self._searches[shape] = search
        return self._searches[shape]

    def _widths(self, search: Search) -> tuple[float, float]:
        """The two thresholds for one of 1."""
        K, L, V = search.similar, search.entries, math.prod(search.side)
        return K**0.5 + (L * V) ** 0.5, L**0.5 + (K * V) ** 0.5

    def _strength(self, shape):
        search = self._search(shape)
        entries = search.similar * search.entries * math.prod(search.side)
        # Twice the ``rho`` of single entries, as in LocallyLowRank.
        return 2**0.5 * float(self.weight) * sum(self._widths(search)) / entries**0.5

    def _compared(self, search: Search, device) -> torch.Tensor | None:
        """``like`` as real channels."""
        if self.like is None:
            return None
        like, space = self.like.detach(), [search.shape[a] for a in search.axes]
        if like.dim() == len(space):
            like = like[None]
        if list(like.shape[1:]) != space:
            raise ValueError(f"like: (channels, {space}), not {tuple(like.shape)}")
        if like.is_complex():
            like = torch.cat([like.real, like.imag])
        return like.to(device, torch.float32).contiguous()

    def _places(self, search: Search, device) -> list[torch.Tensor] | None:
        """Where the patches are that belong together, if ``like`` says so."""
        if self.like is None:
            return None
        if (search.shape, device) not in self._found:
            found = search.places(device)
            space = [search.shape[a] for a in search.axes]
            # Without a threshold the image itself is not read.
            blank = torch.zeros((), dtype=torch.complex64, device=device).expand(space)
            axes = range(blank.dim())
            how = search.side[-len(axes) :], search.reach[-len(axes) :]
            alone = Search(blank.shape, axes, (), *how, search.step, search.similar)
            alone.run(
                blank, (0.0, 0.0), like=self._compared(search, device), places=[found]
            )
            self._found[search.shape, device] = [found] * search.images()
        return self._found[search.shape, device]

    def prox(self, v, step):
        if v.dtype != torch.complex64:
            wide = v.to(torch.complex64)
            out = self.prox(wide, step)
            return (out if v.is_complex() else out.real).to(v.dtype)
        search, t = self._search(v.shape), self.weight * step
        widths, places = self._widths(search), self._places(search, v.device)
        if recorded(v, t):
            return Shrunk.apply(v, t, search, widths, None, places)
        x = v.resolve_conj()
        if not float(t) > 0:
            return x
        thresholds = [float(t) * w for w in widths]
        search.run(x, thresholds, places=places, known=places is not None)
        return x

    @torch.no_grad()
    def __call__(self, x):
        """The singular values of all groups of patches where they are now, over the
        number of patches that a voxel is in on average."""
        x = x.to(torch.complex64).resolve_conj().contiguous()
        search = self._search(x.shape)
        places = self._places(search, x.device)
        if places is None:
            places = [search.places(x.device) for _ in range(search.images())]
            search.run(x, (0.0, 0.0), places=places)
        a, b = self._widths(search)
        values, space = 0.0, math.prod(search.n)
        image = x.permute(*search.rest, *search.joint, *search.axes)
        image = image.reshape(search.images(), search.entries, space)
        for one, found in zip(image, places, strict=True):
            for at in search.voxels(found):
                group = one[:, at]  # joint entries, references, patches, voxels
                rows = group.permute(1, 2, 0, 3).flatten(2)
                values = values + a * torch.linalg.svdvals(rows).sum()
                rows = group.permute(1, 0, 2, 3).flatten(2)
                values = values + b * torch.linalg.svdvals(rows).sum()
        patches = math.prod(places[0].shape) * math.prod(search.side)
        return self.weight * values * (space / patches)


class Tangent(_Placed, Prior):
    """The derivative of soft thresholding at ``point``, in the place of the
    proximal step it is the derivative of: what a solver runs with when it
    solves for a gradient.  Not a prior by itself."""

    def __init__(
        self,
        point: torch.Tensor,
        weight: float | torch.Tensor,
        joint_axes=(),
        where: torch.Tensor | None = None,
        after: float | None = None,
        halves: bool = True,
    ) -> None:
        """``after``: ``point`` is what a step of that size returned instead, and is
        kept in half precision, unless ``halves`` is false.  Its zeros are the entries
        below the threshold, which no rounding changes; those of a rounded argument
        could cross it."""
        self.shape, self.after = tuple(point.shape), after
        #: What is kept: the point, or its halves and their unit.
        self.kept, self.unit = point, 0.0
        if after is not None and halves:
            self.kept, self.unit = _native.in_halves(point)
        self.weight, self.joint_axes, self.where = float(weight), joint_axes, where

    @property
    def point(self) -> torch.Tensor:
        if self.after is None:
            return self.kept
        z = _native.from_halves(self.kept, self.unit) if self.unit else self.kept
        size, t = z.abs(), self.weight * self.after
        if self.joint_axes:
            size = torch.linalg.vector_norm(z, dim=self.joint_axes, keepdim=True)
        if self.where is not None:
            t = t * self.where.to(z.device, z.real.dtype)
        by = 1 + torch.where(size > 0, t / size, 0.0)
        return z.mul_(by) if self.unit else z * by

    def moved(self, order):
        joint = tuple(order.index(a % len(order)) for a in self.joint_axes)
        # Of a split behind a transform, or with factors of its own order.
        if len(self.shape) != len(order) or self.where is not None:
            return None
        point = self.kept
        if self.unit:
            point = _native.from_halves(point, self.unit)
        point = point.permute(order).contiguous()
        return Tangent(point, self.weight, joint, None, self.after, self.unit > 0)

    def prox(self, v, step):
        """(1 - c) v + c p <p, v> / |p|^2 where |p| exceeds the threshold t,
        with c = t / |p|, and zero elsewhere."""
        p, t = self.point, self.weight * step
        if self.where is not None:
            t = t * self.where.to(p.device, p.real.dtype)
        inner = (p.real * v.real + p.imag * v.imag) if p.is_complex() else p * v
        square = p.abs().square()
        if self.joint_axes:
            inner = inner.sum(self.joint_axes, keepdim=True)
            square = square.sum(self.joint_axes, keepdim=True)
        size = square.sqrt()
        c = torch.where(size > t, t / size, 1.0)
        along = torch.where(size > t, c * inner / square, 0.0)
        return (1 - c) * v + along * p


class Slope(Prior):
    """The same of a prior in ``STEPS``: the transpose of its step's derivative at
    ``point``, or with ``ahead`` the derivative itself.  Each application draws a shift
    of its own where the prior does."""

    def __init__(self, prior: Prior, point: torch.Tensor, ahead: bool = False) -> None:
        self.prior, self.point, self.ahead = prior, point, ahead

    def room(self, shape) -> tuple[int, ...] | None:
        """The shape of the array that it works in, or None: there is none in C++."""
        if type(self.prior) is Wavelet:  # where it is taken, and what it is applied to
            return 2, *self.prior.wavelet(shape).oshape
        # Of blocks there is the transpose only.
        if self.ahead and not self.prior._self_adjoint(shape):
            return None
        return self.prior._derived(shape, self.point.device)

    def _draws(self) -> bool:
        return self.prior._draws()

    def moved(self, order):
        inside = self.prior.moved(order)
        if inside is None:
            return None
        return Slope(inside, self.point.permute(order).contiguous(), self.ahead)

    def prox(self, v, step):
        made = _applied(self, v, step)
        if made is not None:
            return made

        def at(p):
            return self.prior.prox(p, step)

        if not self.ahead:
            return Linearized(at, self.point).adjoint(v)
        token = LINEAR.set(True)
        try:
            return Linearized(at, self.point).tangent(v)
        finally:
            LINEAR.reset(token)


class NonNegative(Prior):
    """The real and the imaginary part are each at least zero."""

    _named = ()

    def prox(self, v, step):
        parts = torch.view_as_real(v) if v.is_complex() else v
        if recorded(v):
            parts = parts.clamp(min=0)
            return torch.view_as_complex(parts) if v.is_complex() else parts
        parts.clamp_(min=0)
        return v

    def __call__(self, x):
        parts = torch.view_as_real(x) if x.is_complex() else x
        inside = (parts >= 0).all()
        return torch.where(inside, 0.0, torch.inf)

    def _cost(self, x):
        return 0.0


#: Priors whose step leaves an image of zeros as it is.
THROUGH_ZERO = *STEPS, L1, L2, NonNegative


class RealAbove(Prior):
    """Real numbers, none below ``minimum``: a rate, in a complex unknown."""

    _named = ()

    def __init__(self, minimum: float = 0.0) -> None:
        self.minimum = float(minimum)

    def prox(self, v, step):
        part = (v.real if v.is_complex() else v).clamp(min=self.minimum)
        if recorded(v):
            return part.to(v.dtype)
        return v.copy_(part)

    def __call__(self, x):
        part, rest = (x.real, x.imag) if x.is_complex() else (x, x.new_zeros(()))
        inside = (part >= self.minimum).all() & (rest == 0).all()
        return torch.where(inside, 0.0, torch.inf)

    def _cost(self, x):
        return 0.0


class InDictionary(Prior):
    """Every voxel is an atom of ``dictionary`` times a number, along ``axis`` of the
    image: the signals that the Bloch equations allow, as in CoverBLIP and BLIP (Davies
    et al., SIAM J. Imaging Sci. 2014).

    Its proximal step is the projection onto the best atom (``Dictionary.match``),
    whatever the step's length.  The set is not convex: a solver finds a point that its
    start leads to, which need not be the closest one.  The derivative is that of the
    projection with every voxel's atom as it is.
    """

    _named = ("axes",)

    def __init__(self, dictionary: Dictionary, axis: int = 0) -> None:
        self.dictionary, self.axes = dictionary, (int(axis),)

    def prox(self, v, step):
        if recorded(v):
            return Projected.apply(v, self.dictionary, self.axes[0], None)
        return self.dictionary.project(v, self.axes[0])

    def __call__(self, x):
        with torch.no_grad():
            off = self.dictionary.project(x.clone(), self.axes[0]).sub_(x)
            # Of atoms whose scores are equal but for rounding any may be found: as
            # squares they are that far apart, and as vectors by its root.
            numbers = x.shape[self.axes[0]] * (2 if x.is_complex() else 1)
            near = 4 * (numbers + 4) * torch.finfo(x.dtype).eps
            size, off = (torch.linalg.vector_norm(a) for a in (x, off))
            inside = off <= near**0.5 * size
        return torch.where(inside, 0.0, torch.inf)

    def _cost(self, x):
        return 0.0


class Successive(Prior):
    """The proximal steps of several priors one after the other, the first
    given first.  That is the step of their sum where they do not interact,
    and otherwise what BART does with a sparse map that is bounded, too
    (``combined_prox`` in ``src/moba/iter_l1.c``)."""

    def __init__(self, *priors: Prior) -> None:
        self.priors = priors
        self._symmetric = False

    def _draws(self) -> bool:
        return any(p._draws() for p in self.priors)

    def _over(self, change) -> Prior:
        return Successive(*map(change, self.priors))

    def _near(self, x):
        return Successive(*(p._near(x) for p in self.priors))

    def moved(self, order):
        other = [p.moved(order) for p in self.priors]
        return None if any(p is None for p in other) else Successive(*other)

    def prox(self, v, step):
        for p in self.priors:
            v = p.prox(v, step)
        return v

    def __call__(self, x):
        return sum(p(x) for p in self.priors)

    def _cost(self, x):
        return sum(p._cost(x) for p in self.priors)


class Average(Prior):
    """Several priors as one, for solvers that take one: the mean of their proximal
    steps, all from the same image::

        low, sparse = mr.priors.LocallyLowRank((-2, -1), 2e-3, 0), ...
        x = mr.fista(A.N, A.H(y), mr.priors.Average(low, sparse))

    This is the proximal average (Bauschke et al., SIAM J Optim 2008; 19:766-785), which
    Yu (NIPS 2013) puts in the place of the step of a sum, and what CLEAR does with a
    low-rank and a sparsity penalty (Trzasko and Manduca, ISMRM 2012, abstract 517).
    Every step is as many times longer as there are priors, so that a weight means the
    same as in ``mr.admm(..., [low, sparse])``.

    That one minimizes the sum itself.  The average is the step of a function a little
    below the sum, and closer to it the shorter the step: for low rank and joint
    wavelets on a brain slice, at weights that suit it, the image is 1 % from ADMM's
    with ``fista``'s step of 1, and 0.2 % with 0.1 (docs/design/solvers.md).  ``admm``
    or ``pridu`` are for who needs the sum, or has a prior with a transform, such as
    total variation.

    The solvers hold one more image for two priors, which in ``fista`` is the memory of
    its gradient, and two more from three priors on.  Any prior without a transform can
    be among them, a network too.
    """

    def __init__(self, *priors: Prior) -> None:
        if not priors:
            raise ValueError("the average of no priors")
        self.priors = priors

    def transform(self, shape):
        for p in self.priors:
            if p.transform(shape) is not None:
                raise ValueError(
                    f"{p!r} acts on a transform of the image, which an average cannot "
                    "use: solve with mr.admm and a list of priors"
                )
        return None

    def _self_adjoint(self, shape):
        return all(p._self_adjoint(shape) for p in self.priors)

    def _draws(self) -> bool:
        return any(p._draws() for p in self.priors)

    def _over(self, change) -> Prior:
        return Average(*map(change, self.priors))

    def _near(self, x):
        return Average(*(p._near(x) for p in self.priors))

    def moved(self, order):
        other = [p.moved(order) for p in self.priors]
        return None if any(p is None for p in other) else Average(*other)

    def mean(self, one: Callable, step, add: Callable):
        """The mean of ``one(prior, length)``, with the sum by ``add``, which takes
        pairs of a factor and an array, and never of more than two."""
        n = len(self.priors)
        total = one(self.priors[0], n * step)
        for k, p in enumerate(self.priors[1:], 2):
            part = 1.0 / n if k == n else 1.0
            total = add((part, total), (part, one(p, n * step)))
        return total

    def prox(self, v, step):
        left = len(self.priors)

        def one(p, length):
            nonlocal left
            left -= 1  # the last one may have v itself
            return p.prox(v.clone() if left else v, length)

        def add(a, b):
            (f, x), (_, y) = a, b
            if recorded(x, y):
                return f * (x + y)
            x.add_(y)
            return x if f == 1.0 else x.mul_(f)

        return self.mean(one, step, add)

    def __call__(self, x):
        return sum(p(x) for p in self.priors)

    def _cost(self, x):
        return sum(p._cost(x) for p in self.priors)


class Normalized(Prior):
    """``prior`` on what is divided by its 2-norm over ``axes``, and scaled back
    after: a weight means the same for maps of any unit and size.  The norm is
    that of what comes in, so this is a step and not the prox of a function.
    (BART ``src/iter/prox2.c``, ``op_p_auto_normalize``; ``moba -N``.)"""

    def __init__(self, prior: Prior, axes: Sequence[int] = (-2, -1)) -> None:
        self.prior, self.axes = prior, _axes(axes)
        self._symmetric = False
        self._held: torch.Tensor | None = None

    def _draws(self) -> bool:
        return self.prior._draws()

    def _over(self, change) -> Prior:
        other = copy.copy(self)  # with the norm that it holds, if it does
        other.prior = change(self.prior)
        return other

    def _near(self, x):
        other = Normalized(self.prior, self.axes)
        # Of a map that is zero yet, it is that of what comes in as before.
        norm = self._norm(x.detach())
        other._held = norm if bool((x != 0).any(self.axes).all()) else None
        return other

    def moved(self, order):
        inside = self.prior.moved(order)
        axes = tuple(order.index(a % len(order)) for a in self.axes)
        if inside is None:
            return None
        other = Normalized(inside, axes)
        other._held = None if self._held is None else self._held.permute(order)
        return other

    def _norm(self, v):
        if self._held is not None:
            return self._held
        # Not vector_norm, which adds up one by one on the CPU: 2 % off for the
        # 2e7 voxels of a volume in single precision.
        parts = (v.real, v.imag) if v.is_complex() else (v,)
        norm = sum(p.square().sum(self.axes, keepdim=True) for p in parts).sqrt()
        return torch.where(norm > 0, norm, 1.0)

    def prox(self, v, step):
        norm = self._norm(v)
        if recorded(v):
            return self.prior.prox(v / norm, step) * norm
        new = self.prior.prox(v.div_(norm), step)
        return new * norm if recorded(new) else v.copy_(new).mul_(norm)

    def __call__(self, x):
        return self.prior(x / self._norm(x))

    def _cost(self, x):
        return self.prior._cost(x / self._norm(x))


class Parts(Prior):
    """A prior for each part of an unknown whose leading axis holds several
    things: ``Parts((3, Wavelet(...)), (8, None))`` for 3 maps under a prior
    and 8 coils without.  A part keeps the axis."""

    def __init__(self, *parts: tuple[int, Prior | None]) -> None:
        self.parts = parts

    def _draws(self) -> bool:
        return any(p is not None and p._draws() for _, p in self.parts)

    def _over(self, change) -> Prior:
        return Parts(*((n, p and change(p)) for n, p in self.parts))

    def _near(self, x):
        return Parts(*((len(a), p and p._near(a)) for a, p in self._each(x)))

    def _self_adjoint(self, shape):
        return all(p is None or p._self_adjoint((n, *shape[1:])) for n, p in self.parts)

    def _each(self, v):
        sizes = [n for n, _ in self.parts]
        if sum(sizes) != v.shape[0]:
            raise ValueError(f"parts of {sizes} do not make up {tuple(v.shape)}")
        return zip(v.split(sizes), (p for _, p in self.parts), strict=True)

    def prox(self, v, step):
        out = [a if p is None else p.prox(a, step) for a, p in self._each(v)]
        if any(map(recorded, out)):  # by a weight, too
            return torch.cat(out)
        for (a, _), new in zip(self._each(v), out, strict=True):
            if new is not a and new.data_ptr() != a.data_ptr():
                a.copy_(new)
        return v

    def __call__(self, x):
        return sum(p(a) for a, p in self._each(x) if p is not None)

    def _cost(self, x):
        return sum(p._cost(a) for a, p in self._each(x) if p is not None)


class Box(Prior):
    """Real and imaginary part each between ``low`` and ``high`` (numbers, or
    tensors that broadcast over a real unknown)."""

    def __init__(self, low, high) -> None:
        self.low, self.high = low, high

    def moved(self, order):
        limits = self.low, self.high
        if any(isinstance(v, torch.Tensor) and v.dim() for v in limits):
            return None
        return Box(*limits)

    def prox(self, v, step):
        parts = torch.view_as_real(v) if v.is_complex() else v
        parts = parts.clamp(self.low, self.high)
        return torch.view_as_complex(parts) if v.is_complex() else parts

    def __call__(self, x):
        parts = torch.view_as_real(x) if x.is_complex() else x
        inside = ((parts >= self.low) & (parts <= self.high)).all()
        return torch.where(inside, 0.0, torch.inf)

    def _cost(self, x):
        return 0.0


class Ball(Prior):
    """Magnitudes of at most ``radius``; with ``joint_axes``, the 2-norm along
    them (the peak of an RF pulse, per channel or over the channels)."""

    _named = ("joint_axes",)

    def __init__(
        self, radius: float | torch.Tensor, joint_axes: int | Sequence[int] = ()
    ) -> None:
        self.radius, self.joint_axes = radius, _axes(joint_axes)

    def prox(self, v, step):
        size = self._size(v)
        tiny = torch.finfo(size.dtype).tiny
        return v * (self.radius / size.clamp(min=tiny)).clamp(max=1.0)

    def _size(self, x: torch.Tensor) -> torch.Tensor:
        if self.joint_axes:
            return torch.linalg.vector_norm(x, dim=self.joint_axes, keepdim=True)
        return x.abs()

    def __call__(self, x):
        inside = (self._size(x) <= self.radius * (1 + 1e-6)).all()
        return torch.where(inside, 0.0, torch.inf)

    def _cost(self, x):
        return 0.0


class ImplicitPrior(Prior):
    """A denoiser used as the proximal step (plug and play).

    ``denoiser(x)``, or ``denoiser(x, sigma)`` when ``sigma`` is given, on the
    complex image; it does not depend on the solver's step size.  ``mr.Denoiser``
    makes one of any PyTorch network.  With ``transform`` (a linear operator) it
    works on ``transform(x)``, which needs ``admm``.

    ``sigma`` may be a sequence, one level per iteration with the last repeated
    (annealing), and a tensor to be learned.  With ``step=True`` the denoiser is
    also given the iteration's number, as ``step=k``.  The gradient of a whole
    solver is then that of the last level.

    On a short card ``mr.admm`` keeps its volumes in host memory.  With
    ``from_host=True`` the denoiser is given them there and may leave its result
    there, as a ``mr.Denoiser`` does, which takes a few patches at a time to the
    card; otherwise it gets a copy on the card.
    """

    def __init__(
        self,
        denoiser: Callable[..., torch.Tensor],
        sigma: float | Sequence[float] | torch.Tensor | None = None,
        *,
        transform: LinearOperator | None = None,
        step: bool = False,
        from_host: bool | None = None,
    ) -> None:
        if sigma is not None and not isinstance(sigma, int | float | torch.Tensor):
            sigma = tuple(float(s) for s in sigma)
        if isinstance(sigma, tuple) and not sigma:
            raise ValueError("sigma is a level, or a sequence of at least one")
        self.denoiser, self.sigma = denoiser, sigma
        self.step = bool(step)
        if from_host is None:  # it brings the patches over itself
            from_host = isinstance(denoiser, Denoiser)
        self.from_host = bool(from_host)
        self._transform = transform
        self._k = None  # the iteration, where someone counts

    @property
    def _varies(self) -> bool:
        many = isinstance(self.sigma, tuple) or (
            isinstance(self.sigma, torch.Tensor) and self.sigma.dim() == 1
        )
        return many or self.step

    def _at(self, k: int) -> ImplicitPrior:
        """This prior in iteration ``k``."""
        if not self._varies:
            return self
        other = copy.copy(self)
        other._k = k
        return other

    def _counted(self):
        """The proximal step of a solver that calls it once per iteration."""
        if not self._varies:
            return self
        return _Counted(self)

    def _like(self, change):
        return self._steady()

    def _steady(self):
        inner = getattr(self.denoiser, "_steady", None)
        other = self._at(1 << 30) if not self.step else self
        if inner is None:
            return other
        other = copy.copy(other)
        other.denoiser = inner()
        return other

    def moved(self, order):
        if not isinstance(self.denoiser, Denoiser) or self._transform is not None:
            return None
        other = copy.copy(self)
        other.denoiser = self.denoiser.moved(order)
        return other

    def transform(self, shape):
        if self._transform is not None and self._transform.ishape != tuple(shape):
            raise ValueError(
                f"the prior's transform takes {self._transform.ishape}, not {tuple(shape)}"  # noqa: E501
            )
        return self._transform

    def _only_reads(self):
        # What is recorded goes to an array of its own.
        inner = self.denoiser
        if not isinstance(inner, Denoiser) or inner._forward_hooks:
            return False
        return torch.is_grad_enabled() and any(p.requires_grad for p in inner.net.parameters())  # fmt: skip # noqa: E501

    def prox(self, v, step):
        k, sigma = self._k or 0, self.sigma
        if isinstance(sigma, tuple) or getattr(sigma, "ndim", 0):
            sigma = sigma[min(k, len(sigma) - 1)]
        extra = {"step": k} if self.step else {}
        if isinstance(self.denoiser, Denoiser) and not self.denoiser._forward_hooks:
            return self.denoiser._call(v, sigma, extra, v)
        given = () if sigma is None else (sigma,)
        return self.denoiser(v, *given, **extra)


class _Counted(Prior):
    """An ``ImplicitPrior`` inside one run of a solver, which counts."""

    def __init__(self, prior: ImplicitPrior) -> None:
        self._prior, self._k = prior, 0
        self.denoiser, self.from_host = prior.denoiser, prior.from_host
        self.transform, self._steady = prior.transform, prior._steady

    def prox(self, v, step):
        self._k += 1
        return self._prior._at(self._k - 1).prox(v, step)


class SmoothPrior(Prior):
    """``weight * scale^2 * E(x / scale, sigma)``, with ``E`` the energy a network
    gives, such as ``mr.nets.WCRR.pretrained()``.

    With its gradient, ``mr.nmapg`` minimizes it directly, which is what it is for::

        prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.01, sigma=0.03)
        x = mr.nmapg(A.N, A.H(y), prior)

    In ``mr.fista`` and ``mr.admm`` every proximal step is a small such problem.

    Parameters
    ----------
    net
        A module with ``energy(x, sigma)``, one value per item of a real ``(n, 2,
        *spatial)``, and, if it can do better than automatic differentiation,
        ``gradient(x, sigma)``.  Through one that also has ``by_planes`` (WCRR has), a
        volume goes a few planes at a time, from wherever it is; no more of it than
        those is on ``device``, also when the network is trained.
    weight, sigma
        Numbers, or scalar tensors to be learned.
    scale
        The value of the image that is 1 to the network.
    spatial
        How many trailing axes are space; those in front are separate images.
    device
        Where the network runs; that of the image by default.
    """

    def __init__(
        self,
        net: torch.nn.Module,
        weight: float | torch.Tensor,
        sigma: float | torch.Tensor | None = None,
        *,
        scale: float = 1.0,
        spatial: int = 3,
        device: str | torch.device | None = None,
    ) -> None:
        self.net, self.weight, self.sigma = net, _weight(weight), sigma
        self.scale, self.spatial = float(scale), int(spatial)
        self.device = None if device is None else torch.device(device)

    def moved(self, order):
        """Of the axes of space among themselves, and of the images' in front."""
        stack = len(order) - self.spatial
        inside = [a - stack for a in order[stack:]]
        many = isinstance(self.sigma, torch.Tensor) and self.sigma.numel() > 1
        if min(inside) < 0 or many or not hasattr(self.net, "moved"):
            return None
        other = copy.copy(self)
        other.net = self.net.moved(inside)
        return other

    def _on(self, x) -> torch.device:
        device = x.device if self.device is None else self.device
        for t in itertools.chain(self.net.parameters(), self.net.buffers()):
            if t.device != _stream._device(device):
                self.net.to(device)
            break
        return device

    def _enter(self, x):
        """Real and imaginary part as channels, in units of ``scale``."""
        planes = torch.stack([x.real, x.imag], 1) if x.is_complex() else x[:, None]
        return planes / self.scale

    def _leave(self, g, x):
        g = g * self.scale
        if x.is_complex():
            return torch.complex(g[:, 0], g[:, 1])
        return g[:, 0]

    def _given(self):
        return () if self.sigma is None else (self.sigma,)

    def _both(self, x):
        """Value and gradient, nothing recorded."""
        device = self._on(x)
        flat = x.reshape(-1, *x.shape[-self.spatial :])
        weight = plain(self.weight)
        with torch.no_grad():
            if hasattr(self.net, "by_planes"):
                total, out = self._by_planes(flat, device, True, True)
                total = total.sum()
            else:
                out, total = torch.empty_like(flat), 0.0
                for image, into in zip(flat, out, strict=True):
                    value, g = self._by_autograd(self._enter(image[None].to(device)))
                    total = total + value.sum()
                    into.copy_(self._leave(g, flat)[0])
        return weight * self.scale**2 * total, out.mul_(weight).view(x.shape)

    def _climb(self, x, into, energy: bool) -> float:
        """Adds the gradient at ``x`` to ``into``, with no other array for it where the
        network goes through a few planes at a time.  The energy, where asked for."""
        if not hasattr(self.net, "by_planes"):
            value, g = self._both(x)
            into.add_(g)
            return float(value)
        device, weight = self._on(x), plain(self.weight)
        space = x.shape[-self.spatial :]
        flat, more = x.reshape(-1, *space), into.view(-1, *space)
        more = {"scale": self.scale, "device": device, "into": (more, weight)}
        with torch.no_grad():
            value = self.net.by_planes(flat, *self._given(), energy, True, **more)[0]
        return weight * self.scale**2 * float(value.sum()) if energy else 0.0

    def _by_planes(self, flat, device, energy: bool, gradient: bool):
        return self.net.by_planes(flat, *self._given(), energy, gradient, scale=self.scale, device=device)  # fmt: skip # noqa: E501

    def _bending(self, x, device):
        """The second derivative at ``x``, which takes each image by itself: for the
        number of one, a function of such an image on ``device`` and of the array to
        which it adds the result.  None where the network has no such function."""
        if not hasattr(self.net, "bending"):
            return None
        weight, space = plain(self.weight), x.shape[-self.spatial :]
        on = self._on(x) if self.device is not None else device
        flat = x.reshape(-1, *space)
        level = None if self.sigma is None else torch.as_tensor(self.sigma).reshape(-1)

        def of(k: int):
            given = () if level is None else (level[k % len(level)],)
            bend = self.net.bending(
                flat[k : k + 1], *given, scale=self.scale, device=on
            )
            return lambda p, into: bend(p.view(1, *space), into.view(1, *space), weight)

        return of

    def _along(self, x, direction, device):
        """The inner product of the gradient at ``x`` and ``direction``, recorded for
        what is learned alone; for a network with a ``bending``."""
        on, space = self.device or device, x.shape[-self.spatial :]
        flat, along = x.reshape(-1, *space), direction.reshape(-1, *space)
        some = self.net.along(flat, *self._given(), along, scale=self.scale, device=on)
        return self.weight * some

    def _by_autograd(self, part, create_graph=False):
        with torch.enable_grad():
            part = part if part.requires_grad else part.detach().requires_grad_()
            value = self.net.energy(part, *self._given())
            (g,) = torch.autograd.grad(value.sum(), part, create_graph=create_graph)
        return value if create_graph else value.detach(), g

    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """The gradient at ``x``; differentiable."""
        held = [self.weight, self.sigma, *self.net.parameters()]
        if not recorded(x, *held):
            return self._both(x)[1]
        device = self._on(x)
        flat = x.reshape(-1, *x.shape[-self.spatial :])
        if hasattr(self.net, "by_planes"):
            weight = self.weight
            if isinstance(weight, torch.Tensor):
                weight = weight.to(x.device)
            return (weight * self._by_planes(flat, device, False, True)[1]).view(x.shape)  # fmt: skip # noqa: E501
        flat = flat.to(device)
        planes = self._enter(flat)
        if hasattr(self.net, "gradient"):
            g = self.net.gradient(planes, *self._given())
        else:
            g = self._by_autograd(planes, create_graph=True)[1]
        return (self.weight * self._leave(g, flat)).reshape(x.shape).to(x.device)

    def __call__(self, x):
        if not recorded(x, self.weight, self.sigma, *self.net.parameters()):
            if not hasattr(self.net, "by_planes"):
                return self._both(x)[0]
        device = self._on(x)
        flat = x.reshape(-1, *x.shape[-self.spatial :])
        if hasattr(self.net, "by_planes"):
            value = self._by_planes(flat, device, True, False)[0].sum()
        else:
            value = self.net.energy(self._enter(flat.to(device)), *self._given()).sum()
        return self.weight * self.scale**2 * value

    def _only_reads(self):
        return True

    def prox(self, v, step):
        return proximal(self, v, step)
