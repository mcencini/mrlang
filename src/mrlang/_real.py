"""Problems in real numbers, for the solvers in C++, whose arrays are complex.

Where a loop takes nothing but inner products of its arrays, two real numbers are one
complex one: ``Re <a, b>`` is the same sum (:class:`Pairs`).  No array is larger, and
none is copied but where the count is odd.  Priors are called back then.  Behind a
transform of the image, which takes complex ones, a real image is a complex one
without imaginary part (:func:`in_complex`), or, on a card, the pairs that the kernels
themselves take apart and make again (:func:`halved`).
"""

from __future__ import annotations

import functools
import inspect

import torch

from ._linop import LinearOperator, RealPairs
from ._runtime import has_kernel, jit_enabled, solver_library


class Pairs:
    """Real images like ``like``, taken as half as many complex numbers."""

    def __init__(self, like: torch.Tensor) -> None:
        self.shape, self.count = like.shape, like.numel()

    def join(self, v: torch.Tensor) -> torch.Tensor:
        """The pairs of a real image."""
        v = v.contiguous().view(-1)
        if self.count % 2:
            v = torch.cat([v, v.new_zeros(1)])
        return torch.view_as_complex(v.view(-1, 2))

    def split(self, z: torch.Tensor) -> torch.Tensor:
        """The real image in an array of pairs, not a copy."""
        return torch.view_as_real(z).view(-1)[: self.count].view(self.shape)

    def function(self, f):
        """``f``, of real images, on pairs."""
        return lambda z: self.join(f(self.split(z)))


def halved(
    normal, device: torch.device, filters: bool = False
) -> LinearOperator | None:
    """``normal`` of an image that is real, but for a phase it takes off again, on the
    pairs of that image: half the size for each of a solver's arrays, and no volume more
    where the kernel takes the pairs itself, else two for one of its products.  None
    where the image is not known to be real, or a kernel is missing.  ``filters``: only
    where it is made of filters in k-space (``_real_filter``)."""
    from . import _lattice, _layout, _real_filter  # they are made on top of this

    if not isinstance(normal, LinearOperator) or normal.ishape[-1] % 2:
        return None
    kept = normal._kept.setdefault("halved", {})
    if (device, filters) not in kept:
        inner, real = _layout._constrained(normal)
        made = None
        if real is not None:
            shape = inner.ishape
            scale = real.scale
            if scale is not None and scale.dim() > len(shape):
                scale = scale.view(shape)
            R = RealPairs(shape, scale)
            own = getattr(inner, "on_pairs", None)
            made = _real_filter.of(inner, R, device)
            if made is not None or filters:
                pass
            elif own is not None:
                made = own(R)
            elif jit_enabled() or all(has_kernel(f, device)[0] for f in (R, R.H)):
                made = _layout._in_steps(
                    R.H, _lattice.stand_in(inner, device), R, device=device
                )
                if scale is None:
                    made._inside = inner  # for `_solvers._dropping`
        kept[device, filters] = made
    return kept[device, filters]


class Smooth:
    """A prior with a gradient, on pairs."""

    def __init__(self, prior, pairs: Pairs) -> None:
        self.prior, self.split = prior, pairs.split
        if hasattr(prior, "_climb"):
            self._climb = lambda z, into, valued: prior._climb(
                pairs.split(z), pairs.split(into), valued
            )
        self._join = pairs.join

    def __call__(self, z):
        return self.prior(self.split(z))

    def _both(self, z):
        value, g = self.prior._both(self.split(z))
        return value, self._join(g)


def is_real(v) -> bool:
    return isinstance(v, torch.Tensor) and v.dtype in (torch.float32, torch.float64)


class _Seen:
    """A prior or proximal step that is to see real images."""

    def __init__(self, prior, split, join) -> None:
        self.prior, self.split, self.join = prior, split, join
        if hasattr(prior, "_counted"):
            self._counted = lambda: _Seen(prior._counted(), split, join)
        if hasattr(prior, "_steady"):
            self._steady = lambda: _Seen(prior._steady(), split, join)
        if hasattr(prior, "_drawing"):
            self._draws = prior._draws
            self._drawing = lambda: _Seen(prior._drawing(), split, join)

    def prox(self, z, step):
        v = self.split(z)
        new = getattr(self.prior, "prox", self.prior)(v, step)
        return z if new is v else self.join(new)

    def transform(self, shape):
        return None

    def __repr__(self) -> str:
        return repr(self.prior)


def _wants_complex(prior, shape) -> bool:
    """Whether ``prior`` has kernels of a transform, which take complex images."""
    from .priors import Wavelet

    if hasattr(prior, "convolved") or isinstance(prior, Wavelet):
        return True
    find = getattr(prior, "transform", None)
    return find is not None and find(tuple(shape)) is not None


def in_complex(solver):
    """``solver(normal, b, priors, ...)`` for real ``b`` and ``normal`` a function of
    real images.  An operator of mrlang maps complex ones: then so is the solution."""
    given = inspect.signature(solver).parameters
    (named,) = (n for n in given if n.startswith("prior"))

    @functools.wraps(solver)
    def run(normal, b, *args, **how):
        if not is_real(b) or _native_missing(b, how.get("device")):
            return solver(normal, b, *args, **how)
        priors = args[0] if args else how.pop(named)
        x0, watch = how.pop("x0", None), how.get("monitor")
        if isinstance(normal, LinearOperator):
            x0 = None if x0 is None else x0 + 0j
            return solver(normal, b + 0j, priors, x0=x0, **how)
        many = isinstance(priors, list | tuple)
        each = list(priors) if many else [priors]
        if any(_wants_complex(p, b.shape) for p in each):
            split, join = _real_part, _without_imaginary
            each = [
                p if _wants_complex(p, b.shape) else _Seen(p, split, join) for p in each
            ]
        else:
            pairs = Pairs(b)
            split, join = pairs.split, pairs.join
            if "rho" in given and how.get("rho") is None and b.any():
                how["rho"] = _rho(normal, b, each, how.get("device"))
            each = [_Seen(p, split, join) for p in each]
        if watch is not None:
            how["monitor"] = lambda i, z: watch(i, split(z))
        start = None if x0 is None else join(x0.expand(b.shape))

        def function(z):
            return join(normal(split(z)))

        x = solver(function, join(b), each if many else each[0], x0=start, **how)
        return split(x)

    return run


def _real_part(z):
    return z.real.contiguous()


def _without_imaginary(v):
    return v + 0j


def _native_missing(b, device) -> bool:
    kind = torch.device(b.device if device is None else device).type
    return solver_library(kind, b.dtype == torch.float64) is None


def _rho(normal, b, priors, device) -> float:
    """That of the real image: pairs have other magnitudes."""
    from ._solvers import _fitting_rho

    device = torch.device(b.device if device is None else device)
    return _fitting_rho(normal, b, priors, device)


def norm(x: torch.Tensor) -> float:
    """Of real or complex numbers.  PyTorch's own takes the root of each complex one:
    on a processor a hundred times slower."""
    x = torch.view_as_real(x.resolve_conj()) if x.is_complex() else x
    return float(torch.linalg.vector_norm(x))
