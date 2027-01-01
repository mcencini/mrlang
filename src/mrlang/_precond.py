"""Preconditioners for the linear systems of ``cg`` and ``admm``.

``Circulant`` is the image-domain preconditioner of SigPy's
``circulant_precond`` (sigpy/mri/precond.py, F. Ong) and, for one coil, close
to BART's (``nufft_precond_create``, src/noncart/precond.c): the inverse of
the circulant matrix nearest to ``A^H A``.  Here it is made at the image's own
size, never on the doubled grid, it takes in the solver's own terms
(``rho G^H G`` and the identity), and for a subspace it is a matrix across the
coefficients per frequency.
"""

from __future__ import annotations

import contextlib
import ctypes
import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import NamedTuple

import torch

from . import _apply, _stream
from ._algebra import _Block, _Scale
from ._algebra import total as added
from ._autograd import live, outside_transforms, tracked
from ._coils import CoilKernels, Served, kernels_to_maps
from ._formula import Derivative
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    Gradient,
    LinearOperator,
    Mix,
    Pad,
    Ramp,
    RealPart,
    Sampling,
    _Compose,
    _product,
    adjoint_pair,
    as_given,
    same,
)
from ._runtime import series_library
from ._shape import Permute, Reshape
from ._stream import _restrict


def _chunk(k: int, device: torch.device) -> int:
    """How many matrices of ``k x k`` are inverted at a time, with six arrays of
    them: half a MiB each on the CPU, two on a card."""
    return max((1 << (16 if device.type == "cpu" else 18)) // k**2, 1)


#: Planes of an image that are worked on at a time while one is made.
_PLANES = 8

#: Added to a circulant that stands for a model's derivative as well, relative
#: to its mean: voxels differ more than one circulant can say.  Between 0.3
#: and 1 the number of steps hardly changes.
_SPREAD = 0.5


def _transform(x: torch.Tensor, ndim: int) -> torch.Tensor:
    return torch.fft.fftn(x, dim=tuple(range(-ndim, 0)))


def _transform_(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """The same in place, some planes and then some columns at a time: the library
    keeps buffers of what it is given in one call."""
    if ndim < 3 or x.shape[-ndim:].numel() < 1 << 18:
        return x.copy_(_transform(x, ndim))
    for part in x.split(_PLANES, -ndim):
        part.copy_(_transform(part, ndim - 1))
    for part in x.split(_PLANES, -1):
        part.copy_(torch.fft.fft(part, dim=-ndim))
    return x


#: Operators that only lay out an image's entries anew.
_MOVES = (Permute, Reshape)


class Circulant:
    """The nearest circulant approximation of ``A.N``, as a preconditioner:

        M = mr.Circulant(A)
        x = mr.cg(A.N, b, lam=lam, precond=M)
        x = mr.admm(A.N, b, prior, precond=M)

    A solver divides by it in the Fourier domain, together with the terms it
    adds to ``A.N`` itself: that costs one pair of transforms of the image per
    step, against a pair per coil and frequency set for ``A.N``, and cuts the
    steps to a half or less on radial and spiral data.  Undersampled Cartesian
    data gain in ``admm`` only.  The solution is that without it.

    ``A`` is an encoding that is the same at every voxel but for coil maps on
    its input: ``mr.Sense`` of any kind, a ``NUFFT``, ``Sampling @ FFT``.
    Making the preconditioner takes a few applications of its normal operator.
    It holds a real number per voxel, or for ``K`` coupled coefficients
    ``K (K + 1) / 2`` numbers, and as many again while a solver runs.

    ``floor`` is the smallest eigenvalue it admits, relative to the largest.
    A smaller one follows weakly sampled frequencies further, which takes a
    regularized system or data without noise.
    """

    #: Whether it serves one linear system and may spend its spectrum on it.
    once = False
    taken = False  # its spectrum has become an inverse

    def __init__(self, A: LinearOperator, *, floor: float = 1e-4) -> None:
        if not 0.0 < floor < 1.0:
            raise ValueError("floor is a fraction between 0 and 1")
        self.floor = float(floor)
        self.ishape = tuple(A.ishape)
        if hasattr(A, "_circulant"):  # in parts, each with a spectrum of its own
            self.__dict__.update(A._circulant(floor))
            return
        # Several extra axes: the image laid out as items, a block for each.
        factors = A._factors()
        moved = [f for f in factors if isinstance(f, _MOVES)]
        while isinstance(factors[-1], _MOVES) and len(factors) > 1:
            factors = factors[:-1]
        tail = A._factors()[len(factors) :]
        self.layout = _product(tail) if tail else None
        if moved:
            while isinstance(factors[0], _MOVES) and len(factors) > 1:
                factors = factors[1:]
        blocks = factors[0]
        self.items = len(factors) == 1 and getattr(blocks, "inew", False)
        if self.items:
            each = [(abs(a) ** 2, t._factors()) for a, t in blocks.terms]
        else:
            each = [(1.0, factors)]
        #: What one item's encoding takes: ``(*axes in front, *spatial)``.
        self.shape = tuple((factors[-1] if not self.items else each[0][1][-1]).ishape)
        with torch.no_grad():
            whole = A if factors == A._factors() and not self.items else None
            for n, (scale, fs) in enumerate(each):
                one, self.coupled, self.ndim = _of_encoding(fs, self.shape, whole)
                if not self.items:
                    self.spectrum = one
                    break
                if n == 0:
                    self.spectrum = one.new_empty((len(each), *one.shape))
                self.spectrum[n] = one.mul_(scale)
        self.largest = float(self._diagonal().max())

    def _diagonal(self) -> torch.Tensor:
        if not self.coupled:
            return self.spectrum
        at = [k * (k + 3) // 2 for k in range(self.shape[0])]
        return self.spectrum[(..., at, *(slice(None),) * self.ndim)].real

    def __repr__(self) -> str:
        what = "a matrix per frequency" if self.coupled else "a number per frequency"
        return f"Circulant({self.ishape}, {what})"

    @classmethod
    def _of_normal(cls, N: LinearOperator, floor: float = 1e-4) -> Circulant | None:
        """The one of ``N = A^H A`` for images, or coefficients of a basis, behind
        coil maps; None for anything else."""
        layout, each = _items(N)
        found = []
        with torch.no_grad():
            for scale, t in each:
                one = _of_normal(t)
                if one is None or (found and one[1:] != found[0][1:]):
                    return None
                found.append((one[0].mul_(scale), *one[1:]))
        new = object.__new__(cls)
        new.floor, new.ishape, new.layout = floor, tuple(N.ishape), layout
        new.shape = tuple(each[0][1].ishape)
        inside = new.ishape if layout is None else layout.oshape
        new.items = len(new.shape) < len(inside)
        spectra = [one[0] for one in found]
        new.spectrum = torch.stack(spectra) if new.items else spectra[0]
        _, new.coupled, new.ndim = found[0]
        new.largest = float(new._diagonal().max())
        return new

    def _bind(self, G: Sequence[LinearOperator | None], like: torch.Tensor) -> _Bound:
        """For the system ``A.N + rho sum_j G_j^H G_j + lam``."""
        if tuple(like.shape) != self.ishape:
            raise ValueError(
                f"the preconditioner is for images of {self.ishape}, not {tuple(like.shape)}"  # noqa: E501
            )
        return _Bound(self, G, like)

    def _around(self, J: LinearOperator, lam: float) -> LinearOperator | None:
        """For ``J^H A^H A J + lam`` with ``J`` the derivative of a voxelwise
        signal model, or None when its matrices are not at hand.

        With ``S S^T`` the inverse of ``Re(J^H J) + eps`` in every voxel, the
        columns of ``J S`` are of unit norm and orthogonal, so ``S^H J^H A^H A
        J S`` is near a circulant matrix again: the mean of ``A``'s over the
        directions the columns point in.  Hence ``S C^-1 S^H``."""
        factors = J._factors()
        if isinstance(factors[-1], Derivative):
            factors = [*factors[:-1], *factors[-1].matrices()._factors()]
        # The encoding may stand in front of the model's derivative.
        pairs = list(zip(factors, factors[1:], strict=False))
        at = [k for k, p in enumerate(pairs) if [*map(type, p)] == [Mix, RealPart]]
        if not at or len(self.ishape) != self.ndim + 1:
            return None
        (matrix, real), rest = pairs[at[-1]], factors[at[-1] + 2 :]
        w = matrix.weights
        fits = (w.shape[0], *w.shape[2:]) == self.ishape
        if matrix.packed or not fits or (self.items and self.coupled):
            return None
        # Voxels without signal leave nothing but eps.
        size = w.abs().float().square().sum(0).mean()
        if real.scale is not None:  # of the columns it multiplies, about
            size = size * real.scale.abs().square().mean().clamp(min=1.0)
        least = 1e-7 * float(size)
        eps = max(lam / float(self._diagonal().mean()), least)
        S, R = _orthonormal(w, real.count, eps, real.scale)
        c = self.spectrum.to(w.device)
        if self.coupled:
            i, j = _upper(w.shape[0], w.device)
            both = torch.where(i == j, 1.0, 2.0) * R[i, j]
        else:
            both = R.diagonal()
        seen = torch.zeros(c.shape[1:], device=w.device, dtype=torch.float32)
        for a, b in zip(both.to(torch.complex64), c, strict=True):
            seen += (a * b).real
        seen.clamp_(min=0.0)
        seen.add_(_SPREAD * seen.mean()).reciprocal_()
        shape = real.ishape
        F = _centred(shape, self.ndim)
        X, real = Mix(S, shape, axis=0), RealPart(shape, real.count)
        D = Diagonal(seen.expand(shape).contiguous(), shape)
        M = X @ real @ F.H @ D @ F @ real @ X.H
        return _product([*[f.H for f in reversed(rest)], M, *rest]) if rest else M

    def inverse(self, lam: float = 0.0) -> LinearOperator:
        """The operator ``(C + lam)^-1``, for a loop of one's own."""
        like = torch.empty(self.ishape, dtype=torch.complex64, device="meta")
        bound = _Bound(self, [], like, self.spectrum.device)
        bound.set(0.0, lam)
        return bound.op


class _Bound:
    """A ``Circulant`` with the terms of one linear system.  ``set`` changes
    ``rho`` and ``lam`` in the storage that ``op`` reads."""

    def __init__(
        self, circulant: Circulant, G, like: torch.Tensor, device=None
    ) -> None:
        self.c = c = circulant
        device = like.device if device is None else device
        self.spectrum = c.spectrum.to(device)
        self.symbol = None
        for g in G:
            if g is not None:
                s = _symbol(g, c.ishape, c.ndim, device)
                self.symbol = s if self.symbol is None else self.symbol.add_(s)
        # Where only this system needs the spectrum, its inverse takes its place.
        if c.once and c.taken:
            raise RuntimeError("this preconditioner is for one linear system")
        c.taken = c.once
        self.weights = self.spectrum if c.once else torch.empty_like(self.spectrum)
        if c.coupled:
            F = _centred(c.shape, c.ndim)
            each = self.weights if c.items else [self.weights]
            each = [F.H @ Mix(w, c.shape, packed=True) @ F for w in each]
            op = _Block([(1.0, e) for e in each], 0, 0, True, True)
            op = op if c.items else each[0]
        else:
            F = _centred(self.weights.shape, c.ndim)
            D = Diagonal(self.weights, F.ishape)
            D._rewritten = True  # by ``set``: now they are whatever memory held
            op = F.H @ D @ F
        self.op = op if c.layout is None else c.layout.H @ op @ c.layout
        self.now = None

    @torch.no_grad()
    def set(self, rho: float, lam: float) -> None:
        if self.now == (rho, lam):
            return
        if self.c.once and self.now is not None:
            raise RuntimeError("this preconditioner is for one rho")
        self.now = (rho, lam)
        c, w = self.c, self.weights
        least = c.floor * c.largest
        shift = None if self.symbol is None or not rho else rho * self.symbol
        if not c.coupled:
            torch.add(self.spectrum, lam, out=w)
            if shift is not None:
                w.add_(shift)
            w.clamp_(min=least).reciprocal_()
            return
        shift = None if shift is None else shift.flatten()
        for one, out in (
            zip(self.spectrum, w, strict=True) if c.items else [(self.spectrum, w)]
        ):
            self._invert(one.flatten(1), out.flatten(1), shift, lam, least)

    def _invert(self, flat, out, shift, lam: float, least: float) -> None:
        """A chunk of frequencies' matrices at a time."""
        k = self.c.shape[0]
        i, j = _upper(k, out.device)
        eye = torch.eye(k, device=out.device, dtype=flat.dtype)
        chunk = _chunk(k, out.device)
        for at in range(0, flat.shape[1], chunk):
            part = slice(at, at + chunk)
            Q = _unpacked(flat[:, part], k, i, j)
            extra = lam if shift is None else (shift[part] + lam)[:, None, None]
            Q += extra * eye
            # ``least`` more on the diagonal, as a frequency nobody sampled has
            # a singular matrix.  Not eigh: on a card it takes 0.26 MiB of
            # workspace per matrix of 4 x 4, and fails for a chunk of them.
            L, failed = torch.linalg.cholesky_ex(Q + least * eye)
            inv = torch.linalg.solve_triangular(L, eye.expand_as(L), upper=False)
            inv = inv.mH @ inv
            if failed.any():  # a floor within rounding: few, so on the CPU
                bad = failed.nonzero()[:, 0]
                values, vectors = torch.linalg.eigh(Q[bad].cpu())
                values = values.clamp_(min=least).reciprocal_()
                one = (vectors * values[:, None, :].to(Q.dtype)) @ vectors.mH
                inv[bad] = one.to(inv.device)
            Q = inv
            out[:, part] = Q[:, i, j].T


class _Fixed:
    """An operator given as the inverse: the same for every ``rho``."""

    def __init__(self, op: LinearOperator, like: torch.Tensor) -> None:
        if not tuple(op.ishape) == tuple(op.oshape) == tuple(like.shape):
            raise ValueError("a preconditioner maps the image to itself")
        self.op = op

    def set(self, rho: float, lam: float) -> None:
        pass


class Voxelwise:
    """What a Gauss-Newton system couples within a voxel, as its preconditioner::

        x = mr.irgnm(F, y, x0, prior=prior, precond=mr.Voxelwise())

    The images say much about one parameter of a voxel and little about another:
    of a balanced train 25 times less about T2 than about T1.  Solvers by
    products alone find the second long after the first.  Here the matrix of
    each voxel's parameters, ``J^H J`` times the squares of the coil maps and the
    samples per voxel, is made in every Newton step and solved exactly.

    For unknown coils (``mr.JointCoils``) under an encoding per image, and a
    signal that is an amplitude times a real function of the tissue.  One of its maps
    may be smooth (``mr.SmoothUnknown``), such as the flip angle.
    A step with a prior is then solved by ``iters`` iterations of ``mr.admm`` with
    ``cg_iters`` products each. ``rho`` is the weight that couples its two halves, in
    units of the images' energy per voxel; any gives the same solution. Holds the
    matrices' factors in bfloat16, 12 bytes a voxel for three parameters.

    After so few iterations the prior has not yet taken the noise out of the maps,
    which is what products alone do soon.  So ``mr.irgnm`` makes its last step with
    ``fista``, of at most ``last`` iterations (0: like the others): in BART's
    IR-FLASH example T1 is then 0.8 % from where long runs end, and 1.9 % without;
    in its scan of the NIST phantom 150 leave half the noise in T1 that 40 do.  By
    default 40 for a series of slices and none for volumes: with the few spokes an
    image has there, it takes 1.6 times the products and ends further from the truth.
    Where the signal says as much about every parameter, as a Look-Locker train,
    ``fista`` is slower but ends closer to the truth in as many Newton steps.
    A fit that is differentiated ends like it began.

    Its maps are not those of BART's ``moba``.  That, as ``irgnm`` without this,
    stops ``fista`` while T2, and T1 where it is short, still move; this gets
    closer to the solution of the same problem.  Where the model fits the data
    that is closer to the truth.  Where it does not, stopping early hides it: in
    BART's scan of the NIST phantom the tube whose T1 is 310 +- 6 ms reads 293 ms
    by ``fista`` and 270 ms by this, that of 139 +- 21 ms 211 and 141 ms.  3000
    more steps of ``fista`` lead it to 288 and 133 ms.  From data simulated from known
    maps of the same phantom this finds such T1 within 9 %.  Leave it out to compare
    with BART.

    More ``iters`` are not always better: from a start far away they can follow
    the first, wrong linear steps too far and end at a T1 without bounds.
    ``density`` takes in how densely the samples cover k-space, too: between the two
    halves of the inverse each map is divided by it, as ``Circulant`` does.  Radial
    spokes leave the outer k-space to dozens of products without that; at 48^3, 8
    with it came closer to the end of a step than 20.  Only for the last steps of a
    fit: a first one solved so well follows a line that is still wrong.  Whole fits
    at 192^3 gain in some tissues what they lose in others
    (docs/design/model-kernels.md), so it is off by default.
    ``damping``, in the units of ``rho``, holds each step back to where it begins,
    which moves no solution.  By default 0.1 with a smooth map, as T1 and the
    flip angle change the signal alike, and 0.05 without: a Look-Locker fit begun far
    away ended at a wrong T1 without any, and fits of volumes end as they did or
    closer to the truth (48^3, T1 of 1.6 s: 4.0 % off for 5.2).
    """

    def __init__(
        self,
        rho: float = 0.02,
        iters: int = 5,
        cg_iters: int = 3,
        damping: float | None = None,
        last: int | None = None,
        density: bool = False,
    ) -> None:
        self.rho, self.iters, self.cg_iters = float(rho), int(iters), int(cg_iters)
        self.damping = None if damping is None else float(damping)
        self.last = None if last is None else int(last)
        self.density = bool(density)

    def ending(self, spatial: Sequence[int]) -> int:
        """Iterations of ``fista`` in the last step for maps of this shape."""
        if self.last is None:
            return 40 if len(spatial) < 3 else 0
        return self.last


class _Within(ctypes.Structure):
    """``Within`` in runtime/series.h."""

    MOST = 6  # unknowns that the passes are compiled for
    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("factor", "rss", "scale")],
        *[(n, ctypes.c_int64) for n in ("voxels", "pages")],
        *[(n, ctypes.c_float) for n in ("shift", "other")],
        *[(n, ctypes.c_int32) for n in ("count", "reals", "maps")],
        ("order", ctypes.c_int32 * 8),
        ("at", ctypes.c_int32 * 24),
        ("apart", ctypes.c_float * 8),
        ("part", ctypes.c_int32),
    ]
    WHOLE, THERE, BACK = range(3)


def _voxel_pass(name: str, device: torch.device):
    """A pass of runtime/series.h within the voxels, and what follows its arguments."""
    kind, stream = device.type, ()
    if kind == "cuda":
        stream = (torch.cuda.current_stream(device).cuda_stream,)
    return getattr(series_library(kind), f"mrlang_{kind}_{name}"), stream


def _run_within(
    name: str, x: torch.Tensor, y: torch.Tensor, problem: _Within, *borrowed
) -> None:
    with torch.cuda.device(y.device) if y.is_cuda else contextlib.nullcontext():
        if y.is_cuda:
            stream = torch.cuda.current_stream(y.device)
            for tensor in (x, *borrowed):
                if tensor is not None:
                    tensor.record_stream(stream)
        run, stream_args = _voxel_pass(name, y.device)
        ends = x.data_ptr(), None, y.data_ptr(), None
        if run(*ends, ctypes.byref(problem), *stream_args):
            raise RuntimeError(
                "a pass within the voxels failed or could not be launched"
            )


def _check_voxel_input(tensor, dtype, device, elements):
    if (
        tensor.dtype != dtype
        or tensor.device != device
        or device.type not in ("cpu", "cuda")
        or not tensor.is_contiguous()
        or tensor.is_conj()
        or tensor.is_neg()
        or tensor.numel() < elements
    ):
        raise ValueError(
            f"voxel pass requires {elements} contiguous {dtype} entries on {device}"
        )


class WithinVoxels(LinearOperator):
    """``B^-1`` for the maps in ``order``, with ``B`` real, symmetric and of
    every voxel; the others and what is behind the maps are divided by a number
    each, those of ``apart`` and ``other``.

    ``B`` comes as `Between.coupled` makes it, the volumes of the lower triangle for
    all maps in their own order: of it are made
    ``rss B`` with the real maps times ``|scale|`` and ``shift`` added.  Held is
    the inverse ``M`` of its factor, in bfloat16: ``M^T M`` stays positive whatever
    that rounds.  The complex maps are first in it, seen from the phase of
    ``scale``, the amplitude, then ``reals`` real ones, of which there are no
    imaginary parts: so the factor's first block is that of the imaginary parts
    alone.  (runtime/series.h)

    With ``spectrum``, of k-space from its centre in the middle and one on average,
    it is ``M^T F^H (1 + SPREAD) / (spectrum + SPREAD) F M``.  Then the real maps are
    first in ``order``, as with the amplitude there the maps between the halves are
    rougher, and ``M`` is held for the imaginary parts besides."""

    #: In units of the mean density.  0.3 to 3 end the same fit within 0.1 points.
    SPREAD = 1.0

    _native = True
    _label = "within voxels"

    def __init__(
        self,
        shape: Sequence[int],
        B: torch.Tensor,
        order: Sequence[int],
        reals: int,
        scale: torch.Tensor,
        other: float,
        apart: Mapping[int, float] | None = None,
        rss: torch.Tensor | None = None,
        shift: float = 0.0,
        spectrum: torch.Tensor | None = None,
    ) -> None:
        self.ishape = self.oshape = tuple(shape)
        P, apart = len(order), apart or {}
        maps = P + len(apart)
        if (
            not 1 <= P <= _Within.MOST
            or not 0 <= reals <= P
            or not shape
            or min(shape) < 1
            or maps > min(8, shape[0])
            or sorted((*order, *apart)) != list(range(maps))
        ):
            raise ValueError("invalid voxel map layout")
        scale = scale.expand(self.ishape[1:]).resolve_conj().resolve_neg().contiguous()
        _check_voxel_input(scale, torch.complex64, B.device, scale.numel())
        if rss is not None:
            _check_voxel_input(rss, torch.float32, B.device, scale.numel())
        last = max(order)
        _check_voxel_input(
            B, torch.float32, B.device, scale.numel() * (last + 1) * (last + 2) // 2
        )
        problem = _Within(voxels=scale.numel(), pages=shape[0], count=P, reals=reals)
        problem.maps, problem.shift, problem.other = P + len(apart), shift, other
        problem.scale = scale.data_ptr()
        problem.order[:P] = list(order)
        pairs = [sorted((order[i], order[j])) for i in range(P) for j in range(i + 1)]
        for k, (low, high) in enumerate(pairs):
            problem.at[k] = high * (high + 1) // 2 + low
        for m, size in apart.items():
            problem.apart[m] = size
        if rss is not None:
            problem.rss = rss.data_ptr()
        half = {"dtype": torch.bfloat16, "device": B.device}
        self.filter, held = None, P * (P + 1) // 2
        if spectrum is not None:
            alone = (1, *self.ishape[1:])
            weight = (1 + self.SPREAD) / (spectrum + self.SPREAD)
            F = _centred(alone, len(alone) - 1)
            self.filter = F.H @ Diagonal(weight.view(alone), alone) @ F
            problem.part, held = (
                _Within.THERE,
                held + (P - reals) * (P - reals + 1) // 2,
            )
        self.factor = torch.empty((held, *self.ishape[1:]), **half)
        _run_within("factor", B, self.factor, problem, scale, rss)
        problem.factor, problem.rss = self.factor.data_ptr(), None
        self.scale, self.problem = scale, problem
        if self.filter is not None:
            self.back = _Within.from_buffer_copy(problem)
            self.back.part = _Within.BACK

    @property
    def H(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        x = x.resolve_conj().resolve_neg().contiguous()
        _check_voxel_input(
            x, torch.complex64, self.factor.device, math.prod(self.ishape)
        )
        if tuple(x.shape) != self.ishape:
            raise ValueError("unexpected voxel input shape")
        out = torch.empty_like(x)
        _run_within("within", x, out, self.problem, self.scale, self.factor)
        if self.filter is not None:
            self._filtered(out, out)
            _run_within("within", out, out, self.back, self.scale, self.factor)
        return out

    def _filtered(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for m in self.problem.order[: self.problem.count]:
            to = out[m : m + 1]
            y = _apply._run(self.filter, x[m : m + 1], out=to)
            if y.data_ptr() != to.data_ptr():
                to.copy_(y)
        return out

    def _as_steps(self, program, x: int, y: int) -> None:
        if self.factor.device != program.device:
            raise ValueError("voxel factors and solver must share a device")
        self._half(program, self.problem, x, y)
        if self.filter is not None:
            program.host(self._filtered, y, y, "transforms of single maps", self)
            self._half(program, self.back, y, y)

    def _record_stream(self, stream):
        self.factor.record_stream(stream)
        self.scale.record_stream(stream)

    def _half(self, program, problem: _Within, x: int, y: int) -> None:
        run, stream = _voxel_pass("within", self.factor.device)
        words = [0, 0, 0, 0, ctypes.addressof(problem), *stream]
        program.call(ctypes.cast(run, ctypes.c_void_p), words, 2, x, y, keep=self)

    def _name(self) -> str:
        return "Voxelwise"


def around(precond, J: LinearOperator, lam: float):
    """``precond`` for a Gauss-Newton step with derivative ``J``, or None."""
    if isinstance(precond, Circulant):
        return precond._around(J, lam)
    return precond


#: Iterations of ADMM from which on ``chosen`` pays: it costs a few products.
_LEAST = 10

#: Entries of an image below which its products take no time worth saving.
_SMALL = 1 << 12


def held(normal, b: torch.Tensor, once: bool = True) -> int:
    """Bytes that ``chosen`` keeps for ``normal`` at most (half of it if its basis is
    real), from the shapes alone, and 0 where it makes nothing."""
    from ._nufft import NUFFT

    if not isinstance(normal, LinearOperator) or live(normal):
        return 0
    if not b.is_complex() or b.numel() < _SMALL:
        return 0
    _, each = _items(normal)
    terms = _terms(each[0][1])
    factors = [getattr(f, "op", f) for f in terms[0][1]._factors()]
    basis = _couples(factors)
    if not basis and len(terms) == 1:
        if not any(isinstance(f, Pad | NUFFT) for f in factors):
            return 0
    wide = each[0][1].ishape[0] + 1 if basis else 1
    return wide * b.nbytes // (2 if once else 1)


def chosen(
    normal, b: torch.Tensor, device, iters: int = _LEAST, once: bool = True
) -> Circulant | None:
    """The preconditioner for ADMM's linear solves where nobody asks for one: data
    off the grid, or the coefficients of a basis, whose systems take several steps
    each.  Cartesian data without a basis are solved in one or two either way.  Not
    where its memory counts: it is half an image without a basis, next to a Toeplitz
    function of several.  Unless it is for ``once``, for one rho, that comes twice,
    and the part that knows no rho stays with ``normal``."""
    size = held(normal, b, once) if iters >= _LEAST else 0
    if not size:
        return None
    device = torch.device(device)
    if not once and (device, "circulant") in normal._kept:
        return normal._kept[device, "circulant"]
    # What stays, and what it is made with before the solver has any arrays.
    free = _stream.budget(device)
    if size > _stream.spare(device) // 8 or size + 4 * b.nbytes > free // 2:
        return None
    if _device(normal, None).type != device.type:
        return None  # weights that are streamed to the card
    try:
        with outside_transforms():
            made = Circulant._of_normal(normal)
    except (ValueError, NotImplementedError):
        made = None
    if not once:
        normal._kept[device, "circulant"] = made
    elif made is not None:
        made.once = True
    return made


class CGPlan(NamedTuple):
    """For one call with the given encoding, right side, shift and iteration cap.

    Eligible means automatic selection passed all guards and built a
    Jacobi or circulant preconditioner. Explicit choices pass through
    without a claim about their use.
    """

    normal: LinearOperator
    precond: Circulant | LinearOperator | None
    eligible: bool
    reason: str


def _direct_encoding(encoding, normal, *, allow_basis=False, kinds=("cpu",)):
    """A direct forward NUFFT, optionally after coils, with its actual adjoint.
    ``kinds``: of devices that may hold its inputs."""
    from ._nufft import NUFFT

    if type(encoding) not in (NUFFT, _Compose):
        return False
    factors = encoding._factors()
    if tuple(map(type, factors)) not in ((NUFFT,), (NUFFT, Coils)):
        return False
    transform = factors[0]
    if transform.adjoint or transform.toeplitz:
        return False
    shape = transform.spatial
    if transform.basis is not None:
        # A basis adds a coefficient axis. A scalar image Jacobi
        # preconditioner cannot assume that those coefficients decouple.
        if not allow_basis:
            return False
        shape = (transform.basis.shape[0], *shape)
    if encoding.ishape != shape:
        return False
    # In particular, never infer positivity from a square shape or a
    # Hermitian flag. A stored approximation need not have the same sign.
    if not _paired(factors, normal):
        return False
    tensors = [transform.traj, *(f.weights for f in factors if f.weights is not None)]
    if transform.basis is not None:
        tensors.append(transform.basis)
    return all(
        t.device.type in kinds
        and t.dtype in (torch.float32, torch.complex64)
        and bool(torch.isfinite(t).all())
        for t in tensors
    )


def _paired(factors, normal):
    parts = normal._factors()
    n = len(factors)
    return len(parts) == 2 * n and all(
        same(f, parts[n + i]) and adjoint_pair(parts[n - i - 1], f)
        for i, f in enumerate(factors)
    )


def _cartesian(factors, normal, b, lam):
    """Jacobi for a full spatial FFT between fixed coils and sample weights."""

    def decline(reason):
        return CGPlan(normal, None, False, reason)

    mask, transform, coils = factors
    if transform.axes != tuple(range(1, len(b.shape) + 1)) or not _paired(
        factors, normal
    ):
        return decline("need all spatial FFT axes and the paired Cartesian normal")
    if b.numel() < _SMALL or not coils.oshape[0]:
        return decline("too small for Cartesian setup")
    # Keep one real inverse image. Build from one coil at a time in double.
    if b.nbytes > _stream.spare(b.device) // 4 or 16 * b.nbytes > _stream.budget(
        b.device
    ):
        return decline("insufficient memory for Jacobi setup")
    for op in (mask, coils):
        w = as_given(op)
        if (
            w.device != b.device
            or w.dtype not in (torch.float32, torch.complex64)
            or w.layout != torch.strided
            or op.pairs
            or op._rounded
            or tracked(w)
            or getattr(op, "_rewritten", False)
        ):
            return decline("need fixed full-precision CPU factors")
    if not 0 < float(b.norm()) < math.inf:
        return decline("need a finite, nonzero right side norm")
    # Every entry of a unitary spatial FFT has squared modulus 1/n.
    # diag(C.H F.H D.H D F C) = sum_c |C_c|² mean(|D_c|²).
    weights = as_given(mask).expand(mask.oshape)
    maps = as_given(coils).expand(coils.oshape)
    diag = torch.full_like(b, lam, dtype=torch.float64)

    def power(x):
        squared = x.real.double().square_()
        if x.is_complex():
            z = x.imag.double()
            squared.addcmul_(z, z)
        return squared

    shared = power(weights[0]).mean() if weights.stride(0) == 0 else None
    for w, c in zip(weights, maps, strict=True):
        scale = shared if shared is not None else power(w).mean()
        diag.add_(power(c).mul_(scale))
    low, high = map(float, torch.aminmax(diag))
    bounds = torch.finfo(torch.float32)
    if not (bounds.tiny <= low <= high <= 1 / bounds.tiny):
        return decline("unsafe Jacobi diagonal or inverse range")
    if high / low < _LEAST:
        return decline("small shifted diagonal spread")
    inverse = Diagonal(diag.reciprocal_().float())
    return CGPlan(
        normal,
        inverse,
        True,
        f"Cartesian Jacobi, shifted diagonal spread {high / low:.3g}",
    )


def cg_plan(encoding, b, *, lam, iters, precond=None, top=None) -> CGPlan:
    """Choose only the preconditioner of a shifted CPU CG solve, on request.

    Pass precond="auto" to consider Jacobi for Cartesian SENSE, or
    circulant for a direct NUFFT with an existing scale estimate top.
    Pass plan.normal and plan.precond to cg with the same lam, iters and
    fixed inputs. A declined request sets plan.precond to None and
    records a reason. The circulant is consumed during one solve.
    The encoding supplies the normal. The argument for a unique solution
    is for exact adjoint pairs with positive shift. It does not certify
    rounding, convergence or finite-step agreement.
    """
    if not isinstance(encoding, LinearOperator):
        raise TypeError("expected a linear encoding")
    normal = encoding.N
    if not isinstance(precond, str):
        return CGPlan(normal, precond, False, "caller choice")
    if precond != "auto":
        raise ValueError("the only automatic CG preconditioner request is 'auto'")

    def decline(reason):
        return CGPlan(normal, None, False, reason)

    bounds = torch.finfo(torch.float32)
    if type(lam) not in (float, int) or not bounds.tiny <= lam <= bounds.max:
        return decline("need a positive normal-range FP32 shift")
    if (
        b.device.type != "cpu"
        or b.layout != torch.strided
        or b.dtype != torch.complex64
        or tuple(b.shape) != encoding.ishape
    ):
        return decline("need one complex64 CPU image")
    if tracked(b) or live(encoding) or live(normal):
        return decline("need fixed inputs")
    factors = encoding._factors()
    if type(encoding) is _Compose and tuple(map(type, factors)) in (
        (Sampling, FFT, Coils),
        (Diagonal, FFT, Coils),
    ):
        if not isinstance(iters, int) or iters < _LEAST:
            return decline("short solve")
        return _cartesian(factors, normal, b, lam)
    if type(top) not in (float, int) or not bounds.tiny <= top <= bounds.max:
        return decline("need an existing positive normal-range FP32 scale")
    if not isinstance(iters, int) or iters < _LEAST or lam >= top * (_LEAST**-2):
        return decline("short solve or small estimated spread")
    if not _direct_encoding(encoding, normal):
        return decline("need a direct CPU NUFFT and its paired adjoint")
    if not held(normal, b):
        return decline("too small or unsupported structure")
    if not 0 < float(b.norm()) < math.inf:
        return decline("need a finite, nonzero right side norm")
    made = chosen(normal, b, b.device, iters)
    if made is None:
        return decline("circulant unavailable under setup or memory guards")
    # Scalar frequencies only. _Bound.set adds the shift, clamps below by
    # this floor, then inverts. Keep both extremes in the FP32 normal range.
    if not (
        math.isfinite(float(made.spectrum.amin()))
        and made.floor * made.largest >= bounds.tiny
        and made.largest + lam <= 1 / bounds.tiny
    ):
        return decline("unsafe scalar spectrum or inverse range")
    return CGPlan(normal, made, True, "shifted direct normal with circulant")


def bind(precond, G, like: torch.Tensor):
    """``precond`` for one linear system on images like ``like``: its ``op``,
    and ``set(rho, lam)`` to be called before that is used.  Or None."""
    if precond is None or isinstance(precond, _Bound | _Fixed):
        return precond
    if isinstance(precond, Circulant):
        return precond._bind(G, like)
    if isinstance(precond, LinearOperator):
        return _Fixed(precond, like)
    raise TypeError(
        "a preconditioner is mr.Circulant(A), or a positive definite operator "
        f"from the image to itself, not {type(precond).__name__}"
    )


# --- a signal model's derivative ---------------------------------------------------


def _orthonormal(w: torch.Tensor, real: int, eps: float, scale=None):
    """For matrices ``w (outputs, inputs, *spatial)`` whose first ``real``
    inputs are real numbers (times ``scale``, if given) and whose last, if any
    more, is complex: ``S`` with ``S S^T = (Re(w^H w) + eps)^-1`` as real
    matrices, and the mean over voxels of ``w S (w S)^H``, for a trace of one.

    Eliminating the complex input first leaves its block a multiple of the
    identity on real and imaginary parts, so ``S`` acts on complex numbers: a
    ``Mix`` next to a ``RealPart``."""
    rows, columns = w.shape[:2]
    if columns - real not in (0, 1):
        raise ValueError("a derivative by more than one complex amplitude")
    flat = w.flatten(2)
    S = w.new_zeros((columns, columns, flat.shape[2]), dtype=torch.complex64)
    mean = torch.zeros((rows, rows), dtype=torch.complex128, device=w.device)
    eye = torch.eye(real, dtype=torch.float64, device=w.device)
    chunk = _chunk(columns, w.device)
    for at in range(0, flat.shape[2], chunk):
        part = slice(at, at + chunk)
        v = flat[..., part].permute(2, 0, 1).to(torch.complex128)
        if scale is not None:
            v[..., :real] *= scale.reshape(-1, 1, 1)[part]
        p = v[..., :real]
        G = (p.mH @ p).real + eps * eye
        s = torch.zeros((len(v), columns, columns), dtype=v.dtype, device=w.device)
        if columns > real:
            a = v[..., real]
            size = (a.abs().square().sum(1) + eps).sqrt()
            g = (a.conj()[:, None] @ p)[:, 0] / size[:, None]
            G -= (g.conj()[:, :, None] * g[:, None]).real
        # Rounding can leave a voxel without signal just short of positive.
        L = torch.linalg.cholesky_ex(G)[0]
        inv = torch.linalg.solve_triangular(L, eye.expand_as(L), upper=False).mT
        s[:, :real, :real] = inv
        if columns > real:
            s[:, real, :real] = -(g[:, None] @ inv.to(v.dtype))[:, 0] / size[:, None]
            s[:, real, real] = 1.0 / size
        u = v @ s
        mean += (u.conj()[:, :, None] * u[:, None]).sum((0, 3))
        S[..., part] = s.permute(1, 2, 0).to(S.dtype)
    trace = mean.diagonal().real.sum().clamp(min=1e-300)
    return S.reshape(columns, columns, *w.shape[2:]), mean / trace


# --- the spectrum -----------------------------------------------------------------


def _centred(shape, ndim: int) -> FFT:
    rank = len(shape)
    return FFT(shape, axes=tuple(range(rank - ndim, rank)), centred=True)


def _type(f) -> type:
    """What kind of operator a factor is, adjoint or not."""
    return type(getattr(f, "op", f))


def _terms(N: LinearOperator) -> list[tuple[complex, LinearOperator]]:
    """The frequency sets that a Toeplitz function was split into, or ``N`` alone,
    each less a number in front of it."""
    first, *rest = N._factors()
    if isinstance(first, _Scale) and rest:
        return [(first.value * a, t) for a, t in _terms(_product(rest))]
    if isinstance(first, _Block) and not rest:
        if first.iaxis is None and first.oaxis is None:
            return first.terms
    return [(1.0, N)]


def _items(N: LinearOperator):
    """The layout of images as items in front of ``N``, or None, and what acts on
    each of these with its factor, or on all of them at once."""
    first, *rest = N._factors()
    if isinstance(first, _Scale) and rest:
        layout, each = _items(_product(rest))
        return layout, [(first.value * a, t) for a, t in each]
    core = [first, *rest]
    tail = [f for f in core if isinstance(f, _MOVES)]
    core = [f for f in core if not isinstance(f, _MOVES)]
    tail = tail[len(tail) // 2 :]  # the other half undoes it
    if not core or tail != N._factors()[len(tail) + len(core) :]:
        return None, [(1.0, N)]
    block = core[0]
    apart = len(core) == 1 and isinstance(block, _Block) and block.inew and block.onew
    each = block.terms if apart else [(1.0, _product(core))]
    return _product(tail) if tail else None, each


def _of_normal(N: LinearOperator) -> tuple[torch.Tensor, bool, int] | None:
    """``_of_encoding`` from ``A^H A`` alone, with coarse maps."""
    from ._nufft import NUFFT, _Ramp

    last = _terms(N)[0][1]._factors()[-1]
    maps = last if isinstance(last, Coils | CoilKernels) else None
    inside = N if maps is None else _between(maps, N)
    rest = [] if inside is None else _terms(inside)[0][1]._factors()
    # And nothing laid out anew.  A NUFFT where its normal operator is two of them.
    plain = Pad, FFT, NUFFT, Diagonal, Mix, Ramp
    if not rest or not all(issubclass(_type(f), plain) for f in rest):
        return None
    if _type(rest[-1]) not in (Pad, FFT, NUFFT, Ramp, _Ramp):
        return None  # a phase in the image, such as off-resonance
    shape = tuple(N.ishape)
    ndim, coupled = _spatial_axes(rest), _couples(rest)
    if ndim > len(shape) - coupled or (coupled and ndim != len(shape) - 1):
        return None
    if maps is not None:
        inside = added([(a, _one_coil(t)) for a, t in _terms(inside)])
    coarse = _coarse(shape[-ndim:])
    return *_spectrum(inside, maps, shape, ndim, coupled, coarse), ndim


def _between(maps, N: LinearOperator) -> LinearOperator | None:
    """``E^H E`` out of ``S^H E^H E S``, for every frequency set."""
    name = "kernels" if isinstance(maps, CoilKernels) else "weights"
    held, terms = getattr(maps, name), []
    for scale, t in _terms(N):
        factors = t._factors()
        ends = [getattr(factors[0], "op", None), factors[-1]]
        same = [type(e) is type(maps) and getattr(e, name) is held for e in ends]
        if len(factors) < 3 or not all(same):
            return None
        terms.append((scale, _product(factors[1:-1])))
    return added(terms)


def _of_encoding(factors, shape, A=None) -> tuple[torch.Tensor, bool, int]:
    """The spectrum of one encoding, whether it couples the axis in front, and
    the number of spatial axes.  ``A``: the product of ``factors``, whose own
    normal operator then serves."""
    maps = factors[-1] if isinstance(factors[-1], Coils) else None
    rest = factors[:-1] if maps is not None else factors
    if not rest:
        raise ValueError("maps alone have no transform to approximate")
    ndim = _spatial_axes(rest)
    N = _product(rest).N if A is None or maps is None else _within(A.N, rest, maps)
    if maps is not None:
        N = _one_coil(N)
    spectrum, coupled = _spectrum(N, maps, shape, ndim, _couples(rest))
    return spectrum, coupled, ndim


def _within(N: LinearOperator, rest, maps) -> LinearOperator:
    """``E^H E`` out of ``S^H E^H E S``, which a solver holds anyway: a second
    one would hold the Toeplitz function again."""
    inside = _between(maps, N)
    if inside is not None and inside.ishape == maps.oshape:
        return inside
    return _product(rest).N


def _one_coil(N: LinearOperator) -> LinearOperator:
    """The same operator on one coil, where every factor takes the coils side
    by side: they all see the same, and only one is asked."""
    build = []
    for f in reversed(N._factors()):
        got = _restrict(f, True)
        if got is None or not got[0]:
            return N
        build.append(got[1])
    return _product([b(1, lambda w: w[:1]) for b in reversed(build)])


def _spatial_axes(factors) -> int:
    """How many of the last axes are transformed.  A stack of stars has them
    in two factors."""
    ndim = 0
    for f in factors:
        if isinstance(f, FFT):
            ndim = max(ndim, len(f.ishape) - min(f.axes))
        elif hasattr(f, "spatial"):
            ndim = max(ndim, len(f.spatial))
    if not ndim:
        raise ValueError("there is no FFT or NUFFT in the encoding")
    return ndim


def _couples(factors) -> bool:
    """Whether the encoding may mix the axes in front of the spatial ones."""
    return any(
        isinstance(f, Mix) or getattr(f, "basis", None) is not None for f in factors
    )


def _upper(k: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and column of every entry of a packed upper triangle (``Mix``)."""
    pairs = [(a, b) for b in range(k) for a in range(b + 1)]
    i, j = torch.tensor(pairs, device=device).T
    return i, j


def _unpacked(q: torch.Tensor, k: int, i, j) -> torch.Tensor:
    """Hermitian matrices ``(count, k, k)`` of packed ones ``(entries, count)``."""
    Q = torch.empty((q.shape[1], k, k), dtype=q.dtype, device=q.device)
    Q[:, j, i] = q.T.conj()
    Q[:, i, j] = q.T
    return Q


def _symbol(g: LinearOperator, shape, ndim: int, device) -> torch.Tensor:
    """The eigenvalues of ``g.N`` where that is invariant to shifts, from its answer
    to one voxel.  Along the axes in front, the diagonal stands for the operator."""
    if type(g) is Gradient:  # |exp(i 2 pi k / n) - 1|^2 along each axis
        spatial = shape[len(shape) - ndim :]
        out = torch.zeros(spatial, device=device, dtype=torch.float32)
        for axis, scale in zip(g.axes, g.scales, strict=True):
            d = axis - len(shape)
            if d < -ndim:
                out += 2 * scale**2 * (shape[axis] > 1)
                continue
            n = shape[axis]
            k = torch.arange(n, device=device, dtype=torch.float32) - n // 2
            line = 2 * scale**2 * (1 - torch.cos(2 * math.pi / n * k))
            out += line.reshape(-1, *(1,) * (-1 - d))
        return out
    middle = tuple(n // 2 for n in shape)
    x = torch.zeros(shape, dtype=torch.complex64, device=device)
    x[middle] = 1.0
    x = g.N(x)[middle[: len(shape) - ndim]].clone()
    dims = tuple(range(-ndim, 0))
    x = torch.fft.ifftshift(x, dim=dims)
    x = _transform_(x, ndim).real.clamp(min=0.0)
    return torch.fft.fftshift(x, dim=dims)


def _coarse(spatial) -> int:
    """Voxels on a side taken as one for the maps' autocorrelation where the
    preconditioner serves one solve: with 4 it is 1e-3 off, and no solve took
    another step (128 x 128, a tenth and a thousandth of the largest eigenvalue)."""
    fits = [f for f in (4, 2) if all(n % f == 0 and n >= 8 * f for n in spatial)]
    return fits[0] if fits else 1


def _correlation(maps, spatial, device, coarse: int, against: int | None = None):
    """The autocorrelation of the coil maps, as a function that gives the part for
    some planes and one corner (``_spectrum``).  ``against``: that of the maps of
    the coefficients up to this one with its own.

    In full it comes from the maps' power on the even and odd frequencies of the
    doubled grid, a set at a time, and these take ``2^d`` images.  Maps are smooth,
    and so is this but for a kink at zero displacement: ``coarse`` voxels on a side
    are taken as one, and it is interpolated between, with zero on its own grid."""
    ndim, voxels = len(spatial), math.prod(spatial)
    corners = list(itertools.product((0, 1), repeat=ndim))

    def powers(f: torch.Tensor) -> torch.Tensor:
        """Of transformed maps, which it may write over."""
        if against is None:
            return f.abs().square_()
        return f[: against + 1].conj() * f[against]

    if coarse == 1:
        ramps = [
            torch.arange(n, device=device, dtype=torch.float32) / n for n in spatial
        ]

        def phase(bits) -> torch.Tensor:
            """exp(-i pi bits . x / n)"""
            angle = torch.zeros((1,) * ndim, device=device, dtype=torch.float32)
            for d, (bit, r) in enumerate(zip(bits, ramps, strict=True)):
                if bit:
                    angle = angle - math.pi * r.reshape(-1, *(1,) * (ndim - 1 - d))
            return torch.polar(torch.ones_like(angle), angle)

        # Less the phase that tells the corners apart.
        sets = []
        for bits in corners:
            turn = phase(bits)
            power = 0.0
            for c in _each_map(maps, spatial, device):
                power = power + powers(_transform(c * turn, ndim))
            power = _transform(power.to(torch.complex64), ndim)
            sets.append(power.mul_(turn / (len(corners) * voxels**2)))
        del power

        def planes(corner, start: int, count: int) -> torch.Tensor:
            out = 0.0
            for bits, part in zip(corners, sets, strict=True):
                sign = (-1) ** sum(p * q for p, q in zip(bits, corner, strict=True))
                out = out + sign * part.narrow(-ndim, start, count)
            return out

        return planes

    small, dims = [n // coarse for n in spatial], tuple(range(-ndim, 0))
    twice, power, seen, there = [2 * n for n in small], 0.0, 0.0, 0.0
    for c in _each_map(maps, spatial, device):
        there += float(torch.linalg.vector_norm(c)) ** 2
        for d, n in zip(dims, small, strict=True):
            c = c.unflatten(d, (n, coarse)).mean(d % c.dim() + 1)
        seen += float(torch.linalg.vector_norm(c)) ** 2 * coarse**ndim
        power = power + powers(torch.fft.fftn(c, s=twice, dim=dims))
    if seen < 0.95 * there:  # not smooth after all
        del power
        return _correlation(maps, spatial, device, 1, against)
    whole = torch.fft.fftn(power, dim=dims).div_(math.prod(twice) * math.prod(small))
    del power

    def planes(corner, start: int, count: int) -> torch.Tensor:
        out = whole
        for d, n, bit in zip(dims, spatial, corner, strict=True):
            first, number = (start, count) if d == -ndim else (0, n)
            at = torch.arange(first, first + number, device=device) + bit * n
            low = at // coarse
            share = (at % coarse / coarse).reshape(-1, *(1,) * (-1 - d))
            high = out.index_select(d, (low + 1) % (2 * n // coarse))
            out = torch.lerp(out.index_select(d, low), high, share.to(high.dtype))
        return out

    return planes


def _spectrum(
    N, maps, shape, ndim, coupled, coarse: int = 1
) -> tuple[torch.Tensor, bool]:
    """``diag(F A^H A F^H)`` for ``A = E @ maps`` and the unitary transform F,
    given ``N = E^H E``, invariant to shifts; centred, as ``FFT`` orders it.
    With coupled coefficients, that diagonal for every pair of them, packed.

    With h the kernel of N and a the maps' autocorrelation, both at every
    displacement between two voxels, that is the transform of h a, wrapped
    onto the image's grid.  h comes from N's answers to voxels at the corners
    of the image, each of which sees the displacements of one sign per axis,
    and a from ``_correlation``.  Nothing is larger than the image."""
    spatial, lead = shape[len(shape) - ndim :], shape[: len(shape) - ndim]
    device = _device(N, maps)
    corners = list(itertools.product((0, 1), repeat=ndim))
    if coupled and len(lead) != 1:
        raise ValueError(
            "a preconditioner across several extra axes with bases is not implemented"
        )
    k = lead[0] if coupled else 1
    coupled = coupled and k > 1

    def answers(b: int) -> Iterator[torch.Tensor]:
        """For every corner, h from coefficient b to the coefficients up to b,
        or, uncoupled, along the axes in front; by displacement modulo n,
        less one along the axes the corner is at the end of."""
        slots = N.ishape[0] if maps is not None else 1
        for at in range(0, len(corners), slots):
            some = corners[at : at + slots]
            x = torch.zeros(N.ishape, dtype=torch.complex64, device=device)
            for s, corner in enumerate(some):
                voxel = tuple(c * (n - 1) for c, n in zip(corner, spatial, strict=True))
                v = x[s] if maps is not None else x
                v[(b if coupled else ..., *voxel)] = 1.0
            y = N(x)
            del x
            for s in range(len(some)):
                h = y[s] if maps is not None else y
                yield h[: b + 1] if coupled else h

    # Maps that differ from one coefficient to the next, such as those of slices.
    apart = coupled and maps is not None and _lead(maps, ndim) > 1
    near = None if apart else _correlation(maps, spatial, device, coarse)

    # Coefficients one at a time: only the answer itself holds all of them.
    entries, volume = k * (k + 1) // 2, (-1, *spatial)
    dims = tuple(range(-ndim, 0))
    out, size = None, 0.0
    for b in range(k):
        wrapped = None
        if apart:
            near = _correlation(maps, spatial, device, coarse, b)
        for corner, h in zip(corners, answers(b), strict=True):
            for at in range(0, spatial[0], _PLANES):
                # h is of displacements less one where the corner is at the end;
                # a is zero for the one that then comes round.
                some = min(_PLANES, spatial[0] - at)
                a = near(corner, at, some)
                turned = (
                    torch.arange(at, at + some, device=device) - corner[0]
                ) % spatial[0]
                one = h.index_select(-ndim, turned)
                axes = [d for d, c in zip(dims[1:], corner[1:], strict=True) if c]
                one = torch.roll(one, [1] * len(axes), axes) if axes else one
                if wrapped is None:
                    both = torch.broadcast_shapes(h.shape[:-ndim], a.shape[:-ndim])
                    wrapped = torch.zeros(
                        (*both, *spatial), dtype=h.dtype, device=device
                    )
                wrapped.narrow(-ndim, at, some).addcmul_(one, a)
            del h, a, one
        for one in wrapped.reshape(volume):
            one.copy_(torch.fft.fftshift(_transform_(one, ndim), dim=dims))
        q = wrapped
        if not coupled:
            return q.real.clamp_(min=0.0).contiguous(), False
        # A real basis has a real spectrum: held as one until an entry is not.
        size = max(size, float(q.real.abs().max()))
        real = float(q.imag.abs().max()) < 1e-5 * size
        if out is None:
            kind = q.real.dtype if real else q.dtype
            out = torch.empty((entries, *spatial), dtype=kind, device=device)
        elif not real and not out.is_complex():
            out = out.to(q.dtype)
        rows = out[b * (b + 1) // 2 : (b + 1) * (b + 2) // 2]
        rows.copy_(q if out.is_complex() else q.real)
        del wrapped, q, one
    return out, True


def _device(N, maps) -> torch.device:
    """Where the encoding runs."""
    first = _terms(_items(N)[1][0][1])[0][1]
    for f in (*first._factors(), *([maps] if maps is not None else [])):
        for name in ("traj", "positions", "weights"):
            v = getattr(f, name, None)
            if isinstance(v, torch.Tensor):
                return v.device
    return torch.device("cpu")


def _lead(maps, ndim: int) -> int:
    """How many images in front of the spatial axes have maps of their own."""
    if type(maps) is Served:  # several neighbours share one: `_each_map` repeats it
        return math.prod(maps.ishape[:-ndim]) if maps.weights.shape[1] > 1 else 1
    if type(maps) is not Coils:
        return 1
    return math.prod(maps.weights.shape[1 : -ndim - bool(maps.pairs)])


def _each_map(maps, spatial, device):
    """The coil maps one at a time, over the spatial axes (and what they vary
    along in front of those)."""
    if maps is None:
        yield torch.ones(spatial, dtype=torch.complex64, device=device)
        return
    if type(maps) is Coils:
        for w in maps.weights:
            w = w.to(device)
            if maps.pairs:
                w = torch.view_as_complex(w.float().contiguous())
            yield w.to(torch.complex64)
        return
    if isinstance(maps, CoilKernels):
        scale = None if maps.scale is None else maps.scale.to(device)
        for k in maps.kernels:
            yield kernels_to_maps(
                k.to(device),
                maps.spatial,
                oversampling=maps.oversampling,
                scale=scale,
            )
        return
    ones = torch.ones(maps.ishape, dtype=torch.complex64, device=device)
    yield from maps(ones)
