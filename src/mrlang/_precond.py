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

import itertools
import math
from collections.abc import Iterator, Sequence

import torch

from ._algebra import _Block
from ._coils import CoilKernels, kernels_to_maps
from ._linop import FFT, Coils, Diagonal, LinearOperator, Mix, RealPart, _product
from ._shape import Permute, Reshape
from ._stream import _restrict

#: Matrices inverted at a time.
_CHUNK = 1 << 14

#: Added to a circulant that stands for a model's derivative as well, relative
#: to its mean: voxels differ more than one circulant can say.  Between 0.3
#: and 1 the number of steps hardly changes.
_SPREAD = 0.5


def _transform(x: torch.Tensor, ndim: int) -> torch.Tensor:
    return torch.fft.fftn(x, dim=tuple(range(-ndim, 0)))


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
        seen = torch.zeros(c.shape[1:], device=w.device)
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
                s = _symbol(g.N, c.ishape, c.ndim, device)
                self.symbol = s if self.symbol is None else self.symbol.add_(s)
        self.weights = torch.empty_like(self.spectrum)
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
        for at in range(0, flat.shape[1], _CHUNK):
            part = slice(at, at + _CHUNK)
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


def around(precond, J: LinearOperator, lam: float):
    """``precond`` for a Gauss-Newton step with derivative ``J``, or None."""
    if isinstance(precond, Circulant):
        return precond._around(J, lam)
    return precond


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
    for at in range(0, flat.shape[2], _CHUNK):
        part = slice(at, at + _CHUNK)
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


def _of_encoding(factors, shape, A=None) -> tuple[torch.Tensor, bool, int]:
    """The spectrum of one encoding, whether it couples the axis in front, and
    the number of spatial axes.  ``A``: the product of ``factors``, whose own
    normal operator then serves."""
    maps = factors[-1] if isinstance(factors[-1], Coils) else None
    rest = factors[:-1] if maps is not None else factors
    if not rest:
        raise ValueError("maps alone have no transform to approximate")
    ndim = _spatial_axes(rest)
    N = _product(rest).N if A is None or maps is None else _within(A.N, rest)
    if maps is not None:
        N = _one_coil(N)
    spectrum, coupled = _spectrum(N, maps, shape, ndim, _couples(rest))
    return spectrum, coupled, ndim


def _within(N: LinearOperator, rest) -> LinearOperator:
    """``E^H E`` out of ``S^H E^H E S``, which a solver holds anyway: a second
    one would hold the Toeplitz function again."""
    first, *core, last = N._factors()
    if isinstance(last, Coils) and isinstance(getattr(first, "op", None), Coils):
        if core and core[-1].ishape == last.oshape:
            return _product(core)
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


def _symbol(N: LinearOperator, shape, ndim: int, device) -> torch.Tensor:
    """The eigenvalues of a shift-invariant operator, from its answer to one
    voxel.  Along the axes in front, the diagonal stands for the operator."""
    middle = tuple(n // 2 for n in shape)
    x = torch.zeros(shape, dtype=torch.complex64, device=device)
    x[middle] = 1.0
    y = N(x)[middle[: len(shape) - ndim]]
    dims = tuple(range(-ndim, 0))
    s = _transform(torch.fft.ifftshift(y, dim=dims), ndim).real
    return torch.fft.fftshift(s, dim=dims).clamp_(min=0.0)


def _spectrum(N, maps, shape, ndim, coupled) -> tuple[torch.Tensor, bool]:
    """``diag(F A^H A F^H)`` for ``A = E @ maps`` and the unitary transform F,
    given ``N = E^H E``, invariant to shifts; centred, as ``FFT`` orders it.
    With coupled coefficients, that diagonal for every pair of them, packed.

    With h the kernel of N and a the maps' autocorrelation, both at every
    displacement between two voxels, that is the transform of h a, wrapped
    onto the image's grid.  h comes from N's answers to voxels at the corners
    of the image, each of which sees the displacements of one sign per axis,
    and a from the maps' power on the even and odd frequencies of the doubled
    grid, a set at a time.  Nothing is larger than the image."""
    spatial, lead = shape[len(shape) - ndim :], shape[: len(shape) - ndim]
    voxels = math.prod(spatial)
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

    ramps = [torch.arange(n, device=device, dtype=torch.float32) / n for n in spatial]

    def phase(bits) -> torch.Tensor:
        """exp(-i pi bits . x / n)"""
        angle = torch.zeros((1,) * ndim, device=device)
        for d, (bit, r) in enumerate(zip(bits, ramps, strict=True)):
            if bit:
                angle = angle - math.pi * r.reshape(-1, *(1,) * (ndim - 1 - d))
        return torch.polar(torch.ones_like(angle), angle)

    # The autocorrelation, less the phase that tells the corners apart.
    sets = []
    for bits in corners:
        turn = phase(bits)
        power = 0.0
        for c in _each_map(maps, spatial, device):
            power = power + _transform(c * turn, ndim).abs().square_()
        sets.append(_transform(power.to(torch.complex64), ndim).mul_(turn))
        del power
    scale = 1.0 / (len(corners) * voxels**2)

    # Coefficients one at a time: only the answer itself holds all of them.
    entries, volume = k * (k + 1) // 2, (-1, *spatial)
    dims = tuple(range(-ndim, 0))
    out, size = None, 0.0
    for b in range(k):
        wrapped = None
        for corner, h in zip(corners, answers(b), strict=True):
            a = torch.zeros_like(sets[0])
            for bits, part in zip(corners, sets, strict=True):
                sign = (-1) ** sum(p * q for p, q in zip(bits, corner, strict=True))
                a.add_(part, alpha=sign)
            both = torch.broadcast_shapes(h.shape, a.shape)
            if wrapped is None:
                wrapped = torch.zeros(both, dtype=h.dtype, device=device)
            axes = [d - ndim for d, c in enumerate(corner) if c]
            flat = (v.expand(both).reshape(volume) for v in (wrapped, h, a))
            for total, one, by in zip(*flat, strict=True):
                one = torch.roll(one, [1] * len(axes), axes) if axes else one
                total.addcmul_(one, by)
            del h, a, one, by
        for total in wrapped.reshape(volume):
            total.copy_(torch.fft.fftshift(_transform(total, ndim), dim=dims))
        q = wrapped.mul_(scale)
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
        del wrapped, q, total
    return out, True


def _device(N, maps) -> torch.device:
    """Where the encoding runs."""
    for f in (*N._factors(), *([maps] if maps is not None else [])):
        for name in ("traj", "positions", "weights"):
            v = getattr(f, name, None)
            if isinstance(v, torch.Tensor):
                return v.device
    return torch.device("cpu")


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
