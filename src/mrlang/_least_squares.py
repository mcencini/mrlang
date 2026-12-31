"""Opt-in matrix-free least squares for fixed MRI encodings, where the data lie."""

from __future__ import annotations

import contextlib
import ctypes
import math
import weakref
from functools import partial
from typing import NamedTuple

import torch

from . import _call, _mix_solve, _native, _precond, _shifted, _solvers, _stream
from ._autograd import live, tracked
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Mix,
    Sampling,
    _Adjoint,
    _once,
    as_given,
)
from ._nufft import NUFFT


class LeastSquaresResult(NamedTuple):
    x: torch.Tensor
    method: str
    reason: str
    iterations: int
    converged: bool
    residual: float
    normal_residual: float
    initial_normal_residual: float
    forward_calls: int
    adjoint_calls: int
    state_bytes: int


def _sources(a):
    # as_given can construct a fresh view for a broadcast weight. Check
    # the underlying source without materializing its expanded tensor.
    for factor in a._factors():
        op = factor.op if type(factor) is _Adjoint else factor
        if type(op) is FFT:
            continue
        if type(op) is NUFFT:
            yield op.traj
            if op.weights is not None:
                yield op.weights
            if op.basis is not None:
                yield op.basis
            continue
        spread = vars(op).get("_spread")
        w = vars(op).get("weights")
        if spread is not None and (w is None or w is spread._full):
            yield spread.compact
        else:
            yield w


def _bindings(a):
    return tuple(weakref.ref(w) for w in _sources(a))


def _check_bindings(a, bindings):
    # A source write may have invalidated derived weights even when the
    # saved tensor itself has not changed. Refresh before comparing.
    # Live factors use saved input versions and a separate numerical
    # operator. Rebuilding the original in a no_grad backward pass would
    # replace its bindings and discard the trainable inputs.
    if not live(a):
        a._renew()
    current = tuple(_sources(a))
    if len(current) != len(bindings) or any(
        ref() is not w or w is None for ref, w in zip(bindings, current, strict=True)
    ):
        raise RuntimeError("encoding tensor replaced, construct a fresh operator")


class _DataSolution(torch.autograd.Function):
    """Derivative of the unique damped minimizer for a fixed encoding."""

    @staticmethod
    def forward(ctx, b, x, a, solve, *weights):
        ctx.a, ctx.solve = a, solve
        ctx.bindings = _bindings(a)
        ctx.save_for_backward(*weights)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        # Unpack before the solve to check saved weight versions.
        weights = ctx.saved_tensors
        _check_bindings(ctx.a, ctx.bindings)
        # A (Aᴴ A + d² I)⁻¹ = (A Aᴴ + d² I)⁻¹ A.
        grad = ctx.solve(ctx.a.H, g).x
        return (grad, None, None, None, *(None for _ in weights))

    @staticmethod
    def jvp(ctx, db, *_):
        return ctx.solve(ctx.a, db).x


def _validate(a, b, implicit, kinds=("cpu",)):
    """The weights that a derivative keeps.  ``kinds``: of devices for ``b``."""
    if not isinstance(a, LinearOperator) or not isinstance(b, torch.Tensor):
        raise TypeError("expected an encoding and a data tensor")
    if (
        b.device.type not in kinds
        or b.dtype != torch.complex64
        or b.layout != torch.strided
        or b.shape != a.oshape
        or not b.numel()
        or not math.prod(a.ishape)
    ):
        raise ValueError(
            "need complex64 data of the encoding output shape"
            f" in memory of {' or '.join(kinds)}"
        )
    if not isinstance(implicit, bool):
        raise TypeError("implicit must be a bool")
    if torch._C._are_functorch_transforms_active():
        raise ValueError("least squares does not support torch.func transforms")
    # Bind both products from one revision. Accessing a.H can otherwise
    # renew the operator after the native forward has already been bound.
    a._renew()
    if live(a) or (tracked(b) and not implicit):
        raise ValueError("least squares currently requires fixed operators and data")
    weights = []
    for factor in a._factors():
        op = factor.op if type(factor) is _Adjoint else factor
        if type(op) is FFT:
            continue
        if type(op) is NUFFT:
            # Backward solves with A.H. Verify the same direct pair in
            # either orientation and save all inputs used by the samples.
            sources = [v for v in (op.traj, op.weights, op.basis) if v is not None]
            if any(tracked(v) for v in sources):
                raise ValueError("need fixed trajectories, sample weights and basis")
            forward = op.H if op.adjoint else op
            if (
                op.traj is not forward.traj
                or op.weights is not forward.weights
                or op.basis is not forward.basis
            ):
                raise ValueError("need matching NUFFT inputs")
            # Verify the full coil expansion for a batched transform.
            encoding = (a.H if op.adjoint else a) if forward.batch else forward
            if forward.toeplitz or not _precond._direct_encoding(
                encoding, encoding.N, allow_basis=True, kinds=_shifted.KINDS
            ):
                raise ValueError("need a direct NUFFT with a verified paired adjoint")
            if implicit:
                weights.extend(sources)
            continue
        if type(op) is Mix and b.device.type == "cpu":
            # Shared factors come from the compact source, while a native
            # product may read a previously materialized broadcast. Refuse
            # a split view of the equation after either storage was edited.
            spread = vars(op).get("_spread")
            if (
                spread is not None
                and spread._full is not None
                and vars(op).get("weights", spread._full) is spread._full
                and not torch.equal(spread._full, spread.view())
            ):
                raise ValueError("broadcast Mix weights diverged, rebuild the encoding")
        if type(op) is Mix and op.packed:
            _check_packed(a, op)
        else:
            _shifted._structure(op)
        if implicit:
            weights.append(as_given(op))
    if any(d != b.device for d in _shifted.devices(a)):
        raise ValueError("need the encoding and the data on one device")
    return weights


def _check_packed(a, matrix):
    """A fixed Hermitian block, optionally between two unitary transforms."""
    factors = a._factors()
    if _shifted._unitary_fft(factors[0]):
        factors = factors[1:]
    if _shifted._unitary_fft(factors[-1]):
        factors = factors[:-1]
    w = as_given(matrix)
    n = matrix.ishape[matrix.axis]
    trail = w.shape[1:]
    if (
        len(factors) != 1
        or factors[0] is not matrix
        or not w.ndim
        or w.shape[0] != n * (n + 1) // 2
        or len(trail) > len(matrix.ishape) - matrix.axis - 1
        or (trail and trail != matrix.ishape[-len(trail) :])
        or matrix.mirrored
        or matrix.runs
        or matrix.places is not None
        or getattr(matrix, "_rewritten", False)
        or w.device.type != "cpu"
        or w.dtype not in (torch.float32, torch.complex64)
        or tracked(w)
    ):
        raise ValueError("need a fixed CPU packed Mix with only unitary FFTs")
    # H returns the same operator for a packed Mix. The diagonal must
    # really be real, including for a fixed source modified after creation.
    if w.is_complex():
        w = _once(w, 1)
        for j in range(n):
            if torch.count_nonzero(w[j + j * (j + 1) // 2].imag):
                raise ValueError("packed Mix needs a real diagonal")


def _settings(damp, tol, iters, check, max_state_bytes, allow_normal, implicit):
    if not isinstance(allow_normal, bool):
        raise TypeError("allow_normal must be a bool")
    if type(damp) not in (int, float) or not (
        damp == 0
        or math.sqrt(torch.finfo(torch.float32).tiny)
        <= damp
        <= math.sqrt(torch.finfo(torch.float32).max)
    ):
        raise ValueError("need nonnegative damping with representable square")
    if implicit and not damp:
        raise ValueError("implicit derivatives require positive damping")
    if type(tol) not in (int, float) or not 0 < tol < 1:
        raise ValueError("need a tolerance between zero and one")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or not 0 < x < 2**63 - 1
        for x in (iters, check)
    ):
        raise ValueError("need positive iteration and check counts")
    if max_state_bytes is not None and (
        not isinstance(max_state_bytes, int)
        or isinstance(max_state_bytes, bool)
        or max_state_bytes < 0
    ):
        raise ValueError("need a nonnegative integer state budget")


def _state_sizes(image, data, both=False):
    """Bytes of each iterative solver's vectors; ``both``: the more of the problem and
    of its adjoint, which a gradient solves by the same method."""
    sizes = _call.extension().solver_sizes(image, data, both)
    return dict(zip(("lsmr", "lsqr", "cg"), sizes, strict=True))


def _selection_sizes(image, data, implicit):
    return _state_sizes(image, data, implicit)


def _problem(image, data, use_normal, cap, implicit, card, direct=None):
    """``Problem`` in runtime/common/choice.h.  ``direct``: why not a direct solve."""
    cap = -1 if cap is None else int(min(cap, 2**63 - 1))
    return image, data, use_normal, implicit, card, cap, direct


def _iterative(image, data, use_normal, cap, implicit, card=False):
    problem = _problem(image, data, use_normal, cap, implicit, card)
    return _call.extension().solver_iterative(problem)


def least_squares(
    a,
    b,
    *,
    method,
    damp=0.0,
    tol=1e-5,
    iters=100,
    check=5,
    max_state_bytes=None,
    implicit=False,
    allow_normal=False,
):
    """Minimize ||A x - b||² + damp² ||x||² from zero, on complex64 data where it lies,
    on a processor or a card.

    Pass method="lsqr", "lsmr" or "auto". Auto prefers LSMR for the normal
    residual stopping test, or LSQR to save one image under max_state_bytes.
    To also consider a direct reduction and CG, set allow_normal=True
    with method="auto". Pin either with method="direct" or "cg".
    Both require positive damping. Direct solves support a fixed dense
    Mix with an optional unitary FFT on either or both sides, and
    eligible Cartesian SENSE alias groups on a product grid.
    The state cap counts solver vectors including x, excluding b and
    operator work. Direct factorization needs an uncapped solve.
    For weighted least squares supply W @ A and W(b) with W the square root
    weight. The returned residual is ||A x - b||. Convergence requires
    ||A.H(A x - b) + damp² x|| <= tol ||A.H b||. Inspect result.converged
    before using a truncated solve. With implicit=True and positive damping,
    differentiate the converged solution in the data for fixed Cartesian,
    local or direct NUFFT operators. Each solve must converge, including in backward.
    Auto selects a method that fits both solve directions under the cap.
    Explicit methods check the state limit separately at each solve.
    """
    weights = _validate(a, b, implicit, _shifted.KINDS)
    if method not in ("auto", "lsqr", "lsmr", "direct", "cg"):
        raise ValueError("expected auto, direct, cg, lsqr or lsmr")
    _settings(damp, tol, iters, check, max_state_bytes, allow_normal, implicit)
    n, m = math.prod(a.ishape), b.numel()
    if method in ("direct", "cg") and not damp:
        raise ValueError("direct and cg require positive damping")
    use_normal = method == "auto" and allow_normal and damp > 0
    image, data = n * b.element_size(), b.nbytes
    sizes = _selection_sizes(image, data, implicit and method == "auto")
    reason = "explicit method"
    if method == "direct" and max_state_bytes is not None:
        raise ValueError("direct workspace is not bounded by max_state_bytes")
    reduction = None
    dual = False
    if method == "direct" or (use_normal and max_state_bytes is None):
        choice = _reduction(a, iters if method == "auto" else None)
        if choice is not None:
            dual, reduction = choice
            method = "direct"
        elif method == "direct":
            raise ValueError("no verified direct reduction for this encoding")
    if method == "auto":
        method, reason = _iterative(
            image,
            data,
            use_normal,
            max_state_bytes,
            implicit,
            _mix_solve._on_card(b.device),
        )
    if max_state_bytes is not None and sizes[method] > max_state_bytes:
        raise MemoryError(f"{method} needs {sizes[method]} bytes of solver state")
    size = 2 * image + data if method == "direct" else _state_sizes(image, data)[method]
    if method in ("cg", "direct"):
        result = _normal_solve(
            a,
            b.detach(),
            damp,
            tol,
            iters,
            check,
            size,
            method,
            reason,
            reduction,
            dual,
        )
    else:
        x, steps, stats = _run(a, b, method, size, n, m, iters, check, damp, tol)
        residual, normal, initial, fc, hc = stats
        result = LeastSquaresResult(
            x,
            method,
            reason,
            steps,
            normal <= tol * initial,
            residual,
            normal,
            initial,
            int(fc),
            int(hc),
            size,
        )
    if implicit:
        if not result.converged:
            raise RuntimeError("implicit least-squares solve did not converge")
        if tracked(b):
            replay = partial(
                least_squares,
                method=method,
                damp=damp,
                tol=tol,
                iters=iters,
                check=check,
                max_state_bytes=max_state_bytes,
                implicit=True,
            )
            x = _DataSolution.apply(b, result.x, a, replay, *weights)
            return result._replace(x=x)
    return result


def _run(a, b, method, size, n, m, iters, check, damp, tol):
    """Release the program pool before a forward derivative starts."""
    with torch.no_grad(), _stream.reserve(b, size / (m * b.element_size())):
        b = b.detach().resolve_conj().resolve_neg().contiguous()
        x = b.new_zeros(a.ishape)
        hb = torch.zeros_like(x) if method == "lsmr" else b.new_empty(0)
        pool = _native.Pool(
            [
                x,
                b,
                torch.empty_like(x),
                hb,
                torch.empty_like(b),
                torch.empty_like(b),
                torch.empty_like(x),
                torch.empty_like(x),
            ]
        )
        forward, adjoint = _native.Program(a, pool), _native.Program(a.H, pool)
        f, h = forward.struct(), adjoint.struct()
        stats = (ctypes.c_double * 5)()
        steps = _native._launch(
            "least_squares",
            pool,
            ctypes.byref(f),
            ctypes.byref(h),
            n,
            m,
            iters,
            check,
            damp,
            tol,
            method == "lsmr",
            stats,
        )
        return x, steps, stats


def lsqr(a, b, **options):
    """Matrix-free LSQR. See least_squares for damping and stopping."""
    return least_squares(a, b, method="lsqr", **options)


def lsmr(a, b, **options):
    """Matrix-free LSMR. See least_squares for damping and stopping."""
    return least_squares(a, b, method="lsmr", **options)


class _Aliases(NamedTuple):
    mask: LinearOperator
    transform: LinearOperator
    coils: LinearOperator
    strides: tuple[int, ...]
    offsets: tuple[int, ...]
    gain: torch.Tensor | None

    @property
    def count(self):
        return math.prod(self.strides)

    def group(self, x):
        # Split each image axis into (copy, site), then put the copies
        # together as a single Mix dimension. Leave a leading coil alone.
        d = len(self.strides)
        for i, stride in enumerate(self.strides):
            x = x.unflatten(i - d, (stride, -1))
        x = x.movedim(tuple(range(-2 * d, 0, 2)), tuple(range(-2 * d, -d)))
        return x.flatten(-2 * d, -d - 1)

    def interleave(self, x):
        d = len(self.strides)
        x = x.unflatten(-d - 1, self.strides)
        return x.movedim(tuple(range(-2 * d, -d)), tuple(range(-2 * d, 0, 2)))

    def phase(self, device):
        """In complex128 by copy, or None where all are one."""
        if not any(self.offsets):
            return None
        # Each sampled axis contributes its relative Fourier phase.
        # Solve for phase * x, keeping the original columns of M.
        turns = sum(
            torch.arange(r, device=device, dtype=torch.float64).view(
                -1, *([1] * (len(self.strides) - 1 - i))
            )
            * (offset / r)
            for i, (offset, r) in enumerate(
                zip(self.offsets, self.strides, strict=True)
            )
        )
        angle = -2 * math.pi * (turns % 1)
        return torch.polar(torch.ones_like(angle), angle).flatten()

    def solve(self, b, rhs, lam, tol, dual, *, tile=None, single=False):
        # In phase-adjusted coordinates the projector averages R copies.
        # At each short-grid site the normal is M.H G² M / R for the coil
        # matrix M and diagonal gains G. See docs/design/least-squares.md.
        options = dict(lam=lam, tol=tol, tile=tile, single=single)
        if dual:
            full = b.new_empty(self.coils.oshape)
            self.sites(b, full, asked=_mix_solve.APPLIED, **options)
            return self.mask(self.transform(full))
        x = b.new_empty(self.coils.ishape)
        if self.sites(rhs, x, asked=_mix_solve.ROUNDED, **options) is not None:
            return x
        image = self.transform.H(self.mask.H(b))
        return self.sites(image, x, asked=_mix_solve.RHS, **options)

    def sites(self, b, out, *, asked, **options):
        """The small system at each site of the short grid, where the data lie."""
        w = as_given(self.coils).expand(self.coils.oshape)
        short = [n // r for n, r in zip(self.coils.ishape, self.strides, strict=True)]

        def copies(x):
            # Where the copies of a site are, from the first on.
            by = x.stride()[-len(short) :]
            at = [0]
            for r, n, step in zip(self.strides, short, by, strict=True):
                at = [a + k * n * step for a in at for k in range(r)]
            return at

        def coils(x):
            return [k * x.stride(0) for k in range(len(w))]

        phase = self.phase(b.device)
        dual = asked == _mix_solve.APPLIED
        strides = (x.stride()[-len(short) :] for x in (w, b, out))
        return _mix_solve.solve_small(
            w,
            b,
            out,
            size=(len(w), self.count),
            row=w.stride(0),
            col=copies(w),
            places=list(zip(short, *strides, strict=True)),
            in_at=coils(b) if asked == _mix_solve.RHS else copies(b),
            out_at=coils(out) if dual else copies(out),
            copies=copies(out) if dual else None,
            turn=phase,
            divisor=self.count,
            gain=self.gain,
            asked=asked,
            **options,
        )


def _aliases(a, limit, *, for_solve=True):
    """Recognize regular sampling. Direct solves need 2 to ncoils aliases.
    Stationary echo fits check their own penalized Hessian instead.
    """
    factors = a._factors()
    if len(factors) != 3:
        return None
    mask, transform, coils = factors
    if (
        type(mask) not in (Sampling, Diagonal)
        or type(coils) is not Coils
        or not _shifted._unitary_fft(transform)
    ):
        return None
    fft = transform.op if type(transform) is _Adjoint else transform
    if 0 in fft.axes:
        return None
    # Infer a product lattice from the support projections. Each one
    # determines a candidate stride and a residue, never eligibility.
    pattern = _once(as_given(mask).expand(mask.oshape))
    strides = [1] * len(coils.ishape)
    offsets = [0] * len(coils.ishape)
    selected = pattern
    for axis in fft.axes:
        n = pattern.size(axis)
        if n == 1:
            continue
        line = pattern.any(dim=tuple(i for i in range(pattern.ndim) if i != axis))
        kept = int(torch.count_nonzero(line))
        if not kept or n % kept:
            return None
        r = n // kept
        if r == 1:
            continue
        strides[axis - 1] = r
        count = math.prod(strides)
        if for_solve and count > coils.oshape[0]:
            return None
        if count > 8 or (limit is not None and count > limit):
            return None
        first = line[:r].nonzero().flatten()
        if first.numel() != 1:
            return None
        start = int(first[0])
        selected = selected.movedim(axis, 0)[start::r].movedim(0, axis)
        offset = (start - (n // 2 if fft.centered else 0)) % r
        offsets[axis - 1] = -offset if type(transform) is _Adjoint else offset
    # Every acquired magnitude must be positive and constant per coil.
    # This rejects holes, extra lines and nonseparable masks across coils.
    if for_solve and math.prod(strides) == 1:
        return None
    if int(pattern.count_nonzero()) != selected.numel():
        return None
    gain = None
    if not torch.equal(selected, pattern.new_ones(()).expand_as(selected)):
        first = selected[(slice(None),) + (0,) * len(strides)]
        ref = first.view(-1, *([1] * len(strides))).expand_as(selected)
        if not _shifted._equal_power(selected, ref):
            return None
        gain = first.cdouble().abs().expand(coils.oshape[0])
        if not bool((torch.isfinite(gain) & (gain > 0)).all()):
            return None
    return _Aliases(mask, transform, coils, tuple(strides), tuple(offsets), gain)


class _MixReduction(NamedTuple):
    local: LinearOperator
    output_fft: LinearOperator | None
    input_fft: LinearOperator | None


def _reduction(a, limit, *, packed=False):
    # For A = U M V, solve for V x with data U.H b. Neither unitary
    # transform needs to commute with the (possibly spatially varying) Mix.
    factors = a._factors()
    output_fft = input_fft = None
    if len(factors) > 1 and _shifted._unitary_fft(factors[0]):
        output_fft, *factors = factors
    if len(factors) > 1 and _shifted._unitary_fft(factors[-1]):
        *factors, input_fft = factors
    middle = factors[0]
    adjoint = type(middle) is _Adjoint
    matrix = middle.op if adjoint else middle
    if len(factors) == 1 and type(matrix) is Mix:
        if matrix.packed:
            # Only solve() accounts for expanding the local triangles.
            if not packed:
                return None
            return False, _MixReduction(matrix, output_fft, input_fft)
        _shifted._structure(matrix)
        rows, cols = as_given(matrix).shape[:2]
        if limit is not None and min(rows, cols) > limit:
            return None
        local = matrix.H if rows < cols else matrix
        dual = (rows < cols) != adjoint
        return dual, _MixReduction(local, output_fft, input_fft)
    reduction = _local_reduction(a, limit)
    if reduction is not None:
        return False, reduction
    aliases = _aliases(a, limit)
    if aliases is not None:
        return False, aliases
    # A pinned VJP can use the original image-side reduction.
    if limit is None:
        reduction = _local_reduction(a.H, None)
        if reduction is not None:
            return True, reduction
        aliases = _aliases(a.H, None)
        if aliases is not None:
            return True, aliases
    return None


def _local_reduction(a, limit):
    # A local Gram must stay small even when a Mix describes a global matrix.
    try:
        local, transform, gain = _shifted._coordinates(a)
    except ValueError:
        return None
    if type(local) not in _shifted._LOCAL:
        return None
    kind = _shifted._structure(local)
    if kind == "mix" and limit is not None:
        rows, cols = as_given(local).shape[:2]
        if cols > min(rows, limit):
            return None
    return local, transform, gain, kind


class _Pair(LinearOperator):
    """Bind both products once without simplifying or forming a Gram."""

    def __init__(self, a):
        self.encoding = a
        self.ishape = self.oshape = a.ishape

    def _as_steps(self, program, x, y):
        tmp = program.pool.temporary(self.encoding.oshape)
        program._add(self.encoding, x, tmp)
        program._add(self.encoding.H, tmp, y)


def _cg(a, rhs, lam, tol, iters, check):
    if _mix_solve._on_card(rhs.device):
        return _cg_on_card(a, rhs, lam, tol, iters, check)
    return _cg_normal(_Pair(a), rhs, lam, tol, iters, check)


def _cg_normal(gram, rhs, lam, tol, iters, check):
    x = torch.zeros_like(rhs)
    pool = _native.Pool([x, rhs, torch.empty_like(x), torch.empty_like(x)])
    pair = _native.Program(gram, pool)
    normal = pair.struct()
    steps = _native._launch(
        "least_squares_cg",
        pool,
        ctypes.byref(normal),
        rhs.numel(),
        iters,
        check,
        lam,
        _recursive(tol),
    )
    return x, steps


def _recursive(tol):
    # Recursive residuals can underestimate the original equation.
    # Leave rounding margin for the final check against the user tol.
    return max(0.5 * tol, torch.finfo(torch.float32).eps)


def _cg_on_card(a, rhs, lam, tol, iters, check):
    """``mr.cg`` on the operator's own normal product, whose kernels need no array of
    samples, and which plans storage and memory for the whole solve."""
    _native.solves(rhs)  # from here on
    x = _solvers.cg(a.N, rhs, lam=lam, tol=_recursive(tol), iters=iters, check=check)
    return x, _native.solves(rhs)[0].most


def _measure(a, b, damp, stats, x=None):
    """``a.H(b)`` and its norm, or, given ``x``, the true residuals, in ``stats``
    (``measure`` in runtime/least_squares.h): one array like ``b`` and one like ``x``.
    """
    out, none = b.new_empty(a.ishape), b.new_empty(0)
    own = [none, b, none] if x is None else [x, b, torch.empty_like(b)]
    pool = _native.Pool([*own, out])
    forward, adjoint = _native.Program(a, pool), _native.Program(a.H, pool)
    f, h = forward.struct(), adjoint.struct()
    sizes = out.numel(), b.numel()
    at = ctypes.byref(f), ctypes.byref(h)
    end = x is not None
    if _native._launch("least_squares_measure", pool, *at, *sizes, damp, end, stats):
        what = "residual" if end else "right side"
        raise FloatingPointError(f"nonfinite least-squares {what}")
    return out


def _expand_packed(matrix):
    """Expand each distinct triangle once. Keep broadcast axes shared."""
    source = as_given(matrix)
    w = _once(source, 1)
    n = matrix.ishape[matrix.axis]
    dense = w.new_empty(n, n, *w.shape[1:])
    for j in range(n):
        start = j * (j + 1) // 2
        column = w[start : start + j + 1]
        dense[: j + 1, j].copy_(column)
        dense[j, :j].copy_(column[:j].conj())
    return Mix(dense.expand(n, n, *source.shape[1:]), matrix.ishape, axis=matrix.axis)


@torch.no_grad()
def _normal_solve(
    a,
    b,
    damp,
    tol,
    iters,
    check,
    size,
    method,
    reason,
    reduction,
    dual,
    *,
    alias_tile=None,
    single=False,
    cg_gram=None,
):
    lam = damp**2
    # The right side is there all the time, the rest of ``size`` in the measures.  CG on
    # a card runs between them and counts its own arrays: were theirs taken off a budget
    # as well, it would solve for one place of the volume at a time.
    image = math.prod(a.ishape) * b.element_size()
    more = partial(_stream.reserve, b, max(size - image, 0) / b.nbytes)
    counts = method == "cg" and cg_gram is None and _mix_solve._on_card(b.device)
    with _stream.reserve(b, image / b.nbytes):
        with more():
            b = b.resolve_conj().resolve_neg().contiguous()
            stats = (ctypes.c_double * 5)()
            rhs = _measure(a, b, damp, stats)  # its own array: CG overwrites it
        initial = stats[2]
        steps = 0
        with contextlib.nullcontext() if counts else more():
            if not initial:
                x = torch.zeros_like(rhs)
                reason = "stationary zero start"
            elif isinstance(reduction, _Aliases):
                how = {"tile": alias_tile, "single": single}
                x = reduction.solve(b, rhs, lam, tol, dual, **how)
                reason = f"independent SENSE alias groups of {reduction.count}"
                if reduction.gain is not None:
                    reason += " with sample weights"
                if any(reduction.offsets):
                    reason += " with phase correction"
                if dual:
                    reason += " on the data side"
            elif isinstance(reduction, _MixReduction):
                # Keep the adjoint product inside the complex128 tile on either
                # side of the solve. The native rhs above sets the stopping scale.
                local, output_fft, input_fft = reduction
                packed = type(local) is Mix and local.packed
                if packed:
                    local = _expand_packed(local)
                data = output_fft.H(b) if output_fft is not None else b
                x = _mix_solve.shifted(
                    local,
                    data,
                    lam=lam,
                    tol=tol,
                    project="solution" if dual else "rhs",
                    tile=alias_tile,
                    single=single,
                )
                del data
                reason = (
                    "independent packed Hermitian Mix blocks"
                    if packed
                    else "independent dense Mix blocks"
                )
                if dual:
                    reason += " on the data side"
                if input_fft is not None:
                    x = input_fft.H(x)
                    reason += " in Fourier coordinates"
                if output_fft is not None:
                    reason += " after undoing the output FFT"
            elif dual and method == "cg":
                # Keep the recurrence on the smaller side of a wide encoding.
                # Use A.H (A A.H + lam I)^-1 b and check the original system.
                # Release the large stopping-scale vector before allocating CG.
                rhs = b.clone(memory_format=torch.contiguous_format)
                y, steps = _cg(a.H, rhs, lam, tol, iters, check)
                x = a.H(y)
                del y
            elif dual:
                y, _, reason = _shifted._direct(a.H, b, lam, tol, *reduction)
                x = a.H(y)
                del y
                reason += " on the data side"
            elif reduction is not None:
                x, _, reason = _shifted._direct(a, rhs, lam, tol, *reduction)
            elif cg_gram is not None:
                x, steps = _cg_normal(cg_gram, rhs, lam, tol, iters, check)
            else:
                x, steps = _cg(a, rhs, lam, tol, iters, check)
        del rhs
        x = x.contiguous()
        with more():
            _measure(a, b, damp, stats, x)
        residual, normal = stats[:2]
    return LeastSquaresResult(
        x,
        method,
        reason,
        steps,
        normal <= tol * initial,
        residual,
        normal,
        initial,
        (steps if cg_gram is None else 0) + 1,
        (steps if cg_gram is None else 0) + 2 + int(dual and initial > 0),
        size,
    )
