"""Opt-in matrix-free least squares for fixed MRI encodings on CPU."""

from __future__ import annotations

import ctypes
import math
import weakref
from functools import partial
from typing import NamedTuple

import torch

from . import _mix_solve, _native, _precond, _shifted, _stream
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
from ._runtime import solver_library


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


def _validate(a, b, implicit):
    if not isinstance(a, LinearOperator) or not isinstance(b, torch.Tensor):
        raise TypeError("expected an encoding and a data tensor")
    if (
        b.device.type != "cpu"
        or b.dtype != torch.complex64
        or b.layout != torch.strided
        or b.shape != a.oshape
        or not b.numel()
        or not math.prod(a.ishape)
    ):
        raise ValueError("need complex64 CPU data of the encoding output shape")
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
                encoding, encoding.N, allow_basis=True
            ):
                raise ValueError("need a direct NUFFT with a verified paired adjoint")
            if implicit:
                weights.extend(sources)
            continue
        _shifted._structure(op)
        if implicit:
            weights.append(as_given(op))
    return weights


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


def _state_sizes(image, data):
    return dict(
        cg=4 * image + data, lsqr=4 * image + 2 * data, lsmr=5 * image + 2 * data
    )


def _selection_sizes(image, data, implicit):
    sizes = _state_sizes(image, data)
    if not implicit:
        return sizes
    # Backward solves with A.H using the same method. The two sets
    # of vectors are live at different times.
    reverse = _state_sizes(data, image)
    return {k: max(size, reverse[k]) for k, size in sizes.items()}


def _iterative(image, data, sizes, use_normal, cap, implicit):
    limit = math.inf if cap is None else cap
    if use_normal and sizes["lsqr"] > limit:
        return "cg", "CG fits the state budget with one data vector"
    # A tall forward encoding is wide in backward. Its shape alone
    # does not favor CG for the pair of solves.
    if use_normal and not implicit and data >= 2 * image:
        return "cg", "CG saves a data vector for a tall encoding"
    if sizes["lsmr"] > limit:
        return "lsqr", "LSQR saves one image under the state budget"
    return "lsmr", "LSMR targets the normal residual"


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
    """Minimize ||A x - b||² + damp² ||x||² from zero, on complex64 CPU data.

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
    weights = _validate(a, b, implicit)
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
            image, data, sizes, use_normal, max_state_bytes, implicit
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
    lib = solver_library("cpu")
    fn = getattr(lib, "mrlang_cpu_least_squares", None)
    if fn is None:
        raise RuntimeError("rebuild the CPU solver library for least squares")
    ptr, i64, f64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    fn.argtypes = [ptr, ptr, i64, i64, i64, i64, f64, f64, i32, ptr, i32]
    fn.restype = i64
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
        stats = (f64 * 5)()
        steps = pool.finish(
            fn(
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
                torch.get_num_threads(),
            )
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
        phase = None
        if any(self.offsets):
            # Each sampled axis contributes its relative Fourier phase.
            # Solve for phase * x, keeping the original columns of M.
            from ._lattice import _turn

            indices = torch.unravel_index(
                torch.arange(self.count, device=device), self.strides
            )
            turns = sum(
                j.double() * offset / stride
                for j, offset, stride in zip(
                    indices, self.offsets, self.strides, strict=True
                )
                if offset
            )
            phase = _turn(turns).view(self.count, *([1] * len(self.strides)))
        return phase

    def solve(self, b, lam, tol, dual, *, tile=1024, single=False):
        # In phase-adjusted coordinates the projector averages R copies.
        # At each short-grid site the normal is M.H G² M / R for the coil
        # matrix M and diagonal gains G. See docs/design/least-squares.md.
        r = self.count
        w = self.group(as_given(self.coils).expand(self.coils.oshape))
        local = Mix(w, w.shape[1:])
        phase = self.phase(b.device)
        if dual:
            data = self.group(b)
            if phase is not None:
                data = phase * data
        else:
            image = self.transform.H(self.mask.H(b))
            data = image[tuple(slice(n) for n in local.oshape)]
        result = _mix_solve.shifted(
            local,
            data,
            lam=lam,
            tol=tol,
            normal_divisor=r,
            tile=tile,
            single=single,
            row_gain=self.gain,
            project="solution" if dual else "rhs",
        )
        if dual:
            # Broadcast before restoring the original grid to avoid a
            # second full-size copy when applying the phase correction.
            full = self.interleave(result.div_(r).unsqueeze(1).expand_as(w))
            if phase is not None:
                full = full * self.interleave(phase).conj()
            return self.mask(self.transform(full.reshape(self.coils.oshape)))
        if phase is not None:
            result.mul_(phase.conj())
        return self.interleave(result).reshape(self.coils.ishape).contiguous()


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


def _reduction(a, limit):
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
    return _cg_normal(_Pair(a), rhs, lam, tol, iters, check)


def _cg_normal(gram, rhs, lam, tol, iters, check):
    fn = getattr(solver_library("cpu"), "mrlang_cpu_least_squares_cg", None)
    if fn is None:
        raise RuntimeError("rebuild the CPU solver library for least-squares CG")
    i64, f64 = ctypes.c_int64, ctypes.c_double
    fn.argtypes = [ctypes.c_void_p, i64, i64, i64, f64, f64, ctypes.c_int]
    fn.restype = i64
    x = torch.zeros_like(rhs)
    pool = _native.Pool([x, rhs, torch.empty_like(x), torch.empty_like(x)])
    pair = _native.Program(gram, pool)
    normal = pair.struct()
    steps = pool.finish(
        fn(
            ctypes.byref(normal),
            rhs.numel(),
            iters,
            check,
            lam,
            # Recursive residuals can underestimate the original equation.
            # Leave rounding margin for the final check against the user tol.
            max(0.5 * tol, torch.finfo(torch.float32).eps),
            torch.get_num_threads(),
        )
    )
    return x, steps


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
    alias_tile=1024,
    single=False,
    cg_gram=None,
):
    lam = damp**2
    with _stream.reserve(b, size / b.nbytes):
        # CG overwrites its starting residual. Even an adjoint returning a
        # view of b must leave the caller's data intact for the final check.
        rhs = a.H(b).clone(memory_format=torch.contiguous_format)
        initial = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        if not math.isfinite(initial):
            raise FloatingPointError("nonfinite least-squares right side")
        steps = 0
        if not initial:
            x = torch.zeros_like(rhs)
            reason = "stationary zero start"
        elif isinstance(reduction, _Aliases):
            x = reduction.solve(b, lam, tol, dual, tile=alias_tile, single=single)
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
            reason = "independent dense Mix blocks"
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
        r = a(x) - b
        if dual and method == "cg":
            # Keep x, A.H(r) and g, without another scaled copy of x.
            g = torch.add(a.H(r), x, alpha=lam)
        else:
            g = a.H(r) + lam * x
        residual = float(torch.linalg.vector_norm(r, dtype=torch.complex128))
        normal = float(torch.linalg.vector_norm(g, dtype=torch.complex128))
        if not math.isfinite(residual) or not math.isfinite(normal):
            raise FloatingPointError("nonfinite least-squares residual")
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
