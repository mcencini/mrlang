"""Checked storage for generated products of a fixed voxelwise derivative."""

import math
from dataclasses import dataclass, replace

import torch

from . import _composed, _loops, _native, _solvers
from ._autograd import live, tracked
from ._linop import LinearOperator, Mix, RealPart, _Compose, as_given, refilled
from ._nlop import NonlinearOperator
from ._operator_precision import (
    PrecisionPlan,
    _bound,
    _group,
    _measure,
    _NoKernel,
    _retained,
    _stage,
    _stage_candidates,
)
from ._solvers import cg


def _check(x, shape):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.dtype != torch.complex64
        or x.layout != torch.strided
        or tuple(x.shape) != shape
        or not x.numel()
        or tracked(x)
        or torch._C._are_functorch_transforms_active()
    ):
        raise ValueError(f"need a fixed nonempty complex64 CPU tensor of shape {shape}")


@dataclass(frozen=True, eq=False)
class JacobianPlan:
    """Snapshot for first-order products, using the real inner product."""

    ishape: tuple[int, ...]
    oshape: tuple[int, ...]
    reals: int
    matrix: PrecisionPlan
    _back: _composed.Composed
    normal_error_bound: float
    workspace_bytes: int
    error_bound: float
    encoding: PrecisionPlan | None = None
    _encoding_back: _composed.Composed | None = None
    _encoding_normal: _composed.Composed | None = None
    _source: torch.Tensor | None = None

    @property
    def retained_bytes(self):
        return self.matrix.retained_bytes + (
            self.encoding.retained_bytes if self.encoding else 0
        )

    def jvp(self, dx: torch.Tensor) -> torch.Tensor:
        """Apply the planned Jacobian at the fixed point."""
        _check(dx, self.ishape)
        y = self._signal(dx)
        return self.encoding.operator(y) if self.encoding else y

    def _tiles(self, v, channels, apply):
        # Only private compact solves use this mutable tile. Both generated
        # passes read the same buffer synchronously before the next refill.
        tile = as_given(self.matrix.operator.op)
        data = v.view(v.shape[0], -1)
        result = v.new_empty((channels, data.shape[1]))
        width = tile.shape[-1]
        for start in range(0, data.shape[1], width):
            region = slice(start, start + width)
            tile.copy_(self._source[..., region])
            result[:, region].copy_(apply(data[:, region]))
        return result.view(channels, *self.ishape[1:])

    def _signal(self, dx):
        if self._source is not None:
            return self._tiles(dx, self._source.shape[0] // 2, self._push)
        return self._push(dx)

    def _push(self, dx):
        v = dx.clone(memory_format=torch.contiguous_format)
        v[: self.reals].imag.zero_()
        a, b = self.matrix.operator(v).chunk(2)
        del v  # Release the projected input before materializing the result.
        return torch.add(a, b, alpha=1j)

    def vjp(self, dy: torch.Tensor) -> torch.Tensor:
        """Apply its adjoint for Re <x, y>."""
        _check(dy, self.oshape)
        if self._encoding_back is not None:
            dy = self._encoding_back(dy)
        return self._pullback(dy)

    def _pullback(self, dy):
        if self._source is not None:
            return self._tiles(dy, self.ishape[0], self._pull)
        return self._pull(dy)

    def _pull(self, dy):
        u = dy.new_empty(self._back.ishape)
        a, b = u.chunk(2)
        a.copy_(dy)
        torch.mul(dy, -1j, out=b)
        v = self._back(u)
        v[: self.reals].imag.zero_()
        return v

    def normal(self, dx: torch.Tensor) -> torch.Tensor:
        """Apply the Gauss-Newton matrix of the planned derivative."""
        if self._encoding_normal is not None:
            _check(dx, self.ishape)
            return self._pullback(self._encoding_normal(self._signal(dx)))
        y = self.jvp(dx)
        if self._encoding_back is not None:
            # Drop the encoded data before stacking the adjoint input.
            y = self._encoding_back(y)
        return self._pullback(y)


def plan_jacobian(
    model: NonlinearOperator,
    x: torch.Tensor,
    *,
    encoding: LinearOperator | None = None,
    max_error: float = 0.0,
    max_bytes: int | None = None,
    max_normal_error: float | None = None,
    expected_products: tuple[int, int, int] | None = None,
) -> JacobianPlan:
    """Bind generated CPU products for a fixed voxelwise linearization.

    Requires a complex64 matrix after an unscaled leading real projection,
    as in LookLocker and unsmoothed MultiEcho. An optional fixed encoding
    follows the derivative and shares its precision and workspace budgets.
    Products then use the encoded output shape. max_error bounds absolute
    coefficient error for jvp and vjp per unit input norm. normal has a
    separate bound optionally limited by max_normal_error. Both exclude
    floating-point execution error. max_bytes covers retained tensors and
    the largest reported workspace of all three products, excluding setup,
    I/O and allocator overhead. To rank by estimated coefficient traffic
    instead of retained bytes, supply expected_products as the counts of
    (jvp, vjp, normal) calls before the next linearization. Each normal
    reads the shared matrix twice. No AD through planning or replay.
    Re-plan at each new point.
    """
    uses = None
    if expected_products is not None:
        if (
            not isinstance(expected_products, tuple)
            or len(expected_products) != 3
            or any(
                not isinstance(n, int) or isinstance(n, bool) or n < 0
                for n in expected_products
            )
            or not any(expected_products)
        ):
            raise ValueError(
                "expected_products needs three nonnegative counts with a positive total"
            )
        forward, reverse, normals = expected_products
        uses = forward + reverse + 2 * normals
    stage = _linearization(model, x, encoding, max_normal_error)
    plan, _, _ = _first_plan(stage, max_error, max_bytes, max_normal_error, uses)
    return plan


def _linearization(model, x, encoding, max_normal_error):
    if not isinstance(model, NonlinearOperator):
        raise TypeError("expected a NonlinearOperator")
    if encoding is not None:
        if not isinstance(encoding, LinearOperator):
            raise TypeError("encoding must be a LinearOperator")
        if encoding.ishape != model.oshape:
            raise ValueError("encoding input must match model output")
    if max_normal_error is not None and (
        type(max_normal_error) not in (int, float)
        or not math.isfinite(max_normal_error)
        or max_normal_error < 0
    ):
        raise ValueError("need finite nonnegative max_normal_error")
    _check(x, model.ishape)
    if model._learned() or not torch.isfinite(x).all():
        raise ValueError("need a fixed model and finite linearization point")
    jac = model.linearize(x)
    factors = jac._factors()
    if (
        len(factors) != 2
        or type(factors[0]) is not Mix
        or type(factors[1]) is not RealPart
        or factors[1].scale is not None
        or live(jac)
        or refilled(factors[0])
    ):
        raise ValueError("need a fixed Mix after unscaled RealPart")
    m, projection = factors
    w = as_given(m)
    if (
        m.packed
        or m.places is not None
        or m.runs
        or m.mirrored
        or m.axis != 0
        or w.device.type != "cpu"
        or w.dtype != torch.complex64
        or tracked(w)
        or jac.ishape != model.ishape
        or jac.oshape != model.oshape
        or m.ishape != projection.ishape
        or m.ishape != jac.ishape
        or m.oshape != jac.oshape
        or w.shape[:2] != (jac.oshape[0], jac.ishape[0])
        or w.ndim > x.ndim + 1
        or w.shape[2:] != x.shape[x.ndim - (w.ndim - 2) :]
    ):
        raise ValueError("need direct complex64 matrices along axis zero")

    # M = A + iB. Stack [A; B] so a single generated pass can read BF16
    # components. At every voxel the stacked perturbation has exactly the
    # complex Frobenius norm. Projection cannot increase it.
    stacked = Mix(torch.cat((w.real, w.imag)), jac.ishape)
    # Only the shapes are still needed. Release the original complex
    # matrix before checking dy and planning the stacked snapshot.
    return model, projection, stacked, encoding


def _first_plan(
    stage,
    max_error,
    max_bytes,
    max_normal_error,
    uses,
    pair_encoding=False,
    *,
    solve=False,
):
    # Mix broadcasts over missing leading sample axes. Detect this on
    # the actual coefficients, not x: a model can vary even at a uniform
    # point. Compare bits to preserve signed zero and tiny components.
    model, projection, stacked, encoding = stage
    w = as_given(stacked)
    bits = w.view(torch.int32)
    while bits.ndim > 2:
        first = bits.select(2, 0)
        if not torch.equal(bits, first.unsqueeze(2).expand_as(bits)):
            break
        bits = first

    def bind(layout):
        matrix = layout[2]
        prepared = [_solve_matrix(matrix, max_bytes) if solve else _stage(matrix, uses)]
        if encoding is not None:
            prepared.append(_stage(encoding, uses))
        plan = _bind(
            layout,
            max_error,
            max_bytes,
            max_normal_error,
            uses,
            prepared,
            None,
            pair_encoding,
        )
        return plan, layout, prepared

    if bits.ndim < w.ndim:
        shared = Mix(bits.view(w.dtype).contiguous(), model.ishape)
        try:
            return bind((model, projection, shared, encoding))
        except (_NoKernel, MemoryError):
            # An installed CPU library may only support the dense layout.
            pass
    return bind(stage)


def _joint_bytes(reference, compact):
    def passes(plan):
        yield plan.matrix.operator
        yield plan._back
        if plan.encoding:
            yield plan.encoding.operator
            yield plan._encoding_back
            if plan._encoding_normal is not None:
                yield plan._encoding_normal

    return _retained(*passes(reference), *passes(compact))


def _encoding_workspace(encoded, reverse, work, y, pair_encoding):
    z = 8 * math.prod(encoded.operator.oshape)
    split = y + z + max(encoded.workspace_bytes, 8 * reverse.work)
    if not pair_encoding or split <= work:
        return None, max(work, split)

    # A solve only uses E* on contiguous caller data and E*E inside
    # normals. The latter can avoid the intermediate coil stack.
    op = encoded.operator.op
    pair = _Compose([op.H, op], simple=True)
    fused = _composed.composed(pair, torch.device("cpu"))
    if isinstance(fused, str) or fused.called is None:
        return None, split
    peak = max(work, y + 8 * reverse.work, 2 * y + 8 * fused.work)
    if (
        peak >= split
        or _retained(encoded.operator, reverse, fused) != encoded.retained_bytes
    ):
        return None, split
    return fused, peak


# Keep the refill cost bounded even for large volumes.
_TILES = 8


def _solve_matrix(matrix, cap):
    """Prepare a private stacked Mix without a dense rounded candidate."""
    w = as_given(matrix)
    samples = math.prod(matrix.ishape[1:])
    x, y = 8 * math.prod(matrix.ishape), 4 * math.prod(matrix.oshape)
    # Even ignoring the encoding, full + compact cannot fit below this.
    # An exactly representable BF16 reference handles both roles itself.
    if (
        cap is None
        or cap >= w.nbytes * 3 // 2 + max(x + 2 * y, 3 * y)
        or w.shape[2:] != matrix.ishape[1:]
        or not w.is_contiguous()
        or samples % _TILES
    ):
        return _stage(matrix, None)

    group = _group(matrix, w, 0)
    # The stacked tensor is already a private copy of real and imaginary
    # parts. Refill from that same contiguous snapshot at setup and replay.
    group.full = matrix
    width = samples // _TILES
    tile = w.new_empty((*w.shape[:2], width), dtype=torch.bfloat16)
    for block in w.flatten(2).split(width, 2):
        tile.copy_(block)
        # Each voxel block is intact, so both global maxima are just the
        # maxima of the tile norms. Reject NaNs before Python max().
        norm, delta = _measure(matrix, block, tile)
        if not math.isfinite(norm):
            raise ValueError("need finite fixed FP32 or complex64 CPU weights")
        if not math.isfinite(delta):
            group.fixed = "BF16 overflow"
        group.norm = max(group.norm, norm)
        group.delta = max(group.delta, delta)
    if not group.fixed:
        # A nonzero perturbation precludes this tile in the zero-error
        # reference search. Only the subsequent correction can select it.
        group.compact = (
            Mix(tile, (w.shape[1], width)) if group.delta else group.make(True)
        )
    return [group], [(0, False)]


def _tiled_matrix(reference, candidate):
    """Refill a smaller BF16 buffer from the exact matrix under a tight cap."""
    source = as_given(reference.matrix.operator.op)
    rounded = as_given(candidate.matrix.operator.op)
    samples = math.prod(candidate.ishape[1:])
    if (
        source.dtype != torch.float32
        or rounded.dtype != torch.bfloat16
        or source.shape[2:] != candidate.ishape[1:]
        or not source.is_contiguous()
        or samples % _TILES
    ):
        return None
    source = source.view(*source.shape[:2], samples)
    width = samples // _TILES
    tile = rounded.new_empty((*source.shape[:2], width))
    # Verify the actual conversion against the candidate measured for the
    # coefficient bound, including signed zeros and subnormals.
    for block, expected in zip(
        source.split(width, 2), rounded.flatten(2).split(width, 2), strict=True
    ):
        tile.copy_(block)
        if not torch.equal(tile.view(torch.int16), expected.view(torch.int16)):
            return None
    op = Mix(tile, (source.shape[1], width))
    forward = _composed.composed(op, torch.device("cpu"))
    back = _composed.composed(op.H, torch.device("cpu"))
    if any(isinstance(p, str) or p.called is None for p in (forward, back)):
        return None
    if _retained(forward, back) != tile.nbytes:
        return None

    # Signal assembly holds one full signal plus a tile of projected
    # input and stacked output. The pullback holds the signal, a stacked
    # tile and a tile of its result. The full result is solver state.
    x = 8 * math.prod(op.ishape)
    y = 4 * math.prod(op.oshape)
    work = max(
        candidate.workspace_bytes,
        _TILES * y + max(x + 2 * y + 8 * max(forward.work, back.work), 3 * y),
    )
    weight = replace(candidate.matrix.weights[0], retained_bytes=tile.nbytes)
    matrix = replace(
        candidate.matrix,
        operator=forward,
        retained_bytes=tile.nbytes,
        weights=(weight,),
        workspace_bytes=8 * forward.work,
    )
    return replace(
        candidate, matrix=matrix, _back=back, workspace_bytes=work, _source=source
    )


def _bind(
    stage,
    max_error,
    max_bytes,
    max_normal_error,
    uses=None,
    prepared=None,
    reference=None,
    pair_encoding=False,
):
    model, projection, stacked, encoding = stage
    image = 8 * math.prod(model.ishape)
    y = 8 * math.prod(model.oshape)
    refusals = []
    over = False
    stages = (stacked,) if encoding is None else (stacked, encoding)
    for plans, error, groups, flags in _stage_candidates(
        stages, max_error, max_bytes, uses, prepared=prepared
    ):
        plan = plans[0]
        source = None
        if plan.operator.oshape != (2 * model.oshape[0], *model.oshape[1:]):
            # Only _solve_matrix can bind a smaller physical matrix.
            width = math.prod(model.ishape[1:]) // _TILES
            if (
                reference is None
                or not flags[0]
                or plan.operator.ishape != (model.ishape[0], width)
                or plan.operator.oshape != (2 * model.oshape[0], width)
            ):
                raise ValueError("stacked output does not match model")
            source = as_given(reference.matrix.operator.op).flatten(2)
            weight = replace(plan.weights[0], retained_bytes=plan.retained_bytes)
            plan = replace(plan, weights=(weight,))
        # Stacking preserves the complex block Frobenius norm. Apply
        # the same scalar majorant twice for J* E* E J. The reverse
        # order does not affect the positive product bound.
        bound = _bound(groups * 2, flags * 2)
        storage = plan.weights[0].storage
        if max_normal_error is not None and bound > max_normal_error:
            refusals.append(
                f"{storage} normal bound {bound:g} exceeds {max_normal_error:g}"
            )
            # All-full storage always has zero coefficient error.
            z = (
                8 * math.prod(encoding.oshape)
                if encoding is not None and not pair_encoding
                else 0
            )
            minimum = sum(g.w.nbytes for g in groups) + max(image + 2 * y, 3 * y, y + z)
            over |= max_bytes is not None and minimum > max_bytes
            continue
        back = _composed.composed(plan.operator.op.H, torch.device("cpu"))
        if isinstance(back, str) or back.called is None:
            why = back if isinstance(back, str) else "no native CPU call"
            refusals.append(f"{storage} Jacobian adjoint unavailable: {why}")
            continue
        # Both directions share the same matrix. During normal(), the forward
        # result survives until the adjoint has consumed the doubled input.
        work = max(image + 2 * y + plan.workspace_bytes, 3 * y + 8 * back.work)
        if source is not None:
            tile = as_given(plan.operator.op)
            if _retained(plan.operator, back) != tile.nbytes:
                refusals.append("Jacobian kernels need an extra tile snapshot")
                continue
            work = max(
                image + 2 * y,
                3 * y,
                y + (image + 2 * y) // _TILES + 8 * max(plan.operator.work, back.work),
            )
        retained = plan.retained_bytes
        encoded = reverse = normal = None
        shape = model.oshape
        if encoding is not None:
            encoded = plans[1]
            if (
                encoded.operator.ishape != model.oshape
                or encoded.operator.oshape != encoding.oshape
            ):
                raise ValueError("encoding snapshot shape mismatch")
            reverse = _composed.composed(encoded.operator.op.H, torch.device("cpu"))
            if isinstance(reverse, str) or reverse.called is None:
                why = reverse if isinstance(reverse, str) else "no native CPU call"
                refusals.append(f"encoding adjoint unavailable: {why}")
                continue
            encoded = replace(
                encoded, retained_bytes=_retained(encoded.operator, reverse)
            )
            retained += encoded.retained_bytes
            shape = encoded.operator.oshape
            normal, work = _encoding_workspace(encoded, reverse, work, y, pair_encoding)
        candidate = JacobianPlan(
            model.ishape,
            shape,
            projection.count,
            plan,
            back,
            bound,
            work,
            error,
            encoded,
            reverse,
            normal,
            source,
        )
        needed = retained + work
        if reference is not None and max_bytes is not None:
            # Compacting another factor can *increase* joint storage:
            # a full factor may already be held by the reference.
            needed = _joint_bytes(reference, candidate) + max(
                work, reference.workspace_bytes
            )
            # Skip binding another kernel when even one tile cannot fit.
            saving = plan.retained_bytes - plan.retained_bytes // _TILES
            if source is None and needed - saving <= max_bytes < needed:
                tiled = _tiled_matrix(reference, candidate)
                if tiled is not None:
                    candidate, plan = tiled, tiled.matrix
                    needed = _joint_bytes(reference, candidate) + max(
                        candidate.workspace_bytes, reference.workspace_bytes
                    )
        if max_bytes is not None and needed > max_bytes:
            refusals.append(f"{storage} needs {needed} bytes with Jacobian workspace")
            over = True
            continue
        if refusals:
            weight = plan.weights[0]
            if storage == torch.float32:
                weight = replace(weight, reason=refusals[-1])
            plan = replace(
                plan, weights=(weight,), refusals=plan.refusals + tuple(refusals)
            )
            candidate = replace(candidate, matrix=plan)
        return candidate
    if over:
        raise MemoryError("no qualifying Jacobian storage and workspace fit max_bytes")
    raise _NoKernel("no qualifying Jacobian plan: " + ", ".join(refusals))


@dataclass(frozen=True, eq=False)
class JacobianStep:
    """One verified update and the byte charges of the selected solve.

    compact_bytes counts only allocations additional to the reference.
    """

    step: torch.Tensor
    relative_residual: float
    compact_residuals: tuple[float, ...]
    reference_bytes: int
    compact_bytes: int
    workspace_bytes: int
    state_bytes: int

    @property
    def total_bytes(self):
        return (
            self.reference_bytes
            + self.compact_bytes
            + self.workspace_bytes
            + self.state_bytes
        )


def _step_plans(model, x, dy, encoding, max_error, max_normal_error, max_bytes):
    # Bind both snapshots to one linearization, even for stateful models.
    stage = _linearization(model, x, encoding, max_normal_error)
    _check(dy, encoding.oshape if encoding is not None else model.oshape)
    if not torch.isfinite(dy).all():
        raise ValueError("need finite dy")
    # Right side, four CG vectors and one normal callback result.
    state = 6 * x.nbytes
    cap = None if max_bytes is None else max_bytes - state
    if cap is not None and cap < 0:
        raise MemoryError("CG state exceeds max_bytes")
    # Both searches have the same reuse policy. Prepare each factor once
    # so unchanged coefficients and phase tables have one backing store.
    # A non-contiguous VJP input can require a full data copy.
    pair_encoding = dy.is_contiguous() and not dy.is_conj() and not dy.is_neg()
    reference, stage, prepared = _first_plan(
        stage, 0, cap, 0, None, pair_encoding, solve=True
    )
    # The correction consumes its residual as CG's r. With six vectors
    # we can release the right side during correction and regenerate it.
    if max_error and (
        cap is None or cap >= reference.retained_bytes + reference.workspace_bytes
    ):
        try:
            # The compact plan can use any bytes already charged to
            # reference weights. Check the actual union after binding.
            compact = _bind(
                stage,
                max_error,
                cap,
                max_normal_error,
                None,
                prepared,
                reference,
                pair_encoding,
            )
        except (MemoryError, _NoKernel):
            pass  # The reference alone already fits.
        else:
            if (
                compact.error_bound > 0
                and compact.retained_bytes < reference.retained_bytes
            ):
                joint = _joint_bytes(reference, compact)
                work = max(compact.workspace_bytes, reference.workspace_bytes)
                if cap is None or joint + work + x.nbytes <= cap:
                    state += x.nbytes  # Keep the right side when it fits.
                return reference, compact, state, joint - reference.retained_bytes
    return reference, None, state, 0


def _size(v):
    # Avoid underflow when measuring small complex64 residuals.
    return float(torch.linalg.vector_norm(torch.view_as_real(v), dtype=torch.float64))


@torch.no_grad()
def _correction(normal, residual, *, lam, tol, check, iters):
    # This is a private, freshly computed CPU residual. In both paths CG
    # takes ownership and overwrites it. Preserve public CG's rounding floor.
    solve = _loops.cg if _native.library(residual) else _solvers._cg_in_python
    tol = _solvers._above_rounding(tol, residual)
    return solve(normal, residual, lam, None, iters, tol, check, consume=True)


def jacobian_step(
    model: NonlinearOperator,
    x: torch.Tensor,
    dy: torch.Tensor,
    *,
    lam: float,
    encoding: LinearOperator | None = None,
    max_error: float = 0.0,
    max_normal_error: float | None = None,
    max_bytes: int | None = None,
    tol: float = 1e-5,
    iters: int = 80,
) -> JacobianStep:
    """Solve (B* B + lam I) step = B* dy for a fixed CPU Jacobian B.

    Supply the data residual dy and optionally a fixed encoding as in
    plan_jacobian. Check every proposed step with the original coefficients.
    Allow two compact CG updates and one fresh reference solve, each with
    at most iters iterations. Raise if the relative normal residual exceeds
    tol. max_bytes covers retained plans, product workspace and solve vectors
    including the returned step. Excludes inputs, setup and library overhead.
    Contiguous data can enable a lower-workspace encoding normal.
    Its reduction order can differ from applying the two passes separately.
    A tight cap can trade more CPU work for less BF16 storage by
    regenerating matrix tiles from the reference coefficients. It
    may also require one extra reference VJP to restore the right
    side after correction. Keep all inputs fixed until the call returns.
    """
    single = torch.finfo(torch.float32)
    if type(lam) not in (int, float) or not single.tiny <= lam <= single.max:
        raise ValueError("need a positive normal float32 lam")
    if type(tol) not in (int, float) or not 0 < tol < 1:
        raise ValueError("need tol between zero and one")
    if (
        not isinstance(iters, int)
        or isinstance(iters, bool)
        or not 0 < iters < 2**63 - 1
    ):
        raise ValueError("need positive integer iters")
    if type(max_error) not in (int, float) or not 0 <= max_error < math.inf:
        raise ValueError("need finite nonnegative max_error")
    if max_bytes is not None and (
        not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 0
    ):
        raise ValueError("need nonnegative integer max_bytes")
    reference, compact, state, added = _step_plans(
        model, x, dy, encoding, max_error, max_normal_error, max_bytes
    )
    target = reference.vjp(dy)
    scale = _size(target)
    if not math.isfinite(scale):
        raise FloatingPointError("nonfinite original right side")
    history = []

    def result(step, ratio):
        return JacobianStep(
            step,
            ratio,
            tuple(history),
            reference.retained_bytes,
            added,
            max(reference.workspace_bytes, compact.workspace_bytes if compact else 0),
            state,
        )

    if scale == 0:
        return result(target, 0.0)

    def check(step):
        r = reference.normal(step)
        r.neg_().add_(target).add_(step, alpha=-lam)
        return r, _size(r) / scale

    settings = dict(lam=lam, tol=tol / 10, check=1, iters=iters)
    if compact:
        step = cg(compact.normal, target, **settings)
        residual, ratio = check(step)
        history.append(ratio)
        if ratio <= tol:
            return result(step, ratio)
        if math.isfinite(ratio) and ratio < 1:
            replay = state == 6 * x.nbytes
            if replay:
                del target
            step.add_(_correction(compact.normal, residual, **settings))
            if replay:
                target = reference.vjp(dy)
            residual, ratio = check(step)
            history.append(ratio)
            if ratio <= tol:
                return result(step, ratio)
        del step, residual
    step = cg(reference.normal, target, **settings)
    _, ratio = check(step)
    if not math.isfinite(ratio) or ratio > tol:
        raise RuntimeError(f"original relative residual {ratio:g} exceeds {tol:g}")
    return result(step, ratio)
