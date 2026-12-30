"""Implicit sensitivities of damped CPU solves with trainable encodings."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from . import _least_squares as ls
from . import _mix_solve, _stream
from . import _precision_solve as plan
from ._autograd import Samples
from ._linop import FFT, Coils, Diagonal, Mix, Sampling, _Adjoint, _Compose, as_given
from ._nufft import NUFFT


def _factors(a):
    # A simplification (for example C.H @ C) can hide an occurrence of
    # a shared weight. Recover each recorded occurrence before detaching.
    written = vars(a).get("_written")
    if written is None:
        yield from a._factors()
        return
    kind, parts = written
    if kind != "product":
        raise ValueError("need a product of supported trainable encoding factors")
    for factor in parts:
        yield from _factors(factor)


def _nonuniform(op, inputs):
    if op.toeplitz or op.adjoint or op.basis is not None:
        raise ValueError("need a direct forward NUFFT without a basis")
    given = vars(op).get("_live")
    if given is None:
        # Even fixed point sets and weights must stay unchanged through
        # derivatives in the coil maps. Keep their version checks.
        inputs.append(op.traj)
        if op.weights is not None:
            inputs.append(op.weights)
        return op, None
    traj, weight, _ = given
    if (
        traj.device.type != "cpu"
        or traj.dtype != torch.float32
        or not torch.isfinite(traj).all()
        or (
            weight is not None
            and (
                weight.device.type != "cpu"
                or weight.dtype not in (torch.float32, torch.complex64)
                or not torch.isfinite(weight).all()
            )
        )
    ):
        raise ValueError("need finite CPU float32 trajectories and FP32 sample weights")
    start = len(inputs)
    inputs.append(traj)
    if weight is not None:
        inputs.append(weight)
    # Bind FINUFFT to the same current points used by the derivatives.
    fixed = NUFFT(
        traj.detach(),
        op.ishape,
        weights=None if weight is None else weight.detach(),
        toeplitz=False,
        tolerance=op.tolerance,
        upsampling=op.upsampling,
        max_batch=op.max_batch,
        low_memory=op.low_memory,
    )
    return fixed, start


def _encoding(a):
    """Bind the native solve and the residual partials to the same values."""
    a._renew()
    factors = []
    inputs = []
    operations = []
    original = list(_factors(a))
    for factor in original:
        adjoint = type(factor) is _Adjoint
        op = factor.op if adjoint else factor
        if type(op) is NUFFT:
            fixed, i = _nonuniform(op, inputs)
            operations.append((fixed, i, False))
            factors.append(fixed)
            continue
        if type(op) is FFT:
            operations.append((factor, None, False))
            factors.append(factor)
            continue
        if type(op) not in (Mix, Coils, Diagonal, Sampling) or "_written" in vars(op):
            raise ValueError("unsupported trainable encoding factor")
        if getattr(op, "_rewritten", False):
            raise ValueError("need the original trainable encoding")
        # A recorded multiplier may have an expanded, detached kernel copy.
        # Rebuild from its source, including after an optimizer step.
        w = vars(op).get("_live")
        if w is None:
            w = op.weights if type(op) is Mix else as_given(op)
        if w.device.type != "cpu" or w.dtype not in (torch.float32, torch.complex64):
            raise ValueError("need full precision CPU encoding weights")
        if type(op) is Mix:
            if op.packed or op.mirrored or op.places is not None or op.runs:
                raise ValueError("need a dense trainable Mix")
            fixed = Mix(w.detach(), op.ishape, axis=op.axis)
        else:
            if op.pairs or op._rounded or as_given(op).dtype != w.dtype:
                raise ValueError("need full precision encoding weights")
            fixed = type(op)(w.detach(), op.ishape)
        factors.append(fixed.H if adjoint else fixed)
        operations.append((fixed, len(inputs), adjoint))
        inputs.append(w)
    if not any(ls.tracked(w) for w in inputs):
        raise ValueError("cannot identify the trainable encoding weights")
    fixed = factors[0] if len(factors) == 1 else _Compose(factors, simple=True)

    def apply(x, weights, reverse):
        for op, i, adjoint in operations if reverse else reversed(operations):
            if i is None:
                x = op.H(x) if reverse else op(x)
            elif type(op) is NUFFT:
                # Samples includes the unitary scale. The original weights
                # are unscaled and shared across any coil batch.
                w = None if op.weights is None else weights[i + 1]
                if reverse and w is not None:
                    x = x * w.conj()
                x = Samples.apply(x, weights[i], op, reverse)
                if not reverse and w is not None:
                    x = x * w
            else:
                x = op._weighted(x, adjoint != reverse, weights[i])
        return x

    # Check the factors as written. Composing them can widen a broadcast
    # mask into a distinct operator with a different tensor identity.
    bindings = [(f, ls._bindings(f)) for f in original]
    return bindings, fixed, apply, inputs


def _direct(grid, rhs, shift, tol, tile):
    # The tangent right side is already in image space. A local block
    # solves the full shifted normal, with no projection or division of rhs.
    columns = grid.group(as_given(grid.coils).expand(grid.coils.oshape))
    b = grid.group(rhs)
    phase = grid.phase(rhs.device)
    if phase is not None:
        b = phase * b
    local = Mix(columns, columns.shape[1:])
    x = _mix_solve.shifted(
        local,
        b,
        lam=shift,
        tol=tol,
        normal_divisor=grid.count,
        tile=tile,
        row_gain=grid.gain,
    )
    if phase is not None:
        x.mul_(phase.conj())
    return grid.interleave(x).reshape_as(rhs).contiguous()


@dataclass(frozen=True)
class _System:
    bindings: list[tuple[ls.LinearOperator, tuple]]
    fixed: ls.LinearOperator
    apply: Callable
    policy: plan._Policy
    limit: int | None
    state: int
    reduction: ls._Aliases | tuple | None
    tile: int

    def solve(self, rhs):
        for op, saved in self.bindings:
            ls._check_bindings(op, saved)
        with _stream.memory(budget=plan._budget(self.limit), device="cpu"):
            if _stream.budget(rhs.device) < self.state:
                raise MemoryError(f"encoding sensitivity needs {self.state} bytes")
            with _stream.reserve(rhs, self.state / rhs.nbytes):
                p = self.policy
                shift = p.damp**2
                if self.reduction is None:
                    r = rhs.clone(memory_format=torch.contiguous_format)
                    x, _ = ls._cg(self.fixed, r, shift, p.tol, p.iters, p.check)
                    del r
                elif isinstance(self.reduction, ls._Aliases):
                    x = _direct(self.reduction, rhs, shift, p.tol, self.tile)
                else:
                    x, _, _ = ls._shifted._direct(
                        self.fixed, rhs, shift, p.tol, *self.reduction
                    )
                error = self.fixed.H(self.fixed(x)) + shift * x - rhs
                norm = torch.linalg.vector_norm
                size = norm(rhs, dtype=torch.complex128)
                if not bool(
                    torch.isfinite(size)
                    & (norm(error, dtype=torch.complex128) <= p.tol * size)
                ):
                    raise FloatingPointError(
                        "encoding sensitivity failed normal residual"
                    )
                return x


class _Solution(torch.autograd.Function):
    """The first call solves Hx=A.H b. Each derivative solves Hw=g."""

    @staticmethod
    def forward(ctx, system, primal, rhs, *weights):
        ctx.system = system
        ctx.project = primal is not None
        x = primal.view_as(primal) if ctx.project else system.solve(rhs.detach())
        ctx.save_for_forward(x, rhs, *weights)
        ctx.save_for_backward(x, rhs, *weights)
        return x

    @staticmethod
    def _partials(ctx):
        x, rhs, *weights = ctx.saved_tensors
        apply = ctx.system.apply

        def residual(b, *values):
            y = apply(x, values, False)
            if ctx.project:
                return apply(b - y, values, True)
            return b - apply(y, values, True)

        # Hold x fixed only in this partial. Its implicit dependence is
        # retained for differentiation of the pullback itself.
        _, pull = torch.func.vjp(residual, rhs, *weights)
        return x, weights, pull

    @staticmethod
    def backward(ctx, g):
        _, weights, pull = _Solution._partials(ctx)
        w = _Solution.apply(ctx.system, None, g, *weights)
        return None, None, *pull(w)

    @staticmethod
    def jvp(ctx, _system, _primal, db, *dw):
        x, weights, pull = _Solution._partials(ctx)
        # A raw forward-AD level is active. Transpose the linear pullback.
        _, push = torch.func.vjp(pull, torch.zeros_like(x))
        (rhs,) = push((db, *dw))
        return _Solution.apply(ctx.system, None, rhs, *weights)


def solve(a, b, policy, memory):
    if policy.method in ("lsqr", "lsmr"):
        raise ValueError("trainable encodings support auto, direct or cg")
    bindings, fixed, apply, weights = _encoding(a)
    ls._validate(fixed, b, True)
    limit = plan._budget(memory)
    with _stream.memory(budget=limit, device="cpu"):
        cap = _stream.budget(b.device)
        # Parameter products require H^-1 on arbitrary image vectors, even
        # outside the range of A.H. They do not solve the dual data problem.
        numerical = replace(policy, trainable=True)
        out = plan._choose(fixed, b.detach(), numerical, cap, replay=False)
    reduction = None
    state = ls._state_sizes(out.x.nbytes, b.nbytes)["cg"]
    if out.result.method == "direct":
        if out.adjoint_tile:
            reduction = ls._aliases(fixed, None)
            _, _, state = plan._adjoint_layout(
                reduction, cap, policy.minimal, trainable=True
            )
        else:
            reduction = ls._local_reduction(fixed, None)
    system = _System(
        bindings,
        fixed,
        apply,
        policy,
        limit,
        state,
        reduction,
        out.adjoint_tile,
    )
    x = _Solution.apply(system, out.x, b, *weights)
    return out._replace(result=out.result._replace(x=x))
