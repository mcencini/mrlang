"""Implicit sensitivities of damped CPU solves with fixed or trainable encodings."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from . import _least_squares as ls
from . import _mix_solve, _stream
from . import _precision_solve as plan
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


def _direct_sampling(op):
    if not op.toeplitz:
        return op
    # Separate kernel caches. Keep scaled sample weights verbatim.
    direct = op._turned()._turned()
    direct.toeplitz = direct.asked = False
    return direct


def _nonuniform(op, inputs):
    if op.adjoint or (op.toeplitz and op.asked is not True):
        raise ValueError("need a direct forward NUFFT or explicit toeplitz=True")
    given = vars(op).get("_live")
    if given is None:
        op._renew()
        # Even fixed point sets and weights must stay unchanged through
        # derivatives in the coil maps. Keep their version checks.
        inputs.append(op.traj)
        if op.weights is not None:
            inputs.append(op.weights)
        if op.basis is not None:
            inputs.append(op.basis)
        return _direct_sampling(op), None
    traj, weight, basis = given
    if (
        traj.device.type != "cpu"
        or traj.dtype != torch.float32
        or not torch.isfinite(traj).all()
        or any(
            v.device.type != "cpu"
            or v.dtype not in (torch.float32, torch.complex64)
            or not torch.isfinite(v).all()
            for v in (weight, basis)
            if v is not None
        )
    ):
        raise ValueError(
            "need finite CPU float32 trajectories and FP32 weights and basis"
        )
    start = len(inputs)
    inputs.extend(v for v in given if v is not None)
    # Bind FINUFFT to the same current points used by the derivatives.
    fixed = NUFFT(
        traj.detach(),
        op.ishape,
        weights=None if weight is None else weight.detach(),
        basis=None if basis is None else basis.detach(),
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
                w = None if op.weights is None else weights[i + 1]
                basis = (
                    None if op.basis is None else weights[i + 1 + int(w is not None)]
                )
                x = op._sample_product(x, weights[i], w, basis, reverse)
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
    apply: Callable | None
    policy: plan._Policy
    limit: int | None
    state: int
    reduction: ls._Aliases | tuple | None
    tile: int
    gram: ls.LinearOperator | None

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
                    gram = ls._Pair(self.fixed) if self.gram is None else self.gram
                    x, _ = ls._cg_normal(gram, r, shift, p.tol, p.iters, p.check)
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
        # The derivative of a fixed linear solve is independent of both
        # its input and its output. Keep only the source version checks.
        saved = weights if system.apply is None else (x, rhs, *weights)
        ctx.save_for_forward(*saved)
        ctx.save_for_backward(*saved)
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
        if ctx.system.apply is None:
            weights = ctx.saved_tensors
            w = _Solution.apply(ctx.system, None, g, *weights)
            grad = ctx.system.fixed(w) if ctx.project else w
            return (None, None, grad, *(None for _ in weights))
        _, weights, pull = _Solution._partials(ctx)
        w = _Solution.apply(ctx.system, None, g, *weights)
        return None, None, *pull(w)

    @staticmethod
    def jvp(ctx, _system, _primal, db, *dw):
        if ctx.system.apply is None:
            rhs = ctx.system.fixed.H(db) if ctx.project else db
            return _Solution.apply(ctx.system, None, rhs, *ctx.saved_tensors)
        x, weights, pull = _Solution._partials(ctx)
        # A raw forward-AD level is active. Transpose the linear pullback.
        _, push = torch.func.vjp(pull, torch.zeros_like(x))
        (rhs,) = push((db, *dw))
        return _Solution.apply(ctx.system, None, rhs, *weights)


def _accelerated(fixed, source, data, p, state, cap):
    """Use a full precision convolution only inside the CG recurrence."""
    if state > cap:
        raise MemoryError(f"cg needs {state} bytes of solver state")
    factors = fixed._factors()
    if tuple(map(type, factors)) not in ((NUFFT,), (NUFFT, Coils)):
        raise ValueError("Toeplitz CG requires NUFFT or non-Cartesian SENSE")
    if source.compress or source.storage is not None:
        raise ValueError("need uncompressed full precision Toeplitz storage")
    # Keep the actual residual, partials and stopping scale on the direct
    # pair. The cached normal is detached and local to this solve.
    transform = factors[0]._turned()._turned()
    transform.toeplitz = transform.asked = True
    transform.psf_tolerance = source.psf_tolerance
    transform.psf_upsampling = source.psf_upsampling
    transform._unrounded = True
    with _stream.reserve(data, state / data.nbytes):
        gram = (transform if len(factors) == 1 else transform @ factors[1]).N
    result = ls._normal_solve(
        fixed,
        data,
        p.damp,
        p.tol,
        p.iters,
        p.check,
        state,
        "cg",
        "Toeplitz CG with direct residual",
        None,
        False,
        cg_gram=gram,
    )
    if not result.converged:
        raise FloatingPointError("Toeplitz CG failed original normal residual")
    return plan.Decision(result, None, 0, (), 0, state), gram


def solve(a, b, policy, memory):
    if ls.live(a):
        if not policy.implicit:
            raise ValueError("trainable encodings require implicit=True")
        if policy.method in ("lsqr", "lsmr"):
            raise ValueError("trainable encodings support auto, direct or cg")
        bindings, fixed, apply, weights = _encoding(a)
        ls._validate(fixed, b, True)
        source = next(
            (f for f, _ in bindings if type(f) is NUFFT and f.asked is True), None
        )
    else:
        if policy.method not in ("auto", "cg") or policy.direct or policy.jacobi:
            raise ValueError("explicit Toeplitz requires unpreconditioned auto or cg")
        a._renew()
        parts = a._factors()
        if (
            type(a) not in (NUFFT, _Compose)
            or tuple(map(type, parts)) not in ((NUFFT,), (NUFFT, Coils))
            or parts[0].adjoint
            or parts[0].asked is not True
        ):
            raise ValueError("Toeplitz CG requires NUFFT or non-Cartesian SENSE")
        source = parts[0]
        transform = _direct_sampling(source)
        fixed = (
            transform
            if len(parts) == 1
            else _Compose([transform, parts[1]], simple=True)
        )
        weights = ls._validate(fixed, b, policy.implicit)
        # Renew the original as a whole to catch writes to unscaled weights.
        bindings = [(a, ls._bindings(a))]
        apply = None
    limit = plan._budget(memory)
    with _stream.memory(budget=limit, device="cpu"):
        cap = _stream.budget(b.device)
        # Every sensitivity here uses H^-1 on the image grid, including
        # fixed data pullbacks A H^-1 g. Never budget a dual data solve.
        numerical = replace(policy, trainable=True)
        state = ls._state_sizes(math.prod(fixed.ishape) * b.element_size(), b.nbytes)[
            "cg"
        ]
        gram = None
        if source is not None and not policy.direct and not policy.minimal:
            out, gram = _accelerated(fixed, source, b.detach(), numerical, state, cap)
        else:
            out = plan._choose(fixed, b.detach(), numerical, cap, replay=False)
    if apply is None and not ls.tracked(b):
        return out
    reduction = None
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
        gram,
    )
    x = _Solution.apply(system, out.x, b, *weights)
    return out._replace(result=out.result._replace(x=x))
