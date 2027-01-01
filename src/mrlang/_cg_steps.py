"""Finite conjugate-gradient iterates with an explicit differentiation target."""

import math

import torch
from torch.utils.checkpoint import checkpoint

from . import _origin
from ._apply import _leading
from ._autograd import live
from ._linop import LinearOperator
from ._solvers import _dot, square


def cg_steps(
    normal: LinearOperator,
    b: torch.Tensor,
    *,
    iters: int,
    lam: float | torch.Tensor = 0.0,
    x0: torch.Tensor | None = None,
    precond: LinearOperator | None = None,
    checkpoint_every: int | None = None,
) -> torch.Tensor:
    """Take exactly ``iters`` CG steps on ``normal + lam I``.

    Supply a Hermitian positive definite shifted system and complex64 CPU or CUDA
    images. Leading batch entries run independently. Derivatives follow the
    finite recurrence, including the initial guess, shift and operator weights.
    Optional ``precond`` is a Hermitian positive definite linear operator
    applied to each residual. Its weights participate in differentiation.
    Build a trainable operator with gradient recording enabled. The steps
    require the corresponding derivatives of the operator. Recording
    retains intermediate images for each step. For reverse mode only,
    ``checkpoint_every=k`` saves recurrence state at segment boundaries
    and recomputes up to k steps at a time during backward. This requires
    a deterministic operator unchanged until backward completes.
    Keep the inputs and operators fixed throughout differentiation. A
    write to a versioned operator source or shift after forward raises
    on backward. Custom operator state must also be kept unchanged.
    No convergence test is made.
    A zero residual before a requested step, nonpositive curvature or
    nonfinite arithmetic raises instead of changing the step count.

    Use :func:`cg` for the implicit derivative of a converged solve.
    """
    if not isinstance(normal, LinearOperator):
        raise TypeError("expected a linear normal operator")
    square(normal)
    if precond is not None:
        if not isinstance(precond, LinearOperator):
            raise TypeError("precond must be a linear operator")
        if precond.ishape != normal.ishape or precond.oshape != normal.ishape:
            raise ValueError("precond must map one image to the same shape")
    _check_steps(iters, checkpoint_every)
    if (
        b.device.type not in ("cpu", "cuda")
        or b.dtype != torch.complex64
        or b.layout != torch.strided
    ):
        raise TypeError("cg_steps needs complex64 CPU or CUDA images")
    if x0 is not None and (
        x0.shape != b.shape
        or x0.dtype != b.dtype
        or x0.device != b.device
        or x0.layout != b.layout
    ):
        raise ValueError("x0 must match the right side")
    if isinstance(lam, torch.Tensor):
        if lam.device != b.device or lam.ndim or not lam.is_floating_point():
            raise ValueError("lam must be a real scalar on the image device")
        value = float(lam.detach())
    elif type(lam) in (float, int):
        value = float(lam)
    else:
        raise TypeError("expected a real shift")
    if not 0 <= value <= torch.finfo(torch.float32).max:
        raise ValueError("lam must be finite, nonnegative and fit in float32")
    shift = lam
    # Two scalar tensors promote differently from an image and a scalar.
    # Keep the recurrence in image precision even for a rank-zero image.
    if isinstance(lam, torch.Tensor):
        lam = lam.float()
    if not b.numel() or (
        tuple(b.shape) != normal.ishape and _leading(normal, b) is None
    ):
        raise ValueError("expected nonempty images matching the normal operator")

    # MRLang normally skips live weights under no_grad. A forward tangent
    # of the operator still needs that path, even without a reverse graph.
    forward_only = (
        not torch.is_grad_enabled() and torch.autograd.forward_ad._current_level >= 0
    )

    def run(op, p):
        if forward_only and live(op):
            with torch.enable_grad():
                image = op(p)
            return image.clone()
        return op(p)

    # Check before a checkpoint recomputation too. A higher derivative
    # can revisit a segment without going through the output hook.
    check = None

    def apply(p):
        if check is not None:
            check()
        return run(normal, p) + lam * p

    def residual(r):
        z = r if precond is None else run(precond, r)
        return z, _dot(r, z)

    solve = _cg_solver(apply, residual, iters, checkpoint_every)
    if tuple(b.shape) == normal.ishape:
        x = solve(b, x0)
    else:
        images = b.reshape(-1, *normal.ishape)
        starts = [None] * len(images) if x0 is None else x0.reshape_as(images)
        x = torch.stack(
            [solve(y, s) for y, s in zip(images, starts, strict=True)]
        ).reshape_as(b)
    if x.requires_grad:
        check = _replay_check(
            "cg_steps", {"normal": normal, "preconditioner": precond}, {"shift": shift}
        )
        x.register_hook(lambda grad: check())
    return x


def _replay_check(solver, operators, inputs):
    # A fixed operator can be called back in reverse without its tensors
    # appearing as saved PyTorch inputs. A renewed op may have *new*
    # counters, so keep the old ones, without holding the image storage.
    versions = []
    for name, op in operators.items():
        origin = getattr(op, "_origin", None)
        if origin is not None:
            versions.extend((name, c, c._version) for c, _ in origin.counts.values())
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor) and not value.is_inference():
            versions.append((name, _origin.counter(value), value._version))

    def check():
        for name, counter, version in versions:
            if counter._version != version:
                raise RuntimeError(f"{solver} {name} changed after forward")

    return check


def _check_steps(iters, checkpoint_every):
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if checkpoint_every is not None:
        if (
            isinstance(checkpoint_every, bool)
            or not isinstance(checkpoint_every, int)
            or checkpoint_every < 1
        ):
            raise ValueError("checkpoint_every must be a positive integer")
        if torch.autograd.forward_ad._current_level >= 0:
            raise NotImplementedError("CG checkpointing supports reverse mode only")


def _step_ratio(numerator, denominator):
    # A finite ratio of tiny residual products can have an intermediate
    # reciprocal square outside float32 in reverse-over-reverse AD.
    # Widen only this scalar operation, preserving the recurrence dtype.
    return (numerator.double() / denominator.double()).to(numerator.dtype)


def _cg_solver(apply, residual, iters, checkpoint_every):
    """Bind a fixed action for a single real or complex CG recurrence."""

    def segment(x, r, p, rr, begin, end):
        for i in range(begin, end):
            if not 0 < float(rr.detach()) < math.inf:
                raise ArithmeticError(
                    f"invalid residual inner product before step {i + 1}"
                )
            q = apply(p)
            curvature = _dot(p, q)
            if not 0 < float(curvature.detach()) < math.inf:
                raise ArithmeticError(f"invalid CG curvature at step {i + 1}")
            alpha = _step_ratio(rr, curvature)
            x = x + alpha * p
            if i + 1 < iters:
                r = r - alpha * q
                z, size = residual(r)
                p = z + _step_ratio(size, rr) * p
                rr = size
        return x, r, p, rr

    def solve(rhs, start):
        x = torch.zeros_like(rhs) if start is None else start
        r = rhs if start is None else rhs - apply(start)
        z, size = residual(r)
        state = (x, r, z, size)
        if checkpoint_every is None or not torch.is_grad_enabled():
            state = segment(*state, 0, iters)
        else:
            for begin in range(0, iters, checkpoint_every):
                state = checkpoint(
                    segment,
                    *state,
                    begin,
                    min(begin + checkpoint_every, iters),
                    use_reentrant=False,
                )
        x = state[0]
        if not bool(torch.isfinite(x).all()):
            raise ArithmeticError("nonfinite CG iterate")
        return x

    return solve
