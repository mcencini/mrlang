"""Checked, explicit CPU and CUDA products at smooth contractive fixed points."""

import math

import torch

from ._autograd import tracked
from ._solvers import soft_threshold


def _check(x, like=None):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type not in ("cpu", "cuda")
        or x.layout != torch.strided
        or x.dtype
        not in (torch.float32, torch.float64, torch.complex64, torch.complex128)
        or not x.numel()
        or tracked(x)
        or x.is_inference()
        or not torch.isfinite(x).all()
        or (
            like is not None
            and (
                x.shape != like.shape
                or x.dtype != like.dtype
                or x.device != like.device
            )
        )
    ):
        raise ValueError(
            "need finite detached tensors of matching shapes, devices and dtypes"
        )


def _norm(x):
    dtype = torch.complex128 if x.is_complex() else torch.float64
    value = float(torch.linalg.vector_norm(x, dtype=dtype))
    if not math.isfinite(value) or (value == 0 and torch.count_nonzero(x)):
        raise FloatingPointError("nonfinite or underflowing fixed-point norm")
    return value


def _number(x):
    return isinstance(x, float | int) and not isinstance(x, bool) and math.isfinite(x)


@torch.no_grad()
def fixed_point_response(
    step,
    solution: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    *,
    contraction: float,
    radius: float,
    tangent=None,
    cotangent=None,
    mixed=None,
    tol: float = 1e-5,
    iters: int = 100,
):
    """Differentiate the nearby fixed point of a smooth contractive CPU or CUDA step.

    Supply a pure deterministic step(x, *parameters) and a detached
    candidate solution. You must establish twice continuous differentiability
    and a Euclidean state Lipschitz bound contraction < 1 throughout the
    closed ball of the specified radius about the candidate at these parameters.
    The step must be smooth in state and parameters on a neighborhood of it.
    These are mathematical premises. Sampled checks cannot establish them.

    Give one of tangent=(dp, ...), cotangent=v, or mixed=((dp, ...), (dq, ...)).
    Returns respectively a JVP, a tuple of parameter VJPs, or the mixed second
    response along constant directions. Complex pairing is real. Only explicit
    detached products are supported. The fixed point can have been obtained
    by any method. No derivative of its finite iterations, line search,
    initialization or stopping test.

    The contraction gap scales the primal and response residual tolerances.
    iters bounds each response solve separately. Poor contraction,
    insufficient primal accuracy and failed response solves raise.
    """
    if (
        torch.is_inference_mode_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
    ):
        raise ValueError(
            "explicit responses require ordinary tensors outside transforms"
        )
    if not isinstance(parameters, tuple) or not parameters:
        raise ValueError("supply a nonempty tuple of parameters")
    if sum(t is not None for t in (tangent, cotangent, mixed)) != 1:
        raise ValueError("request exactly one of tangent, cotangent or mixed")
    if (
        not _number(tol)
        or not 0 < tol < 1
        or not _number(radius)
        or radius <= 0
        or not isinstance(iters, int)
        or isinstance(iters, bool)
        or iters < 1
    ):
        raise ValueError(
            "need positive radius, tol below one and positive integer iters"
        )
    _check(solution)
    for p in parameters:
        _check(p)
        if p.device != solution.device:
            raise ValueError("parameters must share the solution device")
    eps = max(torch.finfo(x.dtype).eps for x in (solution, *parameters))
    if not _number(contraction) or not 0 <= contraction < 1 - math.sqrt(eps):
        raise ValueError("need a well-conditioned strict contraction")
    gap = 1 - contraction

    def direction(values):
        if not isinstance(values, tuple) or len(values) != len(parameters):
            raise ValueError("need a direction tuple matching the parameters")
        for value, p in zip(values, parameters, strict=True):
            _check(value, p)

    def verify(point):
        _check(point, solution)
        residual = _norm(point - solution)
        if residual >= gap * radius or residual > gap * tol * max(1, _norm(solution)):
            raise RuntimeError("candidate failed fixed-point residual or radius check")

    def solve(action, rhs):
        # ||(I - K)^-1|| <= 1 / gap, including the real transpose.
        # Test the equation of the returned vector, never an update count.
        scale = _norm(rhs)
        value = rhs
        for _ in range(iters):
            product = action(value)
            if _norm(product) > (contraction + 32 * eps) * _norm(value):
                raise RuntimeError("response violates the stated contraction bound")
            if _norm((value - product) - rhs) <= tol * gap * scale:
                return value
            value = rhs + product
        raise RuntimeError("fixed-point response residual did not converge")

    base = (solution, *parameters)
    with torch.autocast(solution.device.type, enabled=False):
        if cotangent is not None:
            _check(cotangent, solution)
            point, pull = torch.func.vjp(step, *base)
            verify(point)
            dual = solve(lambda v: pull(v)[0], cotangent)
            products = pull(dual)[1:]
            for grad, p in zip(products, parameters, strict=True):
                _check(grad, p)
            return products

        def action(v):
            return torch.func.jvp(lambda x: step(x, *parameters), (solution,), (v,))[1]

        def push(values):
            direction(values)
            point, rhs = torch.func.jvp(
                step, base, (torch.zeros_like(solution), *values)
            )
            verify(point)
            return solve(action, rhs)

        if tangent is not None:
            return push(tangent)
        if not isinstance(mixed, tuple) or len(mixed) != 2:
            raise ValueError("mixed requires two directions")
        left, right = mixed
        u = (push(left), *left)
        v = (push(right), *right)

        def first(*args):
            return torch.func.jvp(step, args, u)[1]

        # D²step[(x_p,p),(x_q,q)] includes state and parameter curvature.
        rhs = torch.func.jvp(first, base, v)[1]
        return solve(action, rhs)


def ist_response(
    diagonal,
    b,
    weight,
    *,
    solution,
    step,
    joint_axes=(),
    tangent=None,
    cotangent=None,
    mixed=None,
    tol=1e-5,
    iters=100,
):
    """Fixed-active-set sensitivity of a group L1 minimizer for a diagonal normal.

    Supply a detached image, positive real diagonal and scalar weight, and a
    positive contractive step. Directions are (diagonal, b, weight) following
    fixed_point_response. The point is the image after the last proximal
    operation. Requires a strict active-set gap.
    """
    _check(solution)
    _check(b, solution)
    _check(diagonal, solution.real)
    _check(weight, solution.real.new_empty(()))
    if not _number(step) or step <= 0 or weight <= 0 or not (diagonal > 0).all():
        raise ValueError("need a positive diagonal, step and weight")
    if (
        not isinstance(joint_axes, tuple)
        or any(
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or not -b.ndim <= axis < b.ndim
            for axis in joint_axes
        )
        or len({axis % b.ndim for axis in joint_axes}) != len(joint_axes)
    ):
        raise ValueError("need distinct joint axes")
    # Prox is nonexpansive. Every group's norm changes by at most q times
    # the state displacement, so half the minimum gap stays on one branch.
    q = float((1 - step * diagonal.double()).abs().amax())
    z = solution + step * (b - diagonal * solution)
    sizes = z.norm(dim=joint_axes) if joint_axes else z.abs()
    threshold = step * weight
    if threshold < torch.finfo(weight.dtype).tiny or not torch.isfinite(threshold):
        raise ValueError("need a representable positive threshold")
    gap = (sizes - threshold).abs()
    if not (gap > 32 * torch.finfo(weight.dtype).eps * (sizes + threshold)).all():
        raise ValueError("uncertain active set at the threshold")

    def update(x, d, y, w):
        return soft_threshold(x + step * (y - d * x), step * w, joint_axes)

    return fixed_point_response(
        update,
        solution,
        (diagonal, b, weight),
        contraction=q,
        radius=float(gap.amin()) / 2,
        tangent=tangent,
        cotangent=cotangent,
        mixed=mixed,
        tol=tol,
        iters=iters,
    )


def calibration_response(
    sources,
    targets,
    ridge,
    *,
    solution,
    tangent=None,
    cotangent=None,
    mixed=None,
    tol=1e-5,
    iters=500,
):
    """Differentiate a positive relative-ridge calibration, including its scale.

    Columns of S and T are corresponding training samples. Supply detached
    kernels W minimizing ||W S - T||² + ridge * ||S||² / rows(S) * ||W||².
    Directions are (sources, targets, ridge) as in fixed_point_response.
    The calibration geometry is fixed. No derivative of discrete offset choices.
    """
    for x in (sources, targets, ridge, solution):
        _check(x)
    if (
        sources.ndim != 2
        or targets.ndim != 2
        or solution.ndim != 2
        or sources.shape[1] != targets.shape[1]
        or solution.shape != (len(targets), len(sources))
        or sources.dtype != targets.dtype
        or solution.dtype != sources.dtype
        or ridge.ndim != 0
        or ridge.dtype != sources.real.dtype
        or ridge <= 0
    ):
        raise ValueError(
            "need matching calibration matrices and a positive scalar ridge"
        )
    n = len(sources)
    if (
        sources.real.dtype == torch.float32
        and torch.get_float32_matmul_precision() != "highest"
    ):
        raise ValueError("calibration responses require full FP32 matrix products")
    size = _norm(sources)
    limits = torch.finfo(sources.dtype)
    if not limits.tiny <= size <= limits.max:
        raise ValueError("need nonzero finite calibration energy")
    # Spectral bounds [lambda, ||S||_F² + lambda] hold without a Gram.
    # This fixed scaling cancels from the defining equation and products.
    q = 1 / (1 + float(ridge) / n)

    def update(w, s, t, r):
        s, t = s / size, t / size
        norm2 = (
            s.real.square().sum() + s.imag.square().sum()
            if s.is_complex()
            else s.square().sum()
        )
        lam = (r / n) * norm2
        return w + q * ((t - w @ s) @ s.mH - lam * w)

    return fixed_point_response(
        update,
        solution,
        (sources, targets, ridge),
        contraction=q,
        radius=max(1, _norm(solution)),
        tangent=tangent,
        cotangent=cotangent,
        mixed=mixed,
        tol=tol,
        iters=iters,
    )
