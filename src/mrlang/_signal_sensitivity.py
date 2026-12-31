"""Checked response of a stationary signal fit."""

import math

import torch

from ._autograd import live, tracked
from ._linop import FFT, Coils, LinearOperator, Sampling, _Compose, as_given, refilled
from ._solvers import cg


def _check(tensor, shape, dtype):
    if tensor.device.type != "cpu" or tensor.dtype != dtype:
        raise TypeError(f"expected a CPU tensor of dtype {dtype}")
    if tensor.shape != shape:
        raise ValueError(f"expected shape {tuple(shape)}")
    if tracked(tensor) or not torch.isfinite(tensor).all():
        raise ValueError("stationary sensitivities require finite detached inputs")


def _voxel_norm(v):
    return torch.linalg.vector_norm(v.double(), dim=-1, keepdim=True)


def _global_norm(v):
    return torch.linalg.vector_norm(v.double())


def _apply(op, v):
    if op is not None:
        v = op(v)
        # Native signal kernels expect exactly one complex image stack.
        if v.device.type != "cpu" or v.dtype != torch.complex64 or v.shape != op.oshape:
            raise ValueError(
                "encoding must return its declared shape on CPU in complex64"
            )
    return v.resolve_conj().resolve_neg()


def _cartesian(encoding, dmaps, dmask, vary_mask):
    """Split E = T Coils for a single map set shared over contrasts."""
    parts = encoding._factors()
    if tuple(map(type, parts)) not in ((Sampling, FFT, Coils), (FFT, Coils)):
        raise ValueError("acquisition sensitivity requires Cartesian SENSE")
    fft, coils = parts[-2:]
    mask_shape = None
    if vary_mask:
        if len(parts) != 3:
            raise ValueError("sampling sensitivity requires an explicit mask")
        sampling = parts[0]
        if (
            refilled(sampling)
            or "_written" in vars(sampling)
            or sampling._rounded
            or as_given(sampling).dtype != torch.float32
        ):
            raise ValueError("need full-precision real sampling weights")
        mask_shape = sampling._pattern_shape
        weights = (
            sampling._live_weights()
            if "_live" in vars(sampling)
            else as_given(sampling)
        ).detach()
        _check(weights, weights.shape, torch.float32)
        if dmask is not None:
            _check(dmask, mask_shape, torch.float32)
        if live(sampling):
            parts = [Sampling(weights, sampling.ishape), fft, coils]
    elif any(live(f) or refilled(f) for f in parts[:-1]):
        raise ValueError("map sensitivity requires fixed sampling")
    if (
        len(encoding.ishape) not in (3, 4)
        or fft.axes != tuple(range(2, len(fft.ishape)))
        or coils._ones != (1,)
        or coils.pairs
        or coils._rounded
        or refilled(coils)
        or "_written" in vars(coils)
    ):
        raise ValueError("need full-precision maps shared over contrasts")
    maps = coils._live_weights() if "_live" in vars(coils) else as_given(coils)
    shape = (coils.oshape[0], *encoding.ishape[1:])
    maps = maps.detach()
    _check(maps, (shape[0], 1, *shape[1:]), torch.complex64)
    if dmaps is not None:
        _check(dmaps, shape, torch.complex64)
    # Use the current values of trainable maps without recording a new
    # differentiation graph or retaining stale derived operators.
    if live(encoding):
        coils = Coils(maps, encoding.ishape, storage=torch.complex64)
        encoding = _Compose([*parts[:-1], coils], simple=True)
    transform = fft if len(parts) == 2 else _Compose(parts[:-1], simple=True)
    unmasked = _Compose([fft, coils], simple=True) if vary_mask else None
    return encoding, transform, unmasked, mask_shape


def _lower_bound(hessian, x):
    # Every voxel owns its own real symmetric block. Stream columns of
    # every block together, keeping only the diagonal and absolute sums.
    diag, sums = torch.empty_like(x), torch.zeros_like(x, dtype=torch.float64)
    unit = torch.zeros_like(x)
    for k in range(x.shape[-1]):
        unit[..., k] = 1
        column = hessian(unit)
        unit[..., k] = 0
        diag[..., k] = column[..., k]
        sums += column.abs()
    margin = (2 * diag.double() - sums).amin(-1, keepdim=True)
    scale = sums.amax(-1, keepdim=True)
    if not (margin > 64 * torch.finfo(x.dtype).eps * scale).all():
        raise RuntimeError("could not establish positive diagonal dominance")
    return margin


def response(
    model,
    solution,
    y,
    x0,
    direction,
    lam,
    iters,
    *,
    encoding=None,
    adjoint=False,
    dmaps=None,
    dmask=None,
    map_cotangent=False,
    mask_cotangent=False,
    dx0=None,
    dlam=0.0,
):
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if (
        not all(
            not isinstance(v, bool) and isinstance(v, int | float) and math.isfinite(v)
            for v in (lam, dlam)
        )
        or lam <= 0
    ):
        raise ValueError("expected finite real scalars with positive lam")
    mixed, bound, formula = model._second_order(solution, solution, None)
    x = mixed.x
    _check(x, x.shape, torch.float32)
    _check(x0, x.shape, x.dtype)
    if dx0 is not None:
        _check(dx0, x.shape, x.dtype)
    if not isinstance(map_cotangent, bool):
        raise TypeError("map_cotangent must be a bool")
    if dmaps is not None and not isinstance(dmaps, torch.Tensor):
        raise TypeError("dmaps must be a tensor")
    if not isinstance(mask_cotangent, bool):
        raise TypeError("mask_cotangent must be a bool")
    if dmask is not None and not isinstance(dmask, torch.Tensor):
        raise TypeError("dmask must be a tensor")
    vary_mask = dmask is not None or mask_cotangent
    vary_encoding = dmaps is not None or map_cotangent or vary_mask
    if vary_encoding and encoding is None:
        raise ValueError("acquisition sensitivity requires Cartesian SENSE")
    shape, back, norm = mixed.oshape, None, _voxel_norm
    if encoding is not None:
        if not isinstance(encoding, LinearOperator):
            raise TypeError("encoding must be a LinearOperator")
        encoding._renew()
        if encoding.ishape != mixed.oshape:
            raise ValueError("encoding input must match signal shape")
        if vary_encoding:
            encoding, transform, unmasked, mask_shape = _cartesian(
                encoding, dmaps, dmask, vary_mask
            )
        elif live(encoding):
            raise ValueError("stationary sensitivities require a fixed encoding")
        shape, back, norm = encoding.oshape, encoding.H, _global_norm
        if back.ishape != shape or back.oshape != mixed.oshape:
            raise ValueError("encoding adjoint shape mismatch")
    _check(y, shape, torch.complex64)
    target = x if adjoint else y
    _check(direction, target.shape, target.dtype)
    if vary_encoding:
        signal = formula.signal(x)
        error = _apply(encoding, signal) - y
        residual = _apply(back, error)
    else:
        residual = _apply(back, _apply(encoding, formula.signal(x)) - y)
    gradient = formula.adjoint(x, residual) + lam * (x - x0)

    def curvature(v):
        # The map belongs to this solve alone. A synchronous CPU product
        # consumes it before the next CG callback can change the direction.
        bound.copy_(v)
        return mixed.formula.adjoint(x, residual) + lam * bound

    def product(v):
        return _apply(encoding, formula.product(x, v))

    def hessian(v):
        return curvature(v) + formula.adjoint(x, _apply(back, product(v)))

    if encoding is None:
        margin = _lower_bound(hessian, x)
    else:
        # Only the residual curvature and penalty remain voxel-local.
        # The coupled (EJ)* EJ is positive semidefinite, so dropping
        # it gives a conservative lower bound without probing all voxels.
        margin = _lower_bound(curvature, x).amin()
    tol = 2e-5
    if not (norm(gradient) <= tol * margin * (1 + norm(x))).all():
        raise RuntimeError("candidate failed the stationarity check")

    if adjoint:
        # H is symmetric under the real pairing, so the same checked
        # response solve supplies every cotangent.
        v = _solve(hessian, direction, iters, tol, norm)
        jv = formula.product(x, v)
        data = _apply(encoding, jv)
        prior = lam * v
        penalty = float(((x0.double() - x.double()) * v.double()).sum())
        if not (
            torch.isfinite(data).all()
            and torch.isfinite(prior).all()
            and math.isfinite(penalty)
        ):
            raise RuntimeError("nonfinite stationary cotangent")
        result = data, prior, penalty
        if map_cotangent:
            # The maps occur in E.H and E. Reduce over contrasts only,
            # preserving one complex spatial cotangent per coil.
            pull = transform.H
            maps = -(_apply(pull, error) * jv.conj()).sum(1)
            maps -= (_apply(pull, data) * signal.conj()).sum(1)
            if not torch.isfinite(maps).all():
                raise RuntimeError("nonfinite stationary map cotangent")
            result += (maps,)
        if mask_cotangent:
            # E = mask * U. Use U directly, even where mask is zero.
            mask = -(_apply(unmasked, jv).conj() * error).real.sum_to_size(mask_shape)
            mask -= (_apply(unmasked, signal).conj() * data).real.sum_to_size(
                mask_shape
            )
            if not torch.isfinite(mask).all():
                raise RuntimeError("nonfinite stationary mask cotangent")
            result += (mask,)
        return result

    if dmaps is not None:
        change = dmaps[:, None]
        direction = direction - _apply(transform, change * signal)
    if dmask is not None:
        direction = direction - dmask * _apply(unmasked, signal)
    pulled = _apply(back, direction)
    # Also vary the adjoint acting on the nonzero data residual.
    if dmaps is not None:
        pulled = pulled - (change.conj() * _apply(transform.H, error)).sum(0)
    if dmask is not None:
        pulled = pulled - _apply(unmasked.H, dmask * error)
    if vary_encoding:
        del signal, error
    rhs = formula.adjoint(x, pulled) - dlam * (x - x0)
    if dx0 is not None:
        rhs += lam * dx0
    return _solve(hessian, rhs, iters, tol, norm)


def _solve(hessian, rhs, iters, tol, norm):
    # Balance independent blocks so that a large response cannot hide
    # a stalled voxel in CG's global residual. A coupled problem
    # requires a single scalar to preserve its equation.
    scale = norm(rhs)
    if not torch.isfinite(scale).all():
        raise RuntimeError("nonfinite sensitivity right hand side")
    if not scale.any():
        return torch.zeros_like(rhs)
    b = (rhs / scale.masked_fill(scale == 0, 1)).float()
    step = cg(hessian, b, iters=iters, check=1, tol=tol / 10)
    dx = (step * scale).float()
    if not (norm(hessian(dx) - rhs) <= tol * scale).all():
        raise RuntimeError("sensitivity solve failed the residual check")
    return dx
