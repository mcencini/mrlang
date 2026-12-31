"""Checked response of a stationary signal fit."""

import math
from typing import NamedTuple

import torch

from ._autograd import live, tracked
from ._linop import (
    FFT,
    Coils,
    LinearOperator,
    Mix,
    Sampling,
    _Compose,
    as_given,
    refilled,
)
from ._nufft import NUFFT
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


class _Acquisition(NamedTuple):
    encoding: LinearOperator
    transform: LinearOperator
    unmasked: LinearOperator | None
    sample_shape: tuple | None
    pre_basis: LinearOperator | None
    sampling: LinearOperator | None
    basis_dtype: torch.dtype | None
    sample_dtype: torch.dtype | None = torch.float32


def _shared_coils(encoding, coils, dmaps):
    if (
        len(encoding.ishape) not in (3, 4)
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
    return (
        Coils(maps, encoding.ishape, storage=torch.complex64) if live(coils) else coils
    )


def _noncartesian(
    encoding, transform, coils, dmaps, dtraj, dweights, vary_weights, dbasis, vary_basis
):
    """E = weighted NUFFT @ Coils. Basis rows act on leading sample axes."""
    if (
        transform.adjoint
        or transform.spatial != encoding.ishape[1:]
        or refilled(transform)
        or "_written" in vars(transform)
    ):
        raise ValueError("need a forward spatial NUFFT shared over contrasts")
    coils = _shared_coils(encoding, coils, dmaps)
    given = vars(transform).get("_live")
    traj = (transform.traj if given is None else given[0]).detach()
    _check(traj, (*transform.samples, len(transform.spatial)), torch.float32)
    if dtraj is not None:
        _check(dtraj, traj.shape, torch.float32)
    if given is not None:
        _, weights, basis = given
        if tracked(weights) and not vary_weights:
            raise ValueError("need fixed NUFFT weights or request a weight product")
        if tracked(basis) and not vary_basis:
            raise ValueError("need fixed NUFFT basis or request a basis product")
        transform = NUFFT(
            traj,
            transform.ishape,
            weights=None if weights is None else weights.detach(),
            basis=None if basis is None else basis.detach(),
            toeplitz=False,
            tolerance=transform.tolerance,
            upsampling=transform.upsampling,
        )
    if live(encoding):
        encoding = _Compose([transform, coils], simple=True)
    unweighted = sample_shape = sample_dtype = None
    if vary_weights:
        if transform._sample_parameter is None:
            raise ValueError("need explicit NUFFT sample weights")
        sample_shape, sample_dtype = transform._sample_parameter
        if sample_dtype not in (torch.float32, torch.complex64):
            raise ValueError("need full-precision NUFFT sample weights")
        _check(transform.weights, transform.samples, torch.complex64)
        if dweights is not None:
            _check(dweights, sample_shape, sample_dtype)
        # Reuse the point plan without dividing through zero weights.
        bare = transform._turned()._turned()
        bare.weights = None
        bare._scale = 1.0 / math.sqrt(math.prod(bare.spatial))
        unweighted = _Compose([bare, coils], simple=True)
    if vary_basis:
        if transform.basis is None:
            raise ValueError("need an explicit NUFFT basis")
        if transform._basis_dtype not in (torch.float32, torch.complex64):
            raise ValueError("need a full-precision NUFFT basis")
        shape = transform.basis.shape
        _check(transform.basis, shape, transform._basis_dtype)
        if dbasis is not None:
            _check(dbasis, shape, transform._basis_dtype)
    return _Acquisition(
        encoding,
        transform,
        unweighted,
        sample_shape,
        coils,
        None,
        transform._basis_dtype,
        sample_dtype,
    )


def _cartesian(encoding, dmaps, dmask, vary_mask, dbasis, vary_basis):
    """Split E = sampling @ temporal mix @ FFT @ shared coils."""
    parts = encoding._factors()
    sampling = parts.pop(0) if type(parts[0]) is Sampling else None
    mix = parts.pop(0) if parts and type(parts[0]) is Mix else None
    if tuple(map(type, parts)) != (FFT, Coils):
        raise ValueError(
            "acquisition sensitivity requires Cartesian SENSE or non-Cartesian SENSE"
        )
    fft, coils = parts
    mask_shape = None
    if vary_mask:
        if sampling is None:
            raise ValueError("sampling sensitivity requires an explicit mask")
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
            sampling = Sampling(weights, sampling.ishape)
    elif sampling is not None and (live(sampling) or refilled(sampling)):
        raise ValueError("acquisition sensitivity requires fixed sampling")
    basis_dtype = None
    if vary_basis and mix is None:
        raise ValueError("basis sensitivity requires an explicit temporal basis")
    if mix is not None:
        weights = (mix._live if "_live" in vars(mix) else as_given(mix)).detach()
        if (
            mix.axis != 1
            or mix.packed
            or mix.mirrored
            or mix.runs
            or weights.ndim != 2
            or weights.dtype not in (torch.float32, torch.complex64)
            or refilled(mix)
            or "_written" in vars(mix)
        ):
            raise ValueError("need a dense full-precision temporal basis")
        basis_dtype = weights.dtype
        _check(weights, (mix.oshape[1], mix.ishape[1]), basis_dtype)
        if dbasis is not None:
            _check(dbasis, weights.T.shape, basis_dtype)
        if live(mix):
            if not vary_basis:
                raise ValueError("request a product for the trainable basis")
            mix = Mix(weights, mix.ishape, axis=1)
    if fft.axes != tuple(range(2, len(fft.ishape))):
        raise ValueError("need a spatial FFT shared over contrasts")
    coils = _shared_coils(encoding, coils, dmaps)
    # Rebuild from current detached values for all products in this solve.
    prefix = [f for f in (sampling, mix, fft) if f is not None]
    if live(encoding):
        encoding = _Compose([*prefix, coils], simple=True)
    transform = fft if len(prefix) == 1 else _Compose(prefix, simple=True)
    unmasked = _Compose([*prefix[1:], coils], simple=True) if vary_mask else None
    pre_basis = _Compose([fft, coils], simple=True) if vary_basis else None
    return _Acquisition(
        encoding, transform, unmasked, mask_shape, pre_basis, sampling, basis_dtype
    )


def _basis_change(acq, dbasis):
    if type(acq.transform) is NUFFT:
        delta = acq.transform._turned()._turned()
        delta.basis = dbasis.resolve_conj().resolve_neg()
        return _Compose([delta, acq.pre_basis], simple=True)
    delta = Mix(dbasis.T, acq.pre_basis.oshape, axis=1)
    factors = [delta, acq.pre_basis]
    if acq.sampling is not None:
        factors.insert(0, acq.sampling)
    return _Compose(factors, simple=True)


def _basis_pullback(acq, jv, error, signal, data):
    if type(acq.transform) is NUFFT:
        # Keep just one coefficient in sample space. Weights already
        # include the NUFFT normalization and apply on both terms.
        op = acq.transform
        basis = torch.empty_like(op.basis)
        row = (*basis.shape[1:], *(1,) * (len(op.samples) - basis.ndim + 1))
        maps = as_given(acq.pre_basis)[:, 0]

        def contract(images, samples):
            freq = op._transform((maps * images).contiguous())
            term = freq.conj() * samples
            if acq.basis_dtype == torch.float32:
                term = term.real
            return term.sum_to_size(row).reshape(basis.shape[1:])

        for i in range(len(basis)):
            basis[i] = -contract(jv[i], error) - contract(signal[i], data)
        return basis

    # E = P Mix(B.T) U. Sum over coils and space, preserving coefficient
    # and frame. Both occurrences of B contribute.
    pull = acq.sampling.H if acq.sampling is not None else None

    def contract(images, samples):
        return torch.einsum(
            "ck...,cf...->kf",
            _apply(acq.pre_basis, images).conj(),
            _apply(pull, samples),
        )

    basis = -contract(jv, error) - contract(signal, data)
    return basis.real.contiguous() if acq.basis_dtype == torch.float32 else basis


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
    dweights=None,
    dbasis=None,
    dtraj=None,
    map_cotangent=False,
    mask_cotangent=False,
    weight_cotangent=False,
    basis_cotangent=False,
    traj_cotangent=False,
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
    if not isinstance(basis_cotangent, bool):
        raise TypeError("basis_cotangent must be a bool")
    if dbasis is not None and not isinstance(dbasis, torch.Tensor):
        raise TypeError("dbasis must be a tensor")
    if not isinstance(traj_cotangent, bool):
        raise TypeError("traj_cotangent must be a bool")
    if dtraj is not None and not isinstance(dtraj, torch.Tensor):
        raise TypeError("dtraj must be a tensor")
    if not isinstance(weight_cotangent, bool):
        raise TypeError("weight_cotangent must be a bool")
    if dweights is not None and not isinstance(dweights, torch.Tensor):
        raise TypeError("dweights must be a tensor")
    vary_weights = dweights is not None or weight_cotangent
    vary_traj = dtraj is not None or traj_cotangent
    vary_mask = dmask is not None or mask_cotangent
    vary_basis = dbasis is not None or basis_cotangent
    vary_encoding = (
        dmaps is not None
        or map_cotangent
        or vary_mask
        or vary_basis
        or vary_traj
        or vary_weights
    )
    if vary_encoding and encoding is None:
        raise ValueError(
            "acquisition sensitivity requires Cartesian SENSE or non-Cartesian SENSE"
        )
    shape, back, norm = mixed.oshape, None, _voxel_norm
    if encoding is not None:
        if not isinstance(encoding, LinearOperator):
            raise TypeError("encoding must be a LinearOperator")
        encoding._renew()
        if encoding.ishape != mixed.oshape:
            raise ValueError("encoding input must match signal shape")
        if vary_encoding:
            parts = encoding._factors()
            if tuple(map(type, parts)) == (NUFFT, Coils):
                if vary_mask:
                    raise ValueError(
                        "use dweights or weight_cotangent for NUFFT sampling"
                    )
                acq = _noncartesian(
                    encoding,
                    *parts,
                    dmaps,
                    dtraj,
                    dweights,
                    vary_weights,
                    dbasis,
                    vary_basis,
                )
            else:
                if vary_weights:
                    raise ValueError(
                        "sample weight sensitivity requires non-Cartesian SENSE"
                    )
                if vary_traj:
                    raise ValueError(
                        "trajectory sensitivity requires non-Cartesian SENSE"
                    )
                acq = _cartesian(encoding, dmaps, dmask, vary_mask, dbasis, vary_basis)
            encoding, transform = acq.encoding, acq.transform
            unmasked = acq.unmasked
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
        if mask_cotangent or weight_cotangent:
            # E = w * U. Use U directly, even where w is zero.
            def contract(images, samples):
                term = _apply(unmasked, images).conj() * samples
                if acq.sample_dtype == torch.float32:
                    term = term.real
                return term.sum_to_size(acq.sample_shape)

            weights = -contract(jv, error) - contract(signal, data)
            if not torch.isfinite(weights).all():
                raise RuntimeError("nonfinite stationary sampling cotangent")
            result += (weights,)
        if basis_cotangent:
            basis = _basis_pullback(acq, jv, error, signal, data)
            if not torch.isfinite(basis).all():
                raise RuntimeError("nonfinite stationary basis cotangent")
            result += (basis,)
        if traj_cotangent:
            # One ramp per coordinate. Sum over coils and any independent
            # contrast batches, preserving every trajectory sample.
            traj = torch.empty_like(transform.traj)
            for d in range(len(transform.spatial)):
                ramp = transform._ramp(d)
                traj[..., d] = -(
                    _apply(encoding, ramp * jv).conj() * error
                ).real.sum_to_size(transform.samples)
                traj[..., d] -= (
                    _apply(encoding, ramp * signal).conj() * data
                ).real.sum_to_size(transform.samples)
            if not torch.isfinite(traj).all():
                raise RuntimeError("nonfinite stationary trajectory cotangent")
            result += (traj,)
        return result

    if dmaps is not None:
        change = dmaps[:, None]
        direction = direction - _apply(transform, change * signal)
    dw = dmask if dweights is None else dweights
    if dw is not None:
        direction = direction - dw * _apply(unmasked, signal)
    if dbasis is not None:
        change_basis = _basis_change(acq, dbasis)
        direction = direction - _apply(change_basis, signal)
    if dtraj is not None:
        for d, delta in enumerate(dtraj.unbind(-1)):
            direction = direction - delta * _apply(
                encoding, transform._ramp(d) * signal
            )
    pulled = _apply(back, direction)
    # Also vary the adjoint acting on the nonzero data residual.
    if dmaps is not None:
        pulled = pulled - (change.conj() * _apply(transform.H, error)).sum(0)
    if dw is not None:
        pulled = pulled - _apply(unmasked.H, dw.conj() * error)
    if dbasis is not None:
        pulled = pulled - _apply(change_basis.H, error)
    if dtraj is not None:
        for d, delta in enumerate(dtraj.unbind(-1)):
            pulled -= transform._ramp(d).conj() * _apply(back, delta * error)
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
