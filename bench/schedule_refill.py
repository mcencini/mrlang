"""CPU checks for generated inverse plans bound before weights are known."""

import json
import math
from unittest.mock import patch


def fixture(shape, coupled):
    import mrlang as mr
    import torch

    gen = torch.Generator().manual_seed(971)
    maps = torch.ones(1, *shape, dtype=torch.complex64)
    if coupled:
        basis = torch.randn(3, 5, dtype=torch.complex64, generator=gen) / 3
        mask = torch.rand(5, *shape, generator=gen) > 0.4
        b = basis.cdouble()
        symbol = torch.einsum("if,f...,jf->...ij", b.conj(), mask.cdouble(), b)
        largest = symbol.diagonal(dim1=-2, dim2=-1).real.max()
    else:
        basis = None
        mask = torch.rand(*shape, generator=gen) > 0.4
        symbol = mask.double()
        largest = symbol.max()
    op = mr.Sense(maps, mask=mask, basis=basis)
    c = mr.Circulant(op)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=gen)
    axes = tuple(range(-len(shape), 0))
    grad = mr.Gradient(op.ishape, axes)
    penalty = torch.zeros(shape, dtype=torch.float64)
    for axis, n in zip(axes, shape, strict=True):
        freq = torch.fft.fftshift(torch.fft.fftfreq(n, dtype=torch.float64))
        penalty += 4 * torch.sin(torch.pi * freq).square().reshape(
            -1, *([1] * (-1 - axis))
        )

    def centered(f, z):
        raw = f(torch.fft.ifftshift(z, dim=axes), dim=axes, norm="ortho")
        return torch.fft.fftshift(raw, dim=axes)

    def reference(rho, lam):
        z = centered(torch.fft.fftn, x.cdouble())
        shift = lam + rho * penalty
        floor = c.floor * largest
        if coupled:
            system = symbol + (shift + floor)[..., None, None] * torch.eye(3)
            z = (
                torch.linalg.solve(system, z.movedim(0, -1).unsqueeze(-1))
                .squeeze(-1)
                .movedim(-1, 0)
            )
        else:
            z = z / (symbol + shift).clamp_min(floor)
        return centered(torch.fft.ifftn, z)

    return c, grad, x, reference


def relative(y, target):
    return float((y - target).norm() / target.norm())


SHIFTS = ((0.0, 0.2), (0.15, 0.2), (0.15, 0.6), (0.0, 0.2))


def check(shape, coupled, held, negative=False):
    import torch
    from mrlang import _composed, _precond

    c, grad, x, reference = fixture(shape, coupled)
    bound = _precond.bind(c, (grad,), x)
    if held == "stripe":
        # Identical on the last axis only. A collapse must still be rejected.
        initial = torch.arange(bound.weights.numel() // shape[-1]).reshape(
            *bound.weights.shape[:-1], 1
        )
        bound.weights.copy_((initial % 7) / 7)
    else:
        bound.weights.fill_(held)
    address = bound.weights.data_ptr()
    op = bound.op

    def plan():
        plans = _composed.ways(op, x.device, lacking=False)
        op(x)
        return plans

    if negative:
        with patch.object(
            _composed, "refilled", lambda f: getattr(f, "_refilled", False)
        ):
            plans = plan()
    else:
        plans = plan()
    if not plans or any(isinstance(p, str) for p in plans.values()):
        raise AssertionError(plans)
    ready = op._kept.get("ready")
    if ready is None:
        raise AssertionError("automatic plan not retained")
    errors = {}
    original = x.clone()
    before = x.flip(-1)
    changes = []
    first = None
    for rho, lam in SHIFTS:
        bound.set(rho, lam)
        if bound.weights.data_ptr() != address:
            raise AssertionError("inverse storage changed")
        target = reference(rho, lam)
        if first is None:
            first = target
        changes.append(relative(target, first))

        def record(name, value, expected):
            err = relative(value, expected)
            if not math.isfinite(err) or (not negative and err > 2e-6):
                raise AssertionError((shape, coupled, held, name, err))
            if not torch.equal(x, original):
                raise AssertionError("input changed")
            errors[name] = max(errors.get(name, 0.0), err)

        record("automatic", op(x), target)
        if op._kept["ready"] is not ready:
            raise AssertionError("automatic plan changed")
        for name, p in plans.items():
            for add in (False, True):
                value = p._apply_native(x, before.clone(), add=add)
                record(name, value, target + before if add else target)
    if min(changes[1:3]) < 0.05 or changes[-1] > 1e-12:
        raise AssertionError("ineffective shift sequence")
    if negative and min(errors.values()) < 0.05:
        raise AssertionError("historical control did not detect a stale weight")
    return dict(
        shape=shape,
        coupled=coupled,
        held=held,
        negative=negative,
        errors=errors,
        changes=changes,
    )


def main():
    import torch

    torch.set_num_threads(1)
    for shape in ((18, 24), (17, 23), (8, 12, 16)):
        for held in (0.0, 1.0, "stripe"):
            for coupled, negative in ((False, False), (True, False), (False, True)):
                print(
                    json.dumps(check(shape, coupled, held, negative), allow_nan=False),
                    flush=True,
                )


if __name__ == "__main__":
    main()
