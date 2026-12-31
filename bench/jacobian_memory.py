"""Measure correction tensor budgets on synthetic four-coil CPU acquisitions."""

import json

import torch


def _residual(times, x, maps, mask, dy, step):
    """Check (B* B + I)s = B* dy with analytic water derivatives and centered FFTs."""
    rate, field, water = x.cdouble()
    t = times.double()[:, None, None]
    decay = torch.exp(t * (2j * torch.pi * field.real - rate.real))
    jac = torch.stack(
        (-t * water * decay, 2j * torch.pi * t * water * decay, decay), dim=1
    )
    coils = maps.cdouble()[:, None]
    axes = (-2, -1)

    def centered(transform, values):
        shifted = torch.fft.ifftshift(values, dim=axes)
        return torch.fft.fftshift(transform(shifted, dim=axes, norm="ortho"), dim=axes)

    def adjoint(data):
        image = (centered(torch.fft.ifftn, mask * data) * coils.conj()).sum(0)
        v = torch.einsum("ij...,i...->j...", jac.conj(), image)
        v[:2].imag.zero_()
        return v

    s = step.cdouble()
    direction = s.clone()
    direction[:2].imag.zero_()
    echo = torch.einsum("ij...,j...->i...", jac, direction)
    k = centered(torch.fft.fftn, coils * echo) * mask
    b = adjoint(dy.cdouble())
    return float((b - adjoint(k) - s).norm() / b.norm())


def _problem(n, varying):
    import mrlang as mr

    g = torch.Generator().manual_seed(883)
    times = torch.linspace(0.005, 0.04, 8)
    model = mr.MultiEcho(times, (n, n))
    x = model.initial(R2=25, field=4, water=1 + 0.3j)
    if varying:
        # After the first update the coefficient blocks can differ at every voxel.
        x[0] += torch.linspace(-5, 5, n * n).view(n, n)
    maps = torch.randn(4, n, n, generator=g, dtype=x.dtype)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(model.oshape, generator=g) > 0.3).float()
    encoding = mr.Sense(maps, image_shape=model.oshape, mask=mask)
    dy = torch.randn(encoding.oshape, dtype=x.dtype, generator=g)

    return times, model, x, maps, mask, encoding, dy


def compare(n, *, varying=False):
    import mrlang as mr

    times, model, x, maps, mask, encoding, dy = _problem(n, varying)

    def solve(limit, cap=None):
        out = mr.jacobian_step(
            model,
            x,
            dy,
            lam=1.0,
            encoding=encoding,
            max_error=limit,
            max_bytes=cap,
            tol=2e-5,
        )
        if limit and (
            not out.compact_residuals
            or out.compact_residuals[-1] != out.relative_residual
        ):
            raise RuntimeError("comparison requires an accepted compact step")
        residual = _residual(times, x, maps, mask, dy, out.step)
        if not residual <= 2e-5:
            raise RuntimeError(f"independent residual {residual} exceeds tolerance")
        if cap is not None and (
            out.total_bytes != cap or out.state_bytes != 6 * x.nbytes
        ):
            raise RuntimeError("expected the six-vector plan at the specified budget")
        # The generated encoding normal should fit inside the three
        # signal buffers already needed for the unencoded pullback.
        if out.workspace_bytes > 3 * times.numel() * n * n * x.element_size():
            raise RuntimeError("expected no full coil stack during the solve")
        return out, dict(
            side=n,
            varying=varying,
            reference_bytes=out.reference_bytes,
            max_error=limit,
            max_bytes=cap,
            execution_bytes=out.total_bytes,
            compact_bytes=out.compact_bytes,
            workspace_bytes=out.workspace_bytes,
            compact_residuals=out.compact_residuals,
            reported_residual=out.relative_residual,
            independent_residual=residual,
        )

    reference, row = solve(0.0)
    yield row
    mixed, row = solve(0.04)
    yield row
    tight, row = solve(0.04, mixed.total_bytes - x.nbytes)
    if tight.compact_bytes != mixed.compact_bytes or not torch.equal(
        tight.step.view(torch.uint8), mixed.step.view(torch.uint8)
    ):
        raise RuntimeError("regenerating the target changed the compact step")
    yield row
    # Two 16-bit components per compact coil coefficient.
    map_bytes = 4 * maps.numel()
    matrix_bytes = 4 * len(times) * len(x) * (n * n if varying else 1)
    if mixed.compact_bytes != matrix_bytes + map_bytes:
        raise RuntimeError("unexpected storage for compact maps and matrix")
    if varying:
        # Regenerate one eighth of the rounded matrix in each pass.
        matrix_bytes //= 8
        cap = reference.total_bytes + matrix_bytes + map_bytes
        tiled, row = solve(0.04, cap)
        if tiled.compact_bytes != matrix_bytes + map_bytes or not torch.equal(
            tiled.step.view(torch.uint8), tight.step.view(torch.uint8)
        ):
            raise RuntimeError("expected the same step from a single BF16 tile")
        yield row
    else:
        maps_only, row = solve(0.04, reference.total_bytes + map_bytes)
        if maps_only.compact_bytes != map_bytes:
            raise RuntimeError("expected only compact coil maps")
        yield row
    matrix_only, row = solve(0.04, reference.total_bytes + matrix_bytes)
    if matrix_only.compact_bytes != matrix_bytes:
        raise RuntimeError("expected only a compact matrix")
    yield row


if __name__ == "__main__":
    torch.set_num_threads(1)
    for side in (64, 128):
        for varying in (False, True):
            for row in compare(side, varying=varying):
                print(json.dumps(row, allow_nan=False), flush=True)
