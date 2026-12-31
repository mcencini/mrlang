"""Small CPU transform audits against complete complex128 Fourier matrices."""

import math

import mrlang as mr
import pytest
import torch


def represented(fn, shape):
    """Responses to all canonical inputs. The host may not be exactly linear."""
    rows = torch.eye(math.prod(shape), dtype=torch.complex64)
    return torch.stack([fn(x.view(shape)).flatten() for x in rows], 1).cdouble()


def size(x):
    return float(x.norm())


def reference(shape, k):
    axes = [torch.arange(n, dtype=torch.float64) - n // 2 for n in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flatten(0, -2)
    positions = (grid / torch.tensor(shape)).flip(-1)
    if k is None:
        k = grid.flip(-1)
    return (
        torch.exp((-2j * math.pi) * (k.double() @ positions.T)) / math.sqrt(len(grid)),
        positions,
    )


def measure(shape, tolerance, seed):
    g = torch.Generator().manual_seed(seed)
    n = math.prod(shape)
    k = None
    if tolerance:
        k = (torch.rand(29, len(shape), generator=g) - 0.5) * torch.tensor(shape[::-1])
        # Include the origin and a repeated sample, without assuming orthogonality.
        k[0] = 0
        k[1] = k[2]
        op = mr.NUFFT(
            k,
            shape,
            toeplitz=False,
            tolerance=tolerance,
            upsampling=2 if tolerance < 1e-3 else 1.25,
        )
    else:
        op = mr.FFT(shape, axes=tuple(range(len(shape))), centred=True)
    ref, position = reference(shape, k)
    F = represented(op, shape)
    B = represented(op.H, op.oshape)
    f = size(F - ref)
    b = size(B - ref.mH)
    # Triangle bound for B F - D* D. D has m rows of unit norm.
    norm = math.sqrt(len(ref))
    gram = b * (norm + f) + norm * f
    assert size(B @ F - ref.mH @ ref) <= gram
    x = torch.randn(shape, generator=g, dtype=torch.complex64, requires_grad=True)
    y = torch.randn(op.oshape, generator=g, dtype=torch.complex64)
    # Exercise cancellation and a wide range of magnitudes too.
    with torch.no_grad():
        x.mul_(torch.logspace(-3, 1, n).view(shape))
    X = x.detach().flatten().cdouble()
    Y = y.flatten().cdouble()
    z = op(x)
    Z = z.detach().flatten().cdouble()
    loss = (z - y).abs().square().sum() / 2
    (dx,) = torch.autograd.grad(loss, x)
    actual = dx.flatten().cdouble()
    U = op.H(y).flatten().cdouble()
    # The measured departure from the basis surrogate includes roundoff in
    # the residual and in the pullback of the objective.
    first = size(Z - F @ X)
    second = size(actual - B @ (Z - Y))
    budget = gram * size(X) + b * size(Y) + (norm + b) * first + second
    gradient = size(actual - ref.mH @ (ref @ X - Y))
    assert gradient <= budget
    errors = [
        size(Z - ref @ X) / size(X),
        size(U - ref.mH @ Y) / size(Y),
        f / norm,
        b / norm,
        gradient / (norm * size(X) + size(Y)),
    ]
    # Fixed independent accuracy gates. The a posteriori bound alone cannot
    # detect an inaccurate operator if the measured discrepancy is large.
    limit = {None: 1e-6, 1e-3: 1e-2, 1e-6: 1e-5}[tolerance]
    assert max(errors) < limit, errors
    result = [*errors, first / size(X), second / size(Z - Y), gradient, budget]
    if tolerance:
        k = k.requires_grad_()
        variable = mr.NUFFT(
            k,
            shape,
            toeplitz=False,
            tolerance=tolerance,
            upsampling=2 if tolerance < 1e-3 else 1.25,
        )
        (dk,) = torch.autograd.grad(torch.vdot(y, variable(x.detach())).real, k)
        # Exact trajectory pullback of the real scalar objective. Each
        # component is a Fourier sum weighted by the corresponding position.
        dq = (-2j * math.pi) * (ref @ (X[:, None] * position))
        wanted = (Y[:, None].conj() * dq).real
        approximation = (
            Y[:, None].conj() * ((-2j * math.pi) * (F @ (X[:, None] * position)))
        ).real
        residual = size(dk.double() - approximation)
        err = size(dk.double() - wanted)
        bound = (
            2 * math.pi * float(Y.abs().max()) * f * size(X[:, None] * position)
            + residual
        )
        assert err <= bound
        assert err / size(wanted) < limit
        result += [err / size(wanted), err, bound]
    return result


@pytest.mark.parametrize("library", ["torch", "built-in"])
@pytest.mark.parametrize("shape", [(5, 7), (4, 5, 6)])
@pytest.mark.parametrize("tolerance", [None, 1e-3, 1e-6])
def test_transform_envelope(shape, tolerance, library):
    before = mr.fft_library()
    try:
        try:
            mr.fft_library(library)
        except RuntimeError:
            pytest.skip(f"missing CPU FFT library {library}")
        results = [measure(shape, tolerance, seed) for seed in (173041, 173042, 173043)]
        print(
            library,
            shape,
            tolerance,
            *[f"{max(col):.4g}" for col in zip(*results, strict=True)],
        )
    finally:
        mr.fft_library(before)


@pytest.mark.parametrize("lam", [0.1, 2.0])
@pytest.mark.parametrize("tol,over", [(1e-3, 1.25), (1e-6, 2.0)])
def test_reconstruction_residual(lam, tol, over):
    """Check against the actual high-precision equation, even after an early stop."""
    g = torch.Generator().manual_seed(173046)
    shape = (7, 9)
    k = (torch.rand(89, 2, generator=g) - 0.5) * torch.tensor(shape[::-1])
    y = torch.randn(89, generator=g, dtype=torch.complex64)
    A = mr.NUFFT(k, shape, toeplitz=False, tolerance=tol, upsampling=over)
    ref, _ = reference(shape, k)
    H = ref.mH @ ref + lam * torch.eye(math.prod(shape), dtype=torch.float64)
    b = ref.mH @ y.cdouble()
    exact = torch.linalg.solve(H, b)
    for count in (1, 100):
        x = mr.cg(A.N, A.H(y), lam=lam, iters=count, tol=1e-6, check=1)
        z = x.flatten().cdouble()
        # By positive semidefiniteness, the inverse norm is <= 1/lam.
        # Account for the FP64 reference solve residual as well.
        e = size(z - exact)
        limit = (size(H @ z - b) + size(H @ exact - b)) / lam
        print("ridge", lam, tol, count, e / size(exact), limit / size(exact))
        assert e <= limit
        if count == 1:
            assert e / size(exact) > 0.01
        else:
            assert e / size(exact) < (0.01 if tol == 1e-3 else 2e-5)
