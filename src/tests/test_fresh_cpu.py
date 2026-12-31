"""Small CPU development cases with independent dense equations."""

import pytest
import torch

import mrlang as mr


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("shape", [(1, 3), (3, 5), (5, 7)])
def test_random_periodic_composition(shape, dtype):
    rng = torch.Generator().manual_seed(98300 + shape[0])
    h, w = shape

    def image():
        return torch.randn(w, 2 * h, generator=rng, dtype=dtype)[:, 1::2].T

    rhs = image()
    stages = [
        (1 + 0.1 * image(), 0.08 * image(), int(torch.randint(2, (), generator=rng)))
        for _ in range(h % 3 + 1)
    ]

    def normal(x):
        for gain, tap, axis in stages:
            x = gain * x + tap * x.roll(1, axis)
        for gain, tap, axis in reversed(stages):
            x = gain.conj() * x + (tap.conj() * x).roll(-1, axis)
        return x

    # Explicit row and column permutations, including collisions on a singleton.
    n = h * w
    eye = torch.eye(n, dtype=torch.complex128 if dtype.is_complex else torch.float64)
    matrix = eye
    for gain, tap, axis in stages:
        indices = [
            ((i - (axis == 0)) % h) * w + (j - (axis == 1)) % w
            for i in range(h)
            for j in range(w)
        ]
        stage = gain.flatten()[:, None] * eye + tap.flatten()[:, None] * eye[indices]
        matrix = stage @ matrix
    expected = torch.linalg.solve(matrix.mH @ matrix + 0.4 * eye, rhs.flatten().to(eye))
    x = mr.cg(normal, rhs, lam=0.4, iters=50, check=1, tol=1e-6)
    torch.testing.assert_close(x, expected.reshape(shape).to(rhs), atol=4e-6, rtol=2e-5)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_pinned_rectangular(n):
    rng = torch.Generator().manual_seed(98310 + n)
    w = torch.randn(n, n + 4, generator=rng, dtype=torch.complex64).T
    y = torch.randn(2 * (n + 4), generator=rng, dtype=w.dtype)[1::2]
    task = mr.LeastSquares(mr.Mix(w, (n,)), y, damp=0.75)
    # QR on the augmented problem avoids normal equations in the reference.
    augmented = torch.cat((w.cdouble(), 0.75 * torch.eye(n)))
    data = torch.cat((y.cdouble(), torch.zeros(n)))
    ref = torch.linalg.lstsq(augmented, data, driver="gels").solution
    for method in ("auto", "direct", "cg", "lsqr", "lsmr"):
        out = mr.solve(task, method=method, accuracy=1e-5, check=1, iters=60)
        if method != "auto":
            assert out.result.method == method
        assert out.result.converged
        torch.testing.assert_close(out.x, ref.cfloat(), atol=2e-5, rtol=6e-5)
        with pytest.raises(MemoryError):
            mr.solve(task, method=method, memory=1)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_joint_training(n):
    rng = torch.Generator().manual_seed(98320 + n)
    b = torch.randn(2 * n, generator=rng, dtype=torch.complex64)[1::2]
    w = torch.randn(n, n + 2, generator=rng, dtype=b.dtype).T
    weight = torch.rand(n, generator=rng) + 0.5
    inputs = tuple(t.requires_grad_() for t in (b, w, weight))
    direction = tuple(
        torch.randn(t.shape, generator=rng, dtype=t.dtype) for t in inputs
    )

    def products(x):
        loss = (x - 0.3j).abs().square().sum()
        g = torch.autograd.grad(loss, inputs, create_graph=True)
        return x, g, torch.autograd.grad(g, inputs, direction)

    # The second iterate minimizes the quadratic on span(b, Kb).
    # Differentiating this projected solve avoids differentiating any CG recurrence.
    a = w.cdouble() * weight.double()
    k = a.mH @ a + 0.5 * torch.eye(n)
    v = torch.stack((b.cdouble(), k @ b.cdouble()), dim=1)
    expected = products(
        (v @ torch.linalg.solve(v.mH @ k @ v, v.mH @ b.cdouble())).cfloat()
    )
    op = mr.Mix(w, b.shape) @ mr.Diagonal(weight)
    x = mr.cg_steps(op.N, b, iters=2, lam=0.5, checkpoint_every=1)
    torch.testing.assert_close(products(x), expected, atol=6e-5, rtol=3e-4)
    stale = mr.cg_steps(op.N, b, iters=2, lam=0.5)
    with torch.no_grad():
        weight.add_(0.1)
    with pytest.raises(RuntimeError, match="changed after forward|modified"):
        stale.real.sum().backward()


@pytest.mark.parametrize("shape", [(3, 5), (5, 3, 7)])
def test_compact_coils(shape):
    rng = torch.Generator().manual_seed(98330 + len(shape))
    maps = torch.randn(3, *shape, generator=rng, dtype=torch.complex64)
    gains = torch.rand(*shape, generator=rng)
    x = torch.randn(*shape, 2, generator=rng, dtype=maps.dtype)[..., 1]
    a = mr.Coils(maps, shape) @ mr.Diagonal(gains)
    cap = (maps.nbytes + gains.nbytes) // 2
    plan = mr.plan_precision(a, max_error=0.1, max_bytes=cap)
    assert plan.retained_bytes == cap
    assert all(w.storage == torch.bfloat16 for w in plan.weights)
    assert 0 < plan.error_bound <= 0.1
    exact = maps.cdouble() * gains * x.cdouble()
    err = (plan.operator(x).cdouble() - exact).norm()
    assert err <= (plan.error_bound + 1e-6) * x.norm()
    with pytest.raises(MemoryError):
        mr.plan_precision(a, max_error=0.0, max_bytes=cap)


@pytest.mark.parametrize("shape", [(1, 5), (3, 5), (3, 5, 7)])
def test_periodic_gradient(shape):
    rng = torch.Generator().manual_seed(98340 + shape[-1] + shape[0])
    x = torch.randn(*shape, 2, generator=rng, dtype=torch.complex64)[..., 1]
    axes = tuple(torch.randperm(len(shape), generator=rng).tolist())
    scales = torch.rand(len(shape), generator=rng).tolist()
    op = mr.Gradient(shape, axes, scales)
    # Construct one dense incidence matrix per axis, independent of roll.
    n = x.numel()
    eye = torch.eye(n, dtype=torch.complex128)
    expected = torch.zeros(n, dtype=eye.dtype)
    rows = torch.arange(n)
    strides = x.contiguous().stride()
    for axis, scale in zip(axes, scales, strict=True):
        step = strides[axis]
        shift = (
            rows
            + step
            - ((rows // step) % shape[axis] == shape[axis] - 1) * (shape[axis] * step)
        )
        incidence = (eye[shift] - eye) * scale
        expected += incidence.mH @ (incidence @ x.cdouble().flatten())
    torch.testing.assert_close(
        op.N(x), expected.reshape(shape).cfloat(), atol=2e-6, rtol=2e-5
    )
