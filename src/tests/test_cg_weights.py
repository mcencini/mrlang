"""Matrix-free shifted solves against the derivatives of a dense system."""

import mrlang as mr
import pytest
import torch
from test_algebra import cplx


def system(weights, kind, dense):
    shape = (4, 4)
    if kind == "sum":
        if dense:
            return torch.diag((weights.expand(shape) + 0.1).flatten())
        return mr.Diagonal(weights, shape) + 0.1 * mr.Identity(shape)
    if kind == "shared":
        if dense:
            return torch.diag(weights.abs().square().flatten())
        return mr.Diagonal(weights).N
    mask = torch.eye(4) == 0
    if dense:
        eye = torch.eye(16, dtype=weights.dtype).view(16, *shape)
        a = weights * eye[:, None]
        k = torch.fft.fft2(torch.fft.ifftshift(a, dim=(-2, -1)), norm="ortho")
        samples = torch.fft.fftshift(k, dim=(-2, -1)) * mask
        A = samples.reshape(16, -1).T
        return A.H @ A
    return mr.Sense(weights, mask=mask).N


@pytest.mark.parametrize("kind", ["sum", "shared", "maps", "batched_maps"])
@pytest.mark.parametrize("linear", [True, False])
def test_mixed_weight_curvature(kind, linear):
    w = cplx(3, 4, 4, seed=4)
    if kind == "sum":
        w = w[0, :1].abs()
    elif kind == "shared":
        w = w[0]
    batch = (2,) if kind == "batched_maps" else ()
    b = cplx(*batch, 4, 4, seed=9)
    c = cplx(*batch, 4, 4, seed=7)
    dw = cplx(*w.shape, seed=5)
    directions = (
        dw if w.is_complex() else dw.real,
        cplx(*batch, 4, 4, seed=2),
        torch.tensor(0.2),
    )

    def products(weights, rhs, lam, dense):
        args = weights, rhs, lam
        for t in args:
            t.requires_grad_()
        normal = system(weights, kind, dense)
        if dense:
            K = normal + lam * torch.eye(16, dtype=normal.dtype)
            x = torch.linalg.solve(K.to(rhs.dtype), rhs.reshape(-1, 16).T).T.reshape_as(
                rhs
            )
        else:
            x = mr.cg(normal, rhs, lam=lam, iters=80, tol=1e-7, check=1)
        loss = (c.conj() * x).sum().real
        if not linear:
            loss = loss + x.abs().square().sum()
        grads = torch.autograd.grad(loss, args, create_graph=True)
        along = sum(
            (g.conj() * d).sum().real for g, d in zip(grads, directions, strict=True)
        )
        return x, *grads, *torch.autograd.grad(along, args)

    want = products(
        w.cdouble() if w.is_complex() else w.double(),
        b.cdouble(),
        torch.tensor(0.7, dtype=torch.float64),
        True,
    )
    got = products(w, b, torch.tensor(0.7), False)
    for result, expected in zip(got, want, strict=True):
        torch.testing.assert_close(result, expected.to(result), atol=3e-4, rtol=3e-4)


def test_coil_parameter_also_enters_rhs():
    # Keep both the measurement and the shift fixed. Only the maps move.
    maps = cplx(3, 4, 4, seed=13)
    y = cplx(3, 4, 4, seed=23)
    direction = cplx(*maps.shape, seed=29)
    probe = cplx(4, 4, seed=30)

    def gradient(m, record):
        m = m.detach().requires_grad_()
        encoding = mr.Sense(m, mask=torch.eye(4) == 0)
        x = mr.cg(encoding.N, encoding.H(y), lam=1.0, iters=80, check=1, tol=1e-7)
        loss = (probe.conj() * x).real.sum()
        (g,) = torch.autograd.grad(loss, m, create_graph=record)
        return m, g

    m, g = gradient(maps, True)
    (h,) = torch.autograd.grad(g, m, direction)
    torch.testing.assert_close(g, gradient(maps, False)[1], atol=5e-5, rtol=5e-5)
    for step in (0.003, 0.001):
        plus = gradient(maps + step * direction, False)[1]
        minus = gradient(maps - step * direction, False)[1]
        fd = (plus - minus) / (2 * step)
        assert (h - fd).norm() < 0.003 * fd.norm()


def test_shared_diagonal_forward_tangent():
    import torch.autograd.forward_ad as fw

    weights = cplx(4, 4, seed=8).requires_grad_()
    b = cplx(4, 4)
    d = cplx(4, 4, seed=20)
    with fw.dual_level():
        dual = fw.make_dual(weights, d)
        x = mr.cg(mr.Diagonal(dual).N, b, lam=1.0, iters=80, check=1, tol=1e-7)
        tangent = fw.unpack_dual(x).tangent
    want = -2 * (weights.conj() * d).real * b / (1 + weights.abs().square()).square()
    torch.testing.assert_close(tangent, want, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("real", [False, True])
def test_batched_mix_shared_curvature(varying, real):
    # Two leading axes precede an operator acting along its second axis.
    # Each matrix is reused by both sides of the normal and all batch entries.
    shape = (2, 3, 4)
    trail = (4,) if varying else ()
    w = cplx(5, 3, *trail, seed=70) / 3
    dw = cplx(*w.shape, seed=71)
    if real:
        w, dw = w.real, dw.real
    b = cplx(2, 2, *shape, seed=72).transpose(0, 1)
    db = cplx(*b.shape, seed=73)

    def products(matrix, rhs, shift, dense):
        args = matrix, rhs, shift
        for t in args:
            t.requires_grad_()
        if dense:
            # One independent dense system per trailing position.
            mats = matrix.movedim(-1, 0) if varying else matrix.expand(4, 5, 3)
            K = mats.mH @ mats + shift * torch.eye(3, dtype=mats.dtype)
            x = torch.linalg.solve(K.to(rhs.dtype), rhs.mT.unsqueeze(-1)).squeeze(-1).mT
        else:
            normal = mr.Mix(matrix, shape, axis=1).N
            x = mr.cg(normal, rhs, lam=shift, iters=50, check=1, tol=1e-7)
        # The loss couples the independent solves.
        loss = (x[0] + 0.4j * x[1]).abs().square().mean()
        g = torch.autograd.grad(loss, args, create_graph=True)
        along = (
            (g[0].conj() * dw).real.sum() + (g[1].conj() * db).real.sum() + 0.15 * g[2]
        )
        return x, *g, *torch.autograd.grad(along, args)

    want = products(
        w.double() if real else w.cdouble(),
        b.cdouble(),
        torch.tensor(0.8, dtype=torch.float64),
        True,
    )
    got = products(w, b, torch.tensor(0.8), False)
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("varying", [True, False])
def test_matrices_mixed_curvature(varying, monkeypatch, tmp_path):
    import shutil

    from mrlang._linop import Matrices

    # Matrices has no general AOT lowering yet; exercise its compiled path
    # explicitly, rather than relying on a developer's global JIT setting.
    if not shutil.which("mlir-translate-18"):
        pytest.skip("needs the compiler (LLVM 18), which an installation does not have")
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))

    shape = (2, 2, 3, 2, 4)
    w = cplx(2, 5, 3, *((4,) if varying else ()), seed=24) / 3
    b = cplx(*shape, seed=25)
    dw = cplx(*w.shape, seed=26)

    def products(matrix, rhs, dense):
        matrix.requires_grad_()
        rhs.requires_grad_()
        if dense:
            m = matrix.movedim(-1, 1) if varying else matrix[:, None]
            K = m.mH @ m + 0.8 * torch.eye(3, dtype=m.dtype)
            data = rhs.permute(0, 1, 4, 2, 3)
            x = torch.linalg.solve(K, data).permute(0, 1, 3, 4, 2)
        else:
            A = Matrices(matrix, shape, axis=2, over=1)
            x = mr.cg(A.N, rhs, lam=0.8, iters=50, check=1, tol=1e-7)
        g = torch.autograd.grad(x.abs().square().mean(), matrix, create_graph=True)[0]
        return x, g, *torch.autograd.grad((g.conj() * dw).real.sum(), (matrix, rhs))

    want = products(w.cdouble(), b.cdouble(), True)
    got = products(w, b, False)
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("real", [True, False])
def test_packed_symmetric_mixed_curvature(real):
    # A packed matrix appears twice in the normal. Its off-diagonal entries
    # occur twice more within each application.
    p = cplx(6, 4, seed=80) / 3
    b = cplx(2, 3, 4, seed=81)
    dp = cplx(6, 4, seed=82)
    if real:
        p, dp = p.real, dp.real
    else:
        p.imag[[0, 2, 5]] = 0
        dp.imag[[0, 2, 5]] = 0

    def products(weights, rhs, dense):
        weights.requires_grad_()
        rhs.requires_grad_()
        if dense:
            a, u, d, v, z, f = weights
            matrix = (
                torch.stack(
                    (a.real, u, v, u.conj(), d.real, z, v.conj(), z.conj(), f.real)
                )
                .reshape(3, 3, 4)
                .movedim(-1, 0)
            )
            K = matrix @ matrix + torch.eye(3, dtype=matrix.dtype)
            x = torch.linalg.solve(K.to(rhs.dtype), rhs.mT.unsqueeze(-1)).squeeze(-1).mT
        else:
            A = mr.Mix(weights, rhs.shape, axis=1, packed=True)
            x = mr.cg(A.N, rhs, lam=1.0, iters=50, check=1, tol=1e-7)
        g = torch.autograd.grad(x.abs().square().mean(), weights, create_graph=True)[0]
        return x, g, *torch.autograd.grad((g.conj() * dp).real.sum(), (weights, rhs))

    want = products(p.double() if real else p.cdouble(), b.cdouble(), True)
    got = products(p, b, False)
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=2e-5, rtol=2e-4)


def test_packed_hermitian_diagonal_contract():
    fw = torch.autograd.forward_ad
    w = torch.tensor([1, 2 + 3j, 4])
    d = torch.tensor([2, -1 + 2j, 3])
    x = cplx(2, seed=12)
    with fw.dual_level():
        matrix = mr.Mix(fw.make_dual(w, d), (2,), packed=True)
        tangent = fw.unpack_dual(matrix(x)).tangent
        torch.testing.assert_close(
            tangent, torch.tensor([[2, -1 + 2j], [-1 - 2j, 3]]) @ x
        )
        with pytest.raises(ValueError, match="real diagonal"):
            mr.Mix(fw.make_dual(w, d + 1j), (2,), packed=True)
    with pytest.raises(ValueError, match="real diagonal"):
        mr.Mix((w + 1j).requires_grad_(), (2,), packed=True)


@pytest.mark.parametrize("runs", [False, True])
def test_packed_locations_mixed_curvature(runs):
    from mrlang._linop import run_places

    # A wrapping run in the first row. The explicit-table variant reuses
    # a column and has a negative sentinel other than -1.
    at = [[1, -1, -1, 0], [-1, 2, 3, -1]]
    if runs:
        table = run_places(torch.tensor([3, 1]), torch.tensor([2, 2]))
    else:
        at[0][1] = -3
        at[1][1] = 0
        table = torch.tensor(at, dtype=torch.int32)
    w = cplx(3, 4, seed=91) / 3
    w.imag[[0, 2]] = 0
    b = cplx(2, 2, 4, seed=92)
    dw = cplx(3, 4, seed=93)
    dw.imag[[0, 2]] = 0

    def products(p, rhs, dense):
        p.requires_grad_()
        rhs.requires_grad_()
        if dense:
            a, u, d = p
            mats = (
                torch.stack((a.real, u, u.conj(), d.real))
                .reshape(2, 2, 4)
                .movedim(-1, 0)
            )
            zero = torch.zeros_like(mats[0])
            m = torch.stack([mats[j] if j >= 0 else zero for line in at for j in line])
            K = m @ m + torch.eye(2, dtype=m.dtype)
            x = (
                torch.linalg.solve(K, rhs.reshape(2, -1).T.unsqueeze(-1))
                .squeeze(-1)
                .T.reshape_as(rhs)
            )
        else:
            A = mr.Mix(p, rhs.shape, packed=True, places=table, runs=runs)
            x = mr.cg(A.N, rhs, lam=1.0, iters=50, check=1, tol=1e-7)
        g = torch.autograd.grad(x.abs().square().mean(), p, create_graph=True)[0]
        return x, g, *torch.autograd.grad((g.conj() * dw).real.sum(), (p, rhs))

    want = products(w.cdouble(), b.cdouble(), True)
    got = products(w, b, False)
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=2e-5, rtol=2e-4)


def test_trainable_empty_location_table():
    w = torch.empty(3, 0, requires_grad=True)
    table = torch.full((4,), -1, dtype=torch.int32)
    with pytest.raises(ValueError, match="stored column"):
        mr.Mix(w, (2, 4), packed=True, places=table)


@pytest.mark.parametrize("kind", ["shared", "maps"])
@pytest.mark.parametrize("mode", ["learned", "tangent", "fixed"])
@pytest.mark.parametrize("record", [False, True])
def test_nested_tangent_and_reverse(kind, mode, record):
    fw = torch.autograd.forward_ad
    w = cplx(3, 4, 4, seed=43)
    if kind == "shared":
        w = w[0]
    b = cplx(4, 4, seed=44)
    dw = cplx(*w.shape, seed=45)
    db = cplx(4, 4, seed=46)

    # Reference uses reverse mode twice, independent of forward AD.
    m = w.cdouble().requires_grad_()
    r = b.cdouble().requires_grad_()
    shift = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    K = system(m, kind, True) + shift * torch.eye(16, dtype=torch.float64)
    x = torch.linalg.solve(K.to(r.dtype), r.flatten())
    gm, gr, gs = torch.autograd.grad(
        x.abs().square().mean(), (m, r, shift), create_graph=True
    )
    along = (gr.conj() * db).real.sum() + 0.25 * gs
    if mode != "fixed":
        along = along + (gm.conj() * dw).real.sum()
    want = torch.autograd.grad(
        along, (m, r, shift) if mode == "learned" else (r, shift)
    )

    w.requires_grad_(mode == "learned")
    b.requires_grad_()
    lam = torch.tensor(0.9, requires_grad=True)
    args = (w, b, lam) if mode == "learned" else (b, lam)
    with fw.dual_level():
        weights = fw.make_dual(w, dw) if mode != "fixed" else w
        rhs = fw.make_dual(b, db)
        shift = fw.make_dual(lam, lam.new_tensor(0.25))
        normal = system(weights, kind, False)
        x = mr.cg(normal, rhs, lam=shift, iters=80, check=1, tol=1e-7)
        loss = x.abs().square().mean()
        t = fw.unpack_dual(loss).tangent
        reverse = torch.autograd.grad(t, args, retain_graph=True)
        gradients = torch.autograd.grad(loss, args, create_graph=record)
        forward = [fw.unpack_dual(g).tangent for g in gradients]
    torch.testing.assert_close(t, along.to(t), atol=5e-5, rtol=3e-4)
    for result, ref in zip((*reverse, *forward), want * 2, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=5e-5, rtol=3e-4)


@pytest.mark.parametrize("build_grad", [True, False])
@pytest.mark.parametrize("solve_grad", [True, False])
@pytest.mark.parametrize("vary_weights", [True, False])
def test_forward_shifted_solve_no_grad(build_grad, solve_grad, vary_weights):
    # no_grad can surround the operator construction, solve, or both.
    fw = torch.autograd.forward_ad
    w = cplx(4, 4, seed=91).requires_grad_()
    dw = cplx(4, 4, seed=92)
    b = cplx(2, 4, 4, seed=93).requires_grad_()
    db = cplx(2, 4, 4, seed=94)
    denom = w.abs().square() + 0.8
    change = 2 * (w.conj() * dw).real if vary_weights else 0
    expected = db / denom - b * (change + 0.15) / denom.square()
    with fw.dual_level():
        weights = fw.make_dual(w, dw) if vary_weights else w.detach()
        with torch.set_grad_enabled(build_grad):
            normal = mr.Diagonal(weights).N
        rhs = fw.make_dual(b, db)
        shift = fw.make_dual(torch.tensor(0.8), torch.tensor(0.15))
        with torch.set_grad_enabled(solve_grad):
            x = mr.cg(normal, rhs, lam=shift, iters=60, check=1, tol=1e-7)
        primal, tangent = fw.unpack_dual(x)
        assert primal.requires_grad == solve_grad
        if not solve_grad:
            assert not tangent.requires_grad
        torch.testing.assert_close(primal, b / denom, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(tangent, expected, atol=4e-5, rtol=4e-5)


def test_packed_tangent_checks_under_no_grad():
    fw = torch.autograd.forward_ad
    with fw.dual_level(), torch.no_grad():
        w = torch.tensor([1, 2 + 1j, 3])
        dual = fw.make_dual(w, torch.tensor([1j, 0, 0]))
        with pytest.raises(ValueError, match="real diagonal"):
            mr.Mix(dual, (2,), packed=True)


def test_finite_weight_tangent_constructed_inside_no_grad():
    fw = torch.autograd.forward_ad
    w = torch.arange(1.0, 7.0, requires_grad=True)
    b = cplx(6, seed=83)
    with fw.dual_level():
        dual = fw.make_dual(w, torch.ones_like(w))
        expected = mr.cg_steps(mr.Diagonal(dual), b, iters=2)
        with torch.no_grad():
            x = mr.cg_steps(mr.Diagonal(dual), b, iters=2)
        assert not x.requires_grad
        torch.testing.assert_close(
            fw.unpack_dual(x).tangent, fw.unpack_dual(expected).tangent
        )


@pytest.mark.parametrize("shifted", [True, False])
def test_curvature_with_a_real_right_hand_side(shifted):
    """A complex operator makes the solution complex, and the gradient of a real right
    hand side stays real, once and twice, with a shift that is a tensor or a number."""
    maps = cplx(3, 4, 4, seed=4)
    b, c, v = cplx(4, 4, seed=9).real, cplx(4, 4, seed=7), cplx(4, 4, seed=3).real
    lam = torch.tensor(0.7) if shifted else 0.7
    normal = system(maps, "maps", False)

    def found(solve):
        rhs = b.clone().requires_grad_()
        x = solve(rhs)
        loss = (c.conj() * x).real.sum().square() + x.abs().square().sum()
        (g,) = torch.autograd.grad(loss, rhs, create_graph=True)
        (h,) = torch.autograd.grad((g * v).sum(), rhs)
        return g.detach(), h

    if shifted:
        lam.requires_grad_()
    got = found(lambda y: mr.cg(normal, y, lam=lam, iters=80, tol=1e-7, check=1))
    dense = system(maps, "maps", True) + 0.7 * torch.eye(16)
    want = found(
        lambda y: torch.linalg.solve(dense, y.flatten().to(dense.dtype)).view(4, 4)
    )
    for g, w in zip(got, want, strict=True):
        assert not g.is_complex()
        torch.testing.assert_close(g, w, rtol=2e-4, atol=2e-4)
