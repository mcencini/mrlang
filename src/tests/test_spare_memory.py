"""Arrays between kernels that need not be there: one kernel writes over what
nobody reads again, the terms of a sum add into one answer, and a product no
kernel takes whole is cut where the least lies between its parts."""

import mrlang as mr
import pytest
import torch
from mrlang import _apply, _call, _composed
from mrlang._native import KEEPS, KERNEL, Pool, Program
from mrlang._runtime import host_settings

SHAPE, COILS = (4, 16, 20), 3
CPU = torch.device("cpu")
told = pytest.mark.skipif(
    host_settings() is None, reason="line kernels that say nothing of themselves"
)


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def far(got, want):
    return float((got - want).norm() / want.norm())


def normal(s, regular=True):
    """Of a pattern that folds, or of random lines."""
    g = torch.Generator().manual_seed(s)
    mask = (torch.rand(SHAPE[:2], generator=g) > 0.5).float()
    if regular:
        mask = torch.zeros(SHAPE[:2])
        mask[s % 2 :: 2, s % 4 :: 4] = 1
    return mr.Sense(cplx(COILS, *SHAPE, seed=s) / 3, mask=mask[:, :, None]).N


def cuts(between, kernels):
    return list(_call.extension().cuts(tuple(between), tuple(kernels)))


def test_a_product_is_cut_where_the_least_lies_between():
    # Three factors at either side of a narrow place, all runs up to four long.
    runs = [(i, j) for i in range(6) for j in range(i + 1, 7) if j - i <= 4]
    assert cuts([8, 8, 1, 8, 8], runs) == [3]
    # Of equal ways the one with fewer kernels; and what has none cannot be cut.
    assert len(cuts([0, 0, 0], [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (2, 4)])) == 1
    assert cuts([1, 1], [(0, 1), (2, 3)]) == []
    with pytest.raises(RuntimeError):
        cuts([1], [(0, 3)])


def test_a_matrix_at_an_end_is_a_stage_of_its_own():
    """Its stage ends at the narrowest place before the widest, on both sides."""

    def stages(between, mixes):
        return list(_call.extension().stages(between, mixes))

    # Real part, equations, coils, transforms there and back, and the adjoints.
    there, back = (3, 12, 96, 96), (96, 96, 12, 3)
    assert stages((*there, *back), (0, 1, 0, 0, 0, 0, 0, 1, 0)) == [2, 7]
    assert stages(there, (0, 1, 0, 0, 0)) == [2]
    assert stages((2, 12, 5, 96), (1, 1, 0, 0, 0)) == [3]
    # In the middle, at the widest place, or with nothing to gain: none.
    assert stages((8, 96, 96, 8), (0, 0, 1, 0, 0)) == []
    assert stages((96, 96, 8), (1, 0, 0, 0)) == [] == stages((), (1,))


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("spatial", [(24, 20), (6, 10, 8)])
def test_a_signal_model_leaves_the_coils_to_themselves(spatial, listed, monkeypatch):
    """The equations of 7 echoes before and behind the encoding: the same numbers with
    and without a kernel listed for the whole, and stages that hold the echoes alone."""
    g, axes = torch.Generator().manual_seed(4), tuple(range(2, 2 + len(spatial)))

    def cplx(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    R = mr.RealPart((3, *spatial), 2, cplx(*spatial))
    J = mr.Mix(torch.randn(7, 3, *spatial, generator=g), (3, *spatial), axis=0) @ R
    C = mr.Coils(cplx(5, 1, *spatial), (7, *spatial))
    F = mr.FFT(C.oshape, axes=axes, centred=True)
    E = mr.Sampling(torch.rand(7, *spatial, generator=g), C.oshape) @ F @ C
    for op in (E @ J, J.H @ E.H, J.H @ E.N @ J):
        x = cplx(*op.ishape)
        want = x
        for f in reversed(op._factors()):
            want = f(want)
        with monkeypatch.context() as patch:
            if not listed:
                patch.setattr(_apply, "_there", lambda *a, **k: False)
            got = op(x)
        assert torch.allclose(got, want, atol=2e-5 * float(want.abs().max()))
        if op.ishape == op.oshape:
            parts = _apply.at_waists(op, CPU, torch.complex64)
            assert len(parts) == 3


def test_a_product_is_cut_at_its_waists_whatever_kernels_there_are():
    def waists(*between):
        return list(_call.extension().waists(between, 1))

    assert waists(8, 8, 1, 8, 8) == [3]
    assert waists(8, 1, 0, 1, 8, 2, 1, 8) == [3, 7]
    # A weight of the image before an encoding goes with it.
    assert waists(1, 8, 8, 1, 1) == [] == waists() == waists(1, 1) == waists(8, 2, 8)


@pytest.mark.parametrize("regular", [True, False])
def test_encodings_one_after_the_other_meet_in_an_image(regular):
    A, B, D = (normal(s, regular) for s in range(3))
    x = cplx(*SHAPE, seed=7)
    given = x.clone()
    for op, parts in ((A @ B, 2), (A @ B @ D, 3), (0.5 * A @ B, 3)):
        found = _apply._parts(op, CPU, torch.complex64)
        assert len(found) == parts
        assert all(f.oshape == SHAPE for f in found)
        assert "cut where the least lies" in op.plan("cpu")
    assert far((A @ B @ D)(x), A(B(D(x)))) < 1e-6
    assert far((0.5 * A @ B)(x), 0.5 * A(B(x))) < 1e-6
    assert torch.equal(x, given)
    # One kernel, or nowhere narrower than its ends: planned as ever.
    assert _apply._parts(A, CPU, torch.complex64) is None


@told
def test_a_kernel_writes_over_what_nobody_reads_again(monkeypatch):
    # Passes take one coil after the other: each reads the image again.
    monkeypatch.setenv("MRLANG_COMPOSED", "0")
    A, B = normal(0), normal(1)
    x = cplx(*SHAPE, seed=7)
    want = A(x)
    given = x.clone()
    y = _apply._run(A, given, spend=True)
    assert y.data_ptr() == given.data_ptr() and torch.equal(y, want)
    assert _apply._run(A, x).data_ptr() != x.data_ptr()
    given = x.clone()
    y = _apply._run(A @ B, given, spend=True)
    assert y.data_ptr() == given.data_ptr() and far(y, A(B(x))) < 1e-6


def test_encodings_one_after_the_other_never_hold_all_coils():
    """Whether as passes through all of it or in parts: no more than an image lies
    between two, however many there are, and a solver holds one such array."""
    A, B, D = (normal(s, False) for s in range(3))
    image = SHAPE[0] * SHAPE[1] * SHAPE[2]
    for op in (A @ B, A @ B @ D, A @ B @ A @ D):
        assert _apply.at_waists(op, CPU, torch.complex64) is not None
        assert _composed.chosen(op, CPU, torch.complex64) is None
        x = cplx(*SHAPE, seed=7)
        got = op(x)
        parts = _apply._parts(op, CPU, torch.complex64)
        for part in parts:
            x = part(x)
        assert far(got, x) < 1e-6
        pool = Pool([x.clone() for _ in range(4)])
        Program(op, pool)
        assert sum(t.numel() for t in pool.buffers[4:]) <= image


@told
@pytest.mark.parametrize("regular", [True, False])
def test_an_answer_is_added_to_what_is_there(regular):
    A, x, there = normal(1, regular), cplx(*SHAPE, seed=7), cplx(*SHAPE, seed=8)
    out = there.clone()
    y = _apply._run(A, x, out, add=True)
    assert (y is out) or not regular
    assert far(y if y is out else out + y, there + A(x)) < 1e-6


def test_sums_with_numbers_in_front():
    A, B, D = (normal(s) for s in range(3))
    x = cplx(*SHAPE, seed=7)
    given = x.clone()
    a, b, d = A(x), B(x), D(x)
    one = mr.Identity(SHAPE)
    for op, want in (
        (A + B + D, a + b + d),
        (2 * A + B - 0.5 * D, 2 * a + b - 0.5 * d),
        (A + 2j * B + 1e9 * D, a + 2j * b + 1e9 * d),
        (0.3 * one + A + 0.1 * B, 0.3 * x + a + 0.1 * b),
        (A @ B + D, A(b) + d),
    ):
        assert far(op(x), want) < 1e-6
        z = cplx(*SHAPE, seed=6)
        both = torch.vdot(op.H(z).flatten(), x.flatten())
        assert abs(both - torch.vdot(z.flatten(), op(x).flatten())) < 1e-5 * abs(both)
        assert torch.equal(x, given)
    y = x.clone().requires_grad_()
    (2 * A + B)(y).abs().square().sum().backward()
    M = 2 * A + B
    assert far(y.grad, 2 * M(M(x))) < 1e-5


@pytest.mark.parametrize("spares", [True, False])
def test_solvers_hold_no_array_for_a_term(spares, monkeypatch):
    A, B, D = (normal(s) for s in range(3))
    op, b = A @ B @ A + D + B, cplx(*SHAPE, seed=9)
    if not spares:
        monkeypatch.setattr(Program, "_spare", lambda *_: None)
    pool = Pool([b.clone() for _ in range(4)])
    program = Program(op, pool)
    held = sum(t.numel() > 0 for t in pool.buffers) - 4
    if spares and host_settings() is not None and program._tune:
        assert held == 1  # between the first and the last of A @ B @ A
        assert sum(s.kind == KERNEL and s.how & KEEPS > 0 for s in program.steps) == 2
    x = mr.cg(op, op(b), lam=0.1, iters=6)
    slow, r = torch.zeros_like(b), op(b)
    p, rr = r.clone(), r.abs().square().sum()
    for _ in range(6):
        q = A(B(A(p))) + D(p) + B(p) + 0.1 * p
        alpha = rr / torch.vdot(p.flatten(), q.flatten()).real
        slow, r = slow + alpha * p, r - alpha * q
        rr, was = r.abs().square().sum(), rr
        p = r + rr / was * p
    assert far(x, slow) < 1e-3


@pytest.mark.parametrize("regular", [False, True])
def test_cpu_waist_probe_never_compiles_the_whole(monkeypatch, regular):
    from mrlang import _lattice, _runtime

    op = normal(0, regular) @ normal(1, regular)
    order = _apply._in_order(op)[0]
    whole = _apply._product(order)
    text = _apply.form(whole, device=CPU, defer_phases=True)[0]
    requested = []

    def compiler(source, even, kind):
        requested.append(source)
        raise _runtime.NotOneKernel("probe")

    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setattr(_runtime, "_jit", compiler)
    monkeypatch.setattr(_runtime, "_SEVERAL_STEPS", set())
    ran = _lattice.stand_in(op, CPU)
    parts = _apply.at_waists(ran, CPU, torch.complex64)
    assert text not in requested
    assert len(parts) == 2
    # A real request for a missing form still reaches the compiler.
    assert not _apply._there(whole, CPU, torch.complex64)
    assert text in requested
