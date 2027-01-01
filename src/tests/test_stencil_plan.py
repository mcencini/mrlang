"""Plan legality, deployment, actual budgeted execution and solver use."""

import itertools

import mrlang as mr
import pytest
import torch
from mrlang import _runtime, _stencil, _stencil_plan
from test_stencil import compiler  # noqa: F401
from test_stencil_steps import reference

pytestmark = pytest.mark.usefixtures("compiler")
SHIFTS = [(0, 0), (1, -1), (-2, 0)]
EDGES = ("periodic", "clamp")


def test_tiled_energy_and_derivatives(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(287)
    x = torch.randn(13, 3, dtype=torch.complex128, generator=g, requires_grad=True)
    w = torch.randn(3, 13, 3, dtype=torch.double, generator=g) / 3
    w[:, 2, 1] = 0
    w.requires_grad_()
    kwargs = dict(boundary=EDGES, steps=5, parts=3, block=3, reduction="energy")
    plan = mr.plan_stencil_steps(x, w, SHIFTS, **kwargs)
    assert plan.derivative and plan.reach == ((2, 1), (1, 0))
    assert plan.chosen.representation == "direct"
    expected = reference(x, w, SHIFTS, EDGES, 5).abs().square().sum() / 2
    with mr.build_stencils(tmp_path / "bundle"):
        energy = plan(x)
    torch.testing.assert_close(energy, expected)
    want = torch.autograd.grad(expected, (x, w), create_graph=True)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "bundle"):
        replay = mr.plan_stencil_steps(x, w, SHIFTS, **kwargs)
        out = replay(x)
        actual = torch.autograd.grad(out, (x, w), create_graph=True)
        torch.testing.assert_close(actual, want)
        torch.testing.assert_close(
            torch.autograd.grad(actual[0].real.sum(), w),
            torch.autograd.grad(want[0].real.sum(), w),
        )
    # Work counts include all discarded fringe outputs, even on the short block.
    assert plan.chosen.evaluated_sites == (39 + 31 + 22 + 31 + 22) * 3
    assert plan.chosen.halo_bytes == (39 + 31 - 2 * 13) * 3 * 16


def test_budget_and_solver_reserve():
    x = torch.randn(16, 65, dtype=torch.double).T
    w = x.new_tensor([0.75, 0.125, 0.125])
    kwargs = dict(boundary=EDGES, steps=3)
    direct = mr.plan_stencil_steps(x, w, SHIFTS, parts=1, **kwargs)
    assert direct.chosen.parts == 1
    cap = 2 * x.nbytes
    with mr.memory(budget=cap):
        with pytest.raises(MemoryError):
            direct(x)
        plan = mr.plan_stencil_steps(x, w, SHIFTS, **kwargs)
        assert any("parts=1" in reason for reason in plan.refusals)
        assert plan.chosen.parts > 1 and plan.chosen.block == 3
        assert plan.chosen.peak_bytes <= cap
        actual = plan(x)
        with mr.reserve(x, 1):
            with pytest.raises(MemoryError):
                plan(x)
            with pytest.raises(MemoryError):
                mr.plan_stencil_steps(x, w, SHIFTS, **kwargs)
    torch.testing.assert_close(actual, direct(x), atol=0, rtol=0)
    with mr.memory(slab=15):
        assert mr.plan_stencil_steps(x, w, SHIFTS, **kwargs).chosen.parts >= 5
        with pytest.raises(ValueError, match="slab"):
            mr.plan_stencil_steps(x, w, SHIFTS, parts=2, **kwargs)
    with pytest.raises(ValueError, match="derivatives"):
        plan(x.requires_grad_())


def test_legal_factorization_and_refusals():
    x = torch.randn(7, 6, dtype=torch.double, requires_grad=True)
    v = x.new_tensor([1, 2, 1]) / 4
    w = torch.outer(v, v).flatten()
    shifts = list(itertools.product(range(-1, 2), repeat=2))
    opts = dict(boundary=("zero", "clamp"), steps=2)
    p = mr.plan_stencil_steps(x, w, shifts, representation="separable", **opts)
    y = reference(x, w, shifts, opts["boundary"], 2)
    torch.testing.assert_close(p(x), y)
    torch.testing.assert_close(
        torch.autograd.grad(p(x).square().sum(), x),
        torch.autograd.grad(y.square().sum(), x),
    )
    with pytest.raises(ValueError, match="periodic"):
        mr.plan_stencil_steps(x, w, shifts, representation="fft", **opts)
    with pytest.raises(ValueError, match="fixed"):
        mr.plan_stencil_steps(
            x, w.clone().requires_grad_(), shifts, representation="separable", **opts
        )
    w[0] += 1e-14
    with pytest.raises(ValueError, match="changed"):
        p(x)
    with pytest.raises(ValueError, match="exact"):
        mr.plan_stencil_steps(x, w, shifts, representation="separable", **opts)


def test_periodic_fft_repeated_taps_and_jit_off(monkeypatch):
    x = torch.randn(5, 3, dtype=torch.complex128, requires_grad=True)
    w = torch.randn(4, dtype=x.dtype, requires_grad=True)
    offsets = [(7, 1), (2, 1), (-4, 3), (0, 0)]
    edges = ("periodic",) * 2
    monkeypatch.setenv("MRLANG_JIT", "0")
    p = mr.plan_stencil_steps(x, w, offsets, boundary=edges, steps=3)
    assert p.chosen.representation == "fft" and any("bundle" in r for r in p.refusals)
    y = reference(x, w, offsets, edges, 3)
    torch.testing.assert_close(p(x), y)
    torch.testing.assert_close(
        torch.autograd.grad(p(x).real.sum(), (x, w)),
        torch.autograd.grad(y.real.sum(), (x, w)),
    )
    with pytest.raises(ValueError, match="bundle"):
        mr.plan_stencil_steps(
            x, w, offsets, boundary=edges, steps=3, representation="direct"
        )
    with pytest.raises(ValueError, match="shared"):
        mr.plan_stencil_steps(
            x, w[:, None, None].expand(-1, 5, 3), offsets, boundary=edges, steps=1
        )


def test_plan_as_cg_normal_and_implicit_gradient():
    g = torch.Generator().manual_seed(258)
    b = torch.randn(9, dtype=torch.complex128, generator=g, requires_grad=True)
    coeff = torch.tensor(0.25, dtype=torch.double, requires_grad=True)
    w = torch.stack([2 * coeff, -coeff, -coeff])
    eye = torch.eye(9, dtype=b.dtype)
    normal = coeff * (2 * eye - eye.roll(-1, 0) - eye.roll(1, 0))
    expected = torch.linalg.solve(normal @ normal + 2 * eye, b)
    plan = mr.plan_stencil_steps(
        b, w, [(0,), (-1,), (1,)], boundary=("periodic",), steps=2, parts=2, block=2
    )
    actual = mr.cg(plan, b, lam=2.0, iters=20, tol=1e-12, check=1)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        torch.autograd.grad(actual.abs().square().sum(), (b, coeff)),
        torch.autograd.grad(expected.abs().square().sum(), (b, coeff)),
        rtol=1e-10,
        atol=1e-10,
    )


def test_clipped_reach_and_joint_tangent():
    g = torch.Generator().manual_seed(806)
    x = torch.randn(10, 4, generator=g, dtype=torch.double)
    w = torch.randn(3, 10, 4, generator=g, dtype=torch.double) / 2
    edges = ("clamp", "zero")
    kwargs = dict(boundary=edges, steps=4, parts=3, block=3)
    p = mr.plan_stencil_steps(x, w, SHIFTS, **kwargs)
    counts = mr.stencil_steps(x, w, SHIFTS, **kwargs)
    assert p.chosen.evaluated_sites == counts.evaluated_sites
    assert p.chosen.halo_bytes <= counts.sent_bytes

    def apply(a, b):
        return mr.plan_stencil_steps(a, b, SHIFTS, **kwargs)(a)

    def direct(a, b):
        return reference(a, b, SHIFTS, edges, 4)

    d = (x.flip(0), w.flip(1))
    torch.testing.assert_close(
        torch.func.jvp(apply, (x, w), d), torch.func.jvp(direct, (x, w), d)
    )
    with mr.memory(slab=2), pytest.raises(ValueError, match="slab"):
        p(x)
    with pytest.raises(ValueError, match="shape"):
        p(x[:3])


def test_dry_run_does_not_compile():
    count = _runtime.jit_compile_count()
    x = torch.zeros(65, 97)
    v = x.new_tensor([1, 4, 6, 4, 1]) / 16
    w = torch.outer(v, v).flatten()
    shifts = list(itertools.product(range(-2, 3), repeat=2))
    p = mr.plan_stencil_steps(x, w, shifts, boundary=("periodic",) * 2, steps=2)
    assert {c.representation for c in p.candidates} == {"fft", "direct", "separable"}
    assert p.chosen == min(p.candidates, key=lambda c: (c.score, c.peak_bytes))
    assert p.chosen.representation == "direct"
    big = torch.zeros(256, 256)
    assert (
        mr.plan_stencil_steps(
            big, w, shifts, boundary=("periodic",) * 2, steps=2
        ).chosen.representation
        == "separable"
    )
    wide = [(0, i) for i in range(-100, 101)]
    fft = mr.plan_stencil_steps(
        big, torch.ones(len(wide)), wide, boundary=("periodic",) * 2, steps=2
    )
    assert fft.chosen.representation == "fft"
    assert _runtime.jit_compile_count() == count
    with pytest.raises(ValueError, match="Jacobi"):
        mr.plan_stencil_steps(
            x, w, shifts, boundary=EDGES, steps=3, order="gauss-seidel"
        )
    with torch.inference_mode(), pytest.raises(ValueError, match="versioned"):
        mr.plan_stencil_steps(x, w.clone(), shifts, boundary=EDGES, steps=3)


def test_zero_energy_has_correct_hessian():
    x = torch.zeros(5, dtype=torch.complex128, requires_grad=True)
    p = mr.plan_stencil_steps(
        x,
        x.new_ones(1),
        [(0,)],
        steps=2,
        boundary=("zero",),
        parts=2,
        block=2,
        reduction="energy",
    )
    (grad,) = torch.autograd.grad(p(x), x, create_graph=True)
    (action,) = torch.autograd.grad(grad.real.sum(), x)
    torch.testing.assert_close(action, torch.ones_like(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
@pytest.mark.parametrize("separate", [False, True])
def test_a_plan_runs_all_its_steps_in_one_call(dtype, separate, monkeypatch):
    """A kernel's name took 0.36 ms of each step to work out, and a card's launch 0.01.
    A second call looks nothing up, and gives what one step after the other does."""
    shape, g = (7, 6, 5), torch.Generator().manual_seed(4)
    x = torch.randn(shape, dtype=dtype, generator=g)
    line = torch.tensor([0.25, 0.5, 0.25], dtype=x.real.dtype)
    shifts = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    taps = torch.stack([line[a + 1] * line[b + 1] * line[c + 1] for a, b, c in shifts])
    if not separate:
        taps = taps + 0.01 * torch.rand(27, generator=g).to(taps)
    bounds = ("periodic", "clamp", "zero")
    plan = mr.plan_stencil_steps(x, taps, shifts, boundary=bounds, steps=3, parts=1)
    want = reference(x, taps, shifts, bounds, 3)
    for _ in range(2):
        torch.testing.assert_close(plan(x), want)
    monkeypatch.setattr(_stencil_plan, "_kernel", None)
    monkeypatch.setattr(_stencil, "_kernel", None)
    given = x.clone()
    torch.testing.assert_close(plan(given), want)
    assert torch.equal(given, x)  # nobody writes over what was given


def test_a_plan_for_derivatives_still_records_its_steps():
    x = torch.randn(6, 5, requires_grad=True)
    shifts, taps = [(0, 0), (1, 0), (0, -1)], torch.tensor([0.5, 0.3, 0.2])
    plan = mr.plan_stencil_steps(x, taps, shifts, boundary=EDGES, steps=2)
    with torch.no_grad():
        plain = plan(x)  # the kept call comes first
    y = plan(x)
    assert torch.equal(y, plain) and y.requires_grad and not plain.requires_grad
    back = torch.autograd.grad(y.sum(), x)[0]
    torch.testing.assert_close((back * x).sum(), y.sum())  # the plan is linear
