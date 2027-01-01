"""Nonlinear routed CPU stages and schedule legality."""

import mrlang as mr
import pytest
import torch
from mrlang import _compile, _runtime, _stencil, _stencil_plan
from mrlang._stencil import _form
from test_stencil import compiler  # noqa:F401

pytestmark = pytest.mark.usefixtures("compiler")


def test_fused_response_and_ir(tmp_path):
    x = torch.linspace(0.1, 1, 15, dtype=torch.double, requires_grad=True).view(1, 3, 5)
    w = x.new_tensor([0.75, -0.5], requires_grad=True)

    def smooth(t):
        return torch.sin(t) + torch.log(1 + t.square()) + torch.exp(-t)

    stage = mr.StencilStage(
        w,
        [(1, 0), (0, 0)],
        boundary=("periodic", "clamp"),
        channels=(1, 1),
        routes=((0, 0, 0), (0, 0, 1)),
        response=smooth,
    )
    p = mr.plan_stencil_stages(x, [stage], parts=1)

    def apply(a, b):
        return p(a, weights=[b])

    y = apply(x, w)
    torch.testing.assert_close(y, smooth(w[0] * x.roll(-1, 1) + w[1] * x))
    assert torch.autograd.gradcheck(
        apply, (x, w), check_forward_ad=True, fast_mode=True
    )
    assert torch.autograd.gradgradcheck(apply, (x, w), fast_mode=True)
    ir = _compile._ir(
        _form(y.grad_fn.spec, 2),
        False,
        "cpu",
        tmp_path,
        _compile.host_target(),
        _runtime.cpu_level(),
    ).read_text()
    assert "@llvm.sin.f64" in ir
    assert "@mrlang_take" not in ir
    assert (
        sum("fork_call(" in line and "call void" in line for line in ir.splitlines())
        == 1
    )


def test_complex_routed_pipeline(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(287)
    x = torch.randn(2, 7, 3, dtype=torch.complex128, generator=g, requires_grad=True)
    w = torch.randn(3, 7, 3, dtype=torch.double, generator=g)
    w[1, 1, 0] = 0
    w.requires_grad_()
    z = x.new_tensor([0.75 - 0.1j, -0.5], requires_grad=True)
    edges = ("periodic", "zero")

    def radial(t):
        return t / torch.sqrt(1 + t.real**2 + t.imag**2)

    first = mr.StencilStage(
        w,
        [(1, 0), (-1, 0), (0, 0)],
        channels=(2, 2),
        routes=((0, 0, 0), (0, 1, 1), (1, 1, 2)),
        boundary=edges,
        response=radial,
    )
    last = mr.StencilStage(
        z,
        [(0, 1), (1, 0)],
        channels=(2, 1),
        routes=((0, 0, 0), (0, 1, 1)),
        boundary=edges,
    )
    opts = dict(parts=2, block=2, reduction="energy")
    plan = mr.plan_stencil_stages(x, [first, last], **opts)
    assert plan.reach == ((1, 2), (0, 1))
    args = (x, w, z)

    def ref(a, b, c):
        u = radial(b[0] * a[0].roll(-1, 0) + b[1] * a[1].roll(1, 0))
        v = radial(b[2] * a[1])
        y = c[0] * torch.nn.functional.pad(u[:, 1:], (0, 1)) + c[1] * v.roll(-1, 0)
        return torch.view_as_real(y).square().sum() / 2

    def apply(a, b, c):
        return plan(a, weights=(b, c))

    with mr.build_stencils(tmp_path / "stages"):
        plan(x)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "stages"):
        actual = apply(*args)
        expected = ref(*args)
        torch.testing.assert_close(actual, expected)
        direction = tuple(a.detach().flip(0) for a in args)
        torch.testing.assert_close(
            torch.func.jvp(apply, args, direction), torch.func.jvp(ref, args, direction)
        )

        def second(y):
            grad = torch.autograd.grad(y, args, create_graph=True)
            product = sum(
                (a.conj() * b).real.sum() for a, b in zip(grad, direction, strict=True)
            )
            return grad, torch.autograd.grad(product, args)

        torch.testing.assert_close(second(actual), second(expected))


def test_invalid_fringe_cannot_pollute_gradients():
    x = torch.ones(8, dtype=torch.double, requires_grad=True)
    w = x.new_ones(2, 8)
    w[0, :-1] = -0.5
    stage = mr.StencilStage(w, [(0,), (1,)], boundary=("zero",), response=torch.sqrt)
    plan = mr.plan_stencil_stages(x, [stage], parts=2)
    # The discarded last entry of the first extended tile sees negative
    # input if the exponent is computed on its artificial boundary.
    y = plan(x)
    expected = (w[0] * x + torch.nn.functional.pad(x[1:], (0, 1))).sqrt()
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), x), torch.autograd.grad(expected.sum(), x)
    )


def test_mixed_seam_fallback_and_memory():
    x = torch.arange(15, dtype=torch.double)
    a = mr.StencilStage(x.new_ones(1), [(-1,)], boundary=("periodic",))
    b = mr.StencilStage(x.new_ones(1), [(2,)], boundary=("clamp",))
    p = mr.plan_stencil_stages(x, [a, b], parts=3)
    assert p.chosen.block == 1 and any("wrapped" in reason for reason in p.refusals)
    torch.testing.assert_close(p(x), x.roll(1)[torch.arange(2, 17).clamp_max(14)])
    with pytest.raises(ValueError, match="wrapped"):
        mr.plan_stencil_stages(x, [a, b], parts=3, block=2)
    with mr.memory(budget=1), pytest.raises(MemoryError):
        p(x)
    with pytest.raises(ValueError, match="weights"):
        p(x, weights=[x.new_zeros(2), b.weights])


@pytest.mark.parametrize(
    "response",
    [
        torch.floor,
        torch.tanh,
        lambda u: u.detach(),
        lambda u: u.half().float(),
        lambda u: u * torch.rand(1),
    ],
)
def test_response_guard(response):
    x = torch.ones(3)
    stage = mr.StencilStage(x[:1], [(0,)], boundary=("zero",), response=response)
    with pytest.raises(ValueError):
        mr.plan_stencil_stages(x, [stage])


def test_budget_forces_joint_block():
    x = torch.linspace(-1, 1, 65 * 17, dtype=torch.double).reshape(65, 17)
    edges = ("periodic", "clamp")
    a = mr.StencilStage(x.new_ones(1), [(-1, 0)], boundary=edges, response=torch.sin)
    b = mr.StencilStage(x.new_ones(1), [(1, 0)], boundary=edges)
    with mr.memory(budget=x.nbytes):
        p = mr.plan_stencil_stages(x, [a, b], reduction="energy")
        assert p.chosen.block == 2 and p.chosen.parts > 1
        assert p.chosen.peak_bytes <= x.nbytes
        torch.testing.assert_close(p(x), x.sin().square().sum() / 2)
        with pytest.raises(MemoryError):
            mr.plan_stencil_stages(x, [a, b], reduction="energy", block=1)


def test_reject_learned_closure():
    x = torch.ones(3)
    scale = torch.tensor(1.0, requires_grad=True)
    stage = mr.StencilStage(
        x[:1], [(0,)], boundary=("zero",), response=lambda u: u * scale
    )
    with pytest.raises(ValueError):
        mr.plan_stencil_stages(x, [stage])


def test_periodic_pair_single_gather():
    g = torch.Generator().manual_seed(971)
    x = torch.randn(1, 13, 9, dtype=torch.double, generator=g, requires_grad=True)
    a = torch.randn(2, dtype=x.dtype, generator=g, requires_grad=True)
    b = torch.randn(3, dtype=x.dtype, generator=g, requires_grad=True)
    edges = ("periodic",) * 2
    s = mr.StencilStage(
        a,
        [(1, 0), (0, 1)],
        boundary=edges,
        channels=(1, 2),
        routes=((0, 0, 0), (1, 0, 1)),
    )
    t = mr.StencilStage(
        b,
        [(-1, 0), (0, -1), (0, 1)],
        boundary=edges,
        channels=(2, 1),
        routes=((0, 0, 0), (0, 1, 1), (0, 0, 2)),
        response=torch.sin,
    )
    fused = s.then(t)
    assert fused.offsets == ((0, 0), (1, 1))
    value = mr.plan_stencil_stages(x, [fused], parts=3, reduction="energy")(x)
    ref = (
        torch.sin(
            (a[0] * b[0] + a[1] * b[1]) * x + a[0] * b[2] * x.roll((-1, -1), (1, 2))
        )
        .square()
        .sum()
        / 2
    )
    torch.testing.assert_close(value, ref)
    for left, right in zip(
        torch.autograd.grad(value, (x, a, b)),
        torch.autograd.grad(ref, (x, a, b)),
        strict=True,
    ):
        torch.testing.assert_close(left, right)
    with pytest.raises(ValueError, match="nonlinear"):
        t.then(s)


def test_periodic_only():
    w = torch.tensor([1.0, -1.0])
    s = mr.StencilStage(w, [(1,), (0,)], boundary=("periodic",))
    assert torch.equal(s.then(s).weights, torch.tensor([1.0, -2.0, 1.0]))
    with pytest.raises(ValueError, match="periodic"):
        s.then(mr.StencilStage(w, [(1,), (0,)], boundary=("clamp",)))


@pytest.mark.parametrize("reduction", ["none", "energy"])
@pytest.mark.parametrize("turned", [False, True])
def test_a_chain_runs_all_its_stages_in_one_call(
    reduction, turned, monkeypatch, tmp_path
):
    g = torch.Generator().manual_seed(6)
    x = torch.randn(7, 5, dtype=torch.complex64, generator=g)
    edges = ("periodic", "clamp")
    w = torch.randn(3, 7, 5, generator=g)
    if turned:  # not in order: a kernel reads a copy, which no later write would reach
        w = w.mT.contiguous().mT
    first = mr.StencilStage(
        w,
        [(1, 0), (0, -1), (0, 0)],
        boundary=edges,
        channels=(1, 2),
        routes=((0, 0, 0), (1, 0, 1), (1, 0, 2)),
        response=lambda t: t / torch.sqrt(1 + t.real**2 + t.imag**2),
    )
    last = mr.StencilStage(
        torch.tensor([0.5, -0.25]),
        [(0, 1), (-1, 0)],
        boundary=("zero", "periodic"),
        channels=(2, 1),
        routes=((0, 0, 0), (0, 1, 1)),
    )
    field = x[None]
    plan = mr.plan_stencil_stages(field, [first, last], parts=1, reduction=reduction)
    given = (first.weights, last.weights)
    # Weights given with the call go stage by stage, by the same kernels.
    with mr.build_stencils(tmp_path / "bundle"):
        want = plan(field, weights=given)
    with mr.use_stencils(tmp_path / "bundle"):
        torch.testing.assert_close(plan(field), want)
        with monkeypatch.context() as m:
            if not turned:
                m.setattr(_stencil_plan, "_kernel", None)
                m.setattr(_stencil, "_kernel", None)
            torch.testing.assert_close(plan(field), want)
    w.mul_(2)
    torch.testing.assert_close(plan(field), plan(field, weights=given))
    assert not torch.allclose(plan(field), want)
