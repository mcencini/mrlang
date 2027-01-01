"""Steps of a stencil that share a launch: planned, differentiated and deployed.

A processor takes the same steps one after the other; what a card makes of the form is
checked in compiler/test/test_stencil_walk.py.
"""

import mrlang as mr
import pytest
import torch
from mrlang import _stencil_plan, _stencil_stages, _stencil_walk
from test_stencil import compiler  # noqa: F401
from test_stencil_steps import reference

pytestmark = pytest.mark.usefixtures("compiler")
SHIFTS = [(0, 0), (1, -1), (-2, 0)]


@pytest.mark.parametrize("edges", [("periodic", "zero"), ("zero", "clamp")])
def test_walks_and_derivatives(edges, tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(13, 9, dtype=torch.complex64, generator=g, requires_grad=True)
    w = torch.randn(3, generator=g) / 2
    opts = dict(boundary=edges, steps=5, representation="walk", block=2, tile=(5, 4))
    y = reference(x, w, SHIFTS, edges, 5)
    with mr.build_stencils(tmp_path / "bundle"):
        plan = mr.plan_stencil_steps(x, w, SHIFTS, **opts)
        plan(x)
    c = plan.chosen
    assert (c.representation, c.block, c.tile) == ("walk", 2, (5, 4))
    assert c.tile_bytes and c.evaluated_sites > 5 * x.numel()
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "bundle"):
        out = plan(x)
        torch.testing.assert_close(out, y)
        probe = torch.randn_like(x)
        ours = torch.autograd.grad(out, x, probe, create_graph=True)
        theirs = torch.autograd.grad(y, x, probe, create_graph=True)
        torch.testing.assert_close(ours, theirs)
        _, tangent = torch.func.jvp(plan, (x.detach(),), (probe,))
        torch.testing.assert_close(tangent, reference(probe, w, SHIFTS, edges, 5))


def test_what_cannot_share_a_launch_says_why():
    x, w = torch.randn(9, 8), torch.ones(3) / 3
    opts = dict(boundary=("periodic", "zero"), steps=4, representation="walk")
    with pytest.raises(ValueError, match="fixed weights"):
        mr.plan_stencil_steps(x, w.clone().requires_grad_(), SHIFTS, **opts)
    with pytest.raises(ValueError, match="no tile"):
        mr.plan_stencil_steps(x, w, SHIFTS, tile=(10, 8), **opts)
    with pytest.raises(ValueError, match="two steps"):
        mr.plan_stencil_steps(x, w, SHIFTS, block=1, **opts)
    with pytest.raises(ValueError, match="tile has"):
        mr.plan_stencil_steps(x, w, SHIFTS, tile=(4,), **opts)
    # Never chosen for a processor, which gains nothing from it.
    opts["representation"] = "auto"
    plan = mr.plan_stencil_steps(x, w, SHIFTS, **opts)
    assert "walk" not in {c.representation for c in plan.candidates}


def laplacian(n, periodic=True):
    shifts = [(0, 0, 0)]
    for a in range(3):
        for d in (1, -1):
            shifts.append(tuple(d * (a == b) for b in range(3)))
    w = torch.ones(7)
    edges = ("periodic" if periodic else "zero",) * 3
    return _stencil_plan._spec((n,) * 3, w, shifts, edges, torch.complex64)


@pytest.mark.parametrize("n", [64, 192, 320])
def test_the_tile_is_worth_its_halo(n):
    """What the formula must see whatever a card's speeds are."""
    device, spec = torch.device("cpu"), laplacian(n)
    known = [_stencil_walk.best([(spec, False)] * k, device) for k in range(2, 7)]
    assert known[0] is not None
    for k, found in zip(range(2, 7), known, strict=True):
        if found is None:
            continue
        assert found.shared <= 48 << 10
        assert found.evaluated > k * n**3
        assert all(1 <= t <= n for t in found.walk.tile)
        # The same tile again is the same launch.
        assert _stencil_walk.best(found.walk.steps, device, found.walk.tile) == found
        open_ends = _stencil_walk.best(
            [(laplacian(n, False), False)] * k, device, found.walk.tile
        )
        # Beyond the ends of a grid that ends there is no work.
        assert open_ends.evaluated < found.evaluated


def test_a_chain_of_different_stages():
    """Gradient, a bounded response, and minus the divergence: channels in between."""
    g = torch.Generator().manual_seed(3)
    x = torch.randn(11, 10, 9, generator=g)
    shifts, up, down = [], [], []
    for a in range(3):
        for d, slot in ((1, 1), (0, 0)):
            shifts.append(tuple(d * (a == b) for b in range(3)))
            up.append((a, 0, slot))
            down.append((0, a, slot))
    w, edges = x.new_tensor([-1.0, 1.0]), ("periodic",) * 3
    back = [tuple(-d for d in row) for row in shifts]

    def stages(response):
        return [
            mr.StencilStage(
                w, shifts, boundary=edges, channels=(1, 3), routes=up, response=response
            ),
            mr.StencilStage(w, back, boundary=edges, channels=(3, 1), routes=down),
        ]

    x = x.unsqueeze(0)
    curved = stages(lambda u: u / torch.sqrt(1 + u.square()))
    want = mr.plan_stencil_stages(x, curved, parts=1)(x)
    plan = mr.plan_stencil_stages(x, curved, tile=(4, 5, 3))
    assert plan.chosen.representation == "walk" and plan.chosen.block == 2
    torch.testing.assert_close(plan(x), want)
    with pytest.raises(ValueError, match="derivatives"):
        mr.plan_stencil_stages(x, curved, tile=(4, 5, 3), derivatives=True)
    # Without the response the chain is its own transpose.
    x.requires_grad_()
    plan = mr.plan_stencil_stages(x, stages(None), tile=(4, 5, 3), reduction="energy")
    (grad,) = torch.autograd.grad(plan(x), x)
    twice = mr.plan_stencil_stages(x, stages(None) * 2, parts=1)(x)
    torch.testing.assert_close(grad, twice)


def test_a_card_is_told_by_seconds(monkeypatch):
    """The choice for a card, on a stand-in: the speeds that are shipped."""
    for module in (_stencil_plan, _stencil_stages):
        monkeypatch.setattr(module, "_card", _stencil_plan._Seconds)
    spec, edges = laplacian(192), ("periodic",) * 3
    x, w = torch.empty(192, 192, 192, dtype=torch.complex64), torch.ones(7)
    opts = dict(boundary=edges, cache_bytes=1)
    plan = mr.plan_stencil_steps(x, w, spec.offsets, steps=6, **opts)
    ways = {c.representation: c for c in reversed(plan.candidates)}
    assert plan.chosen.representation == "walk" and plan.chosen.block > 1
    assert plan.chosen.score < min(ways["direct"].score, ways["fft"].score)
    # One launch for all steps holds nothing but the answer.
    whole = mr.plan_stencil_steps(x, w, spec.offsets, steps=3, block=3, **opts)
    assert whole.chosen.peak_bytes == x.nbytes
    stages = [mr.StencilStage(w, spec.offsets, boundary=edges)] * 6
    assert mr.plan_stencil_stages(x, stages, cache_bytes=1).chosen.tile
    # Which is what a budget too small for an array between the steps leaves.
    with mr.memory(budget=x.nbytes * 5 // 4):
        less = mr.plan_stencil_steps(x, w, spec.offsets, steps=3, **opts)
    assert less.chosen.block == 3 and not any(
        c.parts == 1 and c.representation == "direct" for c in less.candidates
    )


def test_a_step_takes_as_long_as_what_it_waits_for():
    """The memory, the cache and the arithmetic of a card go on meanwhile: a small
    step takes as long as its field and its answer take to cross.  Neighbours along the
    last axis come from the cache in one line.  A40, 256^3: 0.49 ms a step."""
    n, device = 256, torch.device("cpu")
    machine = _stencil_walk._machine(device)

    def seconds(offsets):
        edges, w = ("periodic",) * 3, torch.ones(len(offsets))
        spec = _stencil_plan._spec((n,) * 3, w, offsets, edges, torch.complex64)
        return _stencil_walk.alone(spec, device) - machine.launch

    crossing = 16 * n**3 / machine.memory
    near = [(0, 0, d) for d in range(-3, 4)]
    assert seconds(near) == pytest.approx(crossing)
    assert seconds(laplacian(n).offsets) < 1.5 * crossing
    apart = [(0, 20 * d, 0) for d in range(-3, 4)]
    assert seconds(apart) > 1.2 * seconds(near)
