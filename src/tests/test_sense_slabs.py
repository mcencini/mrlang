"""Public CPU slab planner against a complete centered 3D SENSE normal."""

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _runtime
from mrlang.cpu_slabs import plan_sense_slabs


@pytest.fixture(autouse=True)
def deterministic_worker(monkeypatch):
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setenv("MRLANG_JIT", "0")
    monkeypatch.setenv("MRLANG_WISDOM", "0")
    count = _runtime.jit_compile_count()
    try:
        yield
        assert _runtime.jit_compile_count() == count
    finally:
        torch.set_num_threads(prior)


def inputs(depth=5):
    g = torch.Generator().manual_seed(971)

    def rand(*shape):
        return torch.randn(*shape, 12, 16, generator=g, dtype=torch.complex64)

    return rand(4), rand(depth), torch.rand(12, 16, generator=g), rand(depth)


def reference(base, modulation, mask, x):
    def centered(fn, u):
        return torch.fft.fftshift(fn(torch.fft.ifftshift(u), norm="ortho"))

    maps = (base[:, None] * modulation).cdouble()
    y = 0
    for coil in maps:
        data = centered(torch.fft.fftn, coil * x.cdouble())
        y = y + coil.conj() * centered(torch.fft.ifftn, mask.double().square() * data)
    return y


@pytest.mark.parametrize(
    "route,storage",
    [
        ("auto", "auto"),
        (("passes", "kernels"), ("retain", "recompute")),
        (("kernels", "passes"), ("recompute", "retain")),
        ("kernels", "retain"),
        ("passes", "recompute"),
    ],
)
def test_three_dimensional_normal(route, storage):
    b, m, w, x = inputs()
    original = [t.clone() for t in (b, m, w, x)]
    p = plan_sense_slabs(b, m, w, route=route, storage=storage)
    if route == "auto":
        assert len(p.candidates) == 16
        assert all(t.route == "passes" and t.retain for t in p.chosen.slabs)
    else:
        assert len(p.candidates) == 1
        for i, s in enumerate(p.chosen.slabs):
            assert s.route == (route if isinstance(route, str) else route[i])
            assert s.retain == (
                (storage if isinstance(storage, str) else storage[i]) == "retain"
            )
    for v in (x, x.flip(0)):
        y = p(v)
        torch.testing.assert_close(y, p(v), rtol=0, atol=0)
        torch.testing.assert_close(
            y.cdouble(), reference(b, m, w, v), rtol=4e-6, atol=4e-6
        )
    for a, c in zip(original, (b, m, w, x), strict=True):
        assert torch.equal(a, c)


def test_tight_budget_and_solver_reservation():
    b, m, w, x = inputs(3)
    plane = x[0].nbytes
    p = plan_sense_slabs(b, m, w, max_retained_bytes=4 * plane)
    assert [s.retain for s in p.chosen.slabs] == [False, True]
    assert p.chosen.retained_bytes == 4 * plane and p.refusals
    with pytest.raises(MemoryError):
        plan_sense_slabs(b, m, w, max_retained_bytes=0, storage="retain")
    floor = min(c.peak_bytes for c in p.candidates)
    with mr.memory(budget=floor - 1), pytest.raises(MemoryError):
        plan_sense_slabs(b, m, w)
    with mr.memory(budget=floor):
        low = plan_sense_slabs(b, m, w)
        assert low.chosen.peak_bytes == floor and low.chosen.retained_bytes == 0
        torch.testing.assert_close(
            low(x),
            reference(b, m, w, x).cfloat(),
            rtol=4e-6,
            atol=4e-6,
        )
        with mr.reserve(x, 1), pytest.raises(MemoryError):
            low(x)
    with mr.memory(slab=1), pytest.raises(ValueError, match="slab"):
        p(x)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_stale_coefficients(index):
    *args, x = inputs()
    p = plan_sense_slabs(*args, storage=("recompute", "retain"))
    args[index].add_(1)
    with pytest.raises(ValueError, match="changed"):
        p(x)


def test_missing_pass_fallback(monkeypatch):
    b, m, w, x = inputs()
    monkeypatch.setattr(_composed, "_every_way", lambda *a: {})
    with pytest.raises(ValueError, match="passes"):
        plan_sense_slabs(b, m, w, route="passes")
    p = plan_sense_slabs(b, m, w)
    assert all(t.route == "kernels" for t in p.chosen.slabs)
    torch.testing.assert_close(
        p(x).cdouble(), reference(b, m, w, x), rtol=4e-6, atol=4e-6
    )


def test_refuse_coupling_and_unstable_replay(monkeypatch):
    b, m, w, x = inputs()
    with pytest.raises(ValueError, match="coupled"):
        plan_sense_slabs(b, m, torch.rand_like(x.real))
    with pytest.raises(ValueError, match="contiguous"):
        plan_sense_slabs(b.requires_grad_(), m, w)
    b.requires_grad_(False)
    with pytest.raises(ValueError, match="split"):
        plan_sense_slabs(b, m, w, cut=True)
    p = plan_sense_slabs(b, m, w, cut=1)
    assert p.chosen.slabs[0].stop == 1
    with p._lock, pytest.raises(RuntimeError, match="concurrent"):
        p(x)
    with pytest.raises(ValueError, match="fixed"):
        p(x.requires_grad_())
    x.requires_grad_(False)
    with torch.autocast("cpu"), pytest.raises(ValueError, match="precision"):
        p(x)
    monkeypatch.setenv("MRLANG_WISDOM", "1")
    with pytest.raises(ValueError, match="wisdom"):
        p(x)
    monkeypatch.setenv("MRLANG_WISDOM", "0")
    torch.set_num_threads(2)
    with pytest.raises(ValueError, match="one CPU"):
        p(x)


def test_one_missing_route_is_mixed(monkeypatch):
    b, m, w, x = inputs(3)
    every = _composed._every_way

    def first_only(op, device, lacking):
        if op.ishape[0] == 1:
            return {}
        return every(op, device, lacking)

    monkeypatch.setattr(_composed, "_every_way", first_only)
    p = plan_sense_slabs(b, m, w)
    assert [s.route for s in p.chosen.slabs] == ["passes", "kernels"]
    assert p.refusals
    torch.testing.assert_close(
        p(x).cdouble(), reference(b, m, w, x), rtol=4e-6, atol=4e-6
    )


def test_repeated_cg_and_even_depth():
    b, m, w, x = inputs(4)
    p = plan_sense_slabs(b, m, w, route=("kernels", "passes"))
    damp = 0.25

    def solve(op, rhs):
        y = torch.zeros_like(rhs)
        r = rhs.clone()
        d = r
        rs = torch.vdot(r.flatten(), r.flatten()).real
        for _ in range(5):
            q = op(d) + damp * d
            alpha = rs / torch.vdot(d.flatten(), q.flatten()).real
            y = y + alpha * d
            r = r - alpha * q
            next_rs = torch.vdot(r.flatten(), r.flatten()).real
            d = r + (next_rs / rs) * d
            rs = next_rs
        return y

    with torch.no_grad():
        got = mr.cg(p, x, lam=damp, iters=5)
    want = solve(lambda v: reference(b, m, w, v), x.cdouble())
    assert (got.cdouble() - want).norm() <= 1e-5 * want.norm()


@pytest.mark.parametrize("cut", [1, 3])
@pytest.mark.parametrize("route", ["passes", "kernels"])
def test_singleton_plane_keeps_scheduled_axes(cut, route, monkeypatch):
    from mrlang import _items

    b, m, w, x = inputs(4)
    # Force availability of the flat alternative independently of the catalog.
    monkeypatch.setattr(_items._apply, "_there", lambda *args: True)
    p = plan_sense_slabs(b, m, w, cut=cut, route=route)
    for image in (x, x.flip(1)):
        torch.testing.assert_close(
            p(image).cdouble(), reference(b, m, w, image), rtol=4e-6, atol=4e-6
        )
