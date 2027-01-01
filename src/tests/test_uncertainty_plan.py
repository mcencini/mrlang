"""Numerical, storage and semantic checks for the native uncertainty plan."""

import weakref

import mrlang as mr
import pytest
import torch
from mrlang import uncertainty as u
from mrlang._call import extension

pytestmark = pytest.mark.skipif(
    not hasattr(extension(), "uncertainty_plan"),
    reason="requires updated native planner",
)


def test_native_panels_cover_the_upper_triangle_once():
    plan = extension().uncertainty_plan
    for n in range(2, 33):
        pairs = n * (n + 1) // 2
        fixed = 4 * (n + pairs) + 2 * 1000
        for slots in range(0, n + 2):
            budget = fixed + slots * 1000
            kind, checks, pulls, live, sums, working, panels = plan(
                1, n, 1, True, 1, 0, 1000, 1000, False, budget
            )
            assert kind == 1 and not checks and sums == 4 * pairs
            assert live == min(n, max(2, slots))
            assert working == fixed + live * 1000
            visits = []
            expected = 0
            for first, end in panels:
                assert end - first + int(end < n) <= live
                expected += n - first
                for j in range(first, n):
                    visits.extend((i, j) for i in range(first, min(j + 1, end)))
            assert sorted(visits) == [(i, j) for i in range(n) for j in range(i, n)]
            assert pulls == expected
            for draws, want in [(expected, 1), (expected - 1, 2)]:
                assert (
                    plan(0, n, 1, True, draws, 0, 1000, 1000, False, budget)[0] == want
                )


def test_native_guards_locks_and_scaling():
    plan = extension().uncertainty_plan
    for mode in (2, 3):
        a, b = (
            plan(mode, 5, 21, True, m, 0, 96, 60, False, 8192) for m in (2, 1 << 44)
        )
        assert a == b
        kind, checks, pulls, live, sums, _, panels = a
        assert kind == mode and not checks and not panels and live == 0
        assert pulls == int(mode == 2)
        assert sums == 4 * 21 * (15 + 5 * int(mode == 3))
    with pytest.raises(RuntimeError, match="byte count"):
        plan(1, 32, 1 << 60, True, 3, 0, 256, 256, False, 4000)
    with pytest.raises(RuntimeError, match="invalid"):
        plan(3, 2, 1, True, 1, 0, 256, 256, False, 4000)
    with pytest.raises(RuntimeError, match="invalid"):
        plan(1, 33, 1, True, 2, 0, 256, 256, False, 4000)
    choose = extension().draw_parts
    assert choose((800, 496, 256), (1, 1, 0), 4096, 1024) == (1, 0, 0)
    assert choose((800, 496, 256), (0, 1, 1), 4096, 1024) == (0, 1, 1)
    assert choose((800, 496, 256), (1, 1, 1), 65536, 800) == (1, 0, 0)
    with pytest.raises(RuntimeError, match="invalid"):
        choose((800,), (), 4096, 1024)


def test_held_joint_pullbacks_follow_the_budget(monkeypatch):
    g = torch.Generator().manual_seed(151230)
    a = torch.randn(7, 55, generator=g)
    source = u.Noisy(torch.randn(5, 11, generator=g), 0.125)

    def program(x):
        return a @ x.flatten()

    seen, peak = [], []
    back = u._Sensitivity.back

    def observed(self, weights):
        grads = back(self, weights)
        seen.append(weakref.ref(grads[0]))
        peak.append(sum(ref() is not None for ref in seen))
        return grads

    monkeypatch.setattr(u._Sensitivity, "back", observed)
    with mr.memory(budget=1024):
        got = u.covariance(
            program,
            source,
            space=0,
            method="gradients",
            joint=True,
            probes=1,
            check=False,
        )
    assert max(peak) == 2 and len(peak) == 27
    assert not any(ref() is not None for ref in seen)
    assert got.method == "gradients" and got.draws == 0
    gram = a.double() @ a.double().T * 0.125**2
    for i, j in got.pairs:
        torch.testing.assert_close(got.between((0, i), (0, j)), gram[i, j].float())


def test_automatic_choice_counts_locality_and_recomputation():
    g = torch.Generator().manual_seed(230)
    x = torch.randn(3, 11, 13, generator=g)
    source = u.Noisy(x, 0.07)
    a = torch.randn(6, 3, generator=g)

    def program(z):
        return (a @ z.flatten(1)).reshape(6, 11, 13)

    how = dict(joint=True, space=2, seed=29, probes=20)
    full = u.covariance(program, source, **how)
    assert full.method == "gradients"
    with mr.memory(budget=24000):
        exact = u.covariance(program, source, method="gradients", **how)
        auto = u.covariance(program, source, **how)
        probes = u.covariance(program, source, method="probes", **how)
    assert auto.method == probes.method == "probes"
    assert auto.draws == 20 and exact.draws == 0
    torch.testing.assert_close(full.maps, exact.maps, rtol=0, atol=0)
    assert full.linearity == exact.linearity
    torch.testing.assert_close(auto.maps, probes.maps, rtol=0, atol=0)
    assert auto.linearity == probes.linearity


def test_replica_first_run_is_not_a_shape_probe():
    g = torch.Generator().manual_seed(230)
    a = torch.randn(4, 8, generator=g, dtype=torch.cfloat)
    b = torch.randn(4, 8, generator=g, dtype=torch.cfloat)
    sources = u.Noisy(a, 0.1), u.Noisy(b, 0.2)
    calls = []

    def nonlinear(x, y):
        calls.append((type(x), type(y)))
        return (x + y).abs().square()

    with mr.memory(budget=2048):
        got = u.replicas(nonlinear, *sources, count=13, seed=82)
    assert len(calls) == 13
    assert calls[0] == (torch.Tensor, torch.Tensor)
    assert calls[1:] == [(torch.Tensor, u.Drawn)] * 12
    expected = u.replicas(nonlinear, *sources, count=13, seed=82)
    assert got.method == "replicas" and got.draws == 13
    torch.testing.assert_close(got.maps, expected.maps)
    torch.testing.assert_close(got.value, expected.value)


def test_legacy_call_has_a_rebuild_diagnostic(monkeypatch):
    x = torch.linspace(0, 1, 16)
    noise = u.Noisy(x, 0.1)

    def program(a):
        return a.sum(), a.square().sum()

    expected = u.covariance(program, noise, joint=True, method="gradients", check=False)
    monkeypatch.setattr(u, "extension", lambda: object())
    with pytest.warns(RuntimeWarning, match="build_modules.py --only call"):
        got = u.covariance(program, noise, joint=True, method="gradients", check=False)
    torch.testing.assert_close(got.maps, expected.maps)


def test_previous_planner_can_still_take_serial_probes(monkeypatch):
    from types import SimpleNamespace

    native = extension()
    old = SimpleNamespace(
        uncertainty_plan=native.uncertainty_plan, draw_parts=native.draw_parts
    )
    source = u.Noisy(torch.arange(18, dtype=torch.float32))
    kwargs = dict(method="probes", check=False, probes=11)
    want = u.covariance(lambda x: -x, source, **kwargs)
    monkeypatch.setattr(u, "extension", lambda: old)
    with pytest.warns(
        RuntimeWarning, match="serial probes.*build_modules.py --only call"
    ):
        got = u.covariance(lambda x: -x, source, **kwargs)
    torch.testing.assert_close(got.maps, want.maps, rtol=0, atol=0)


probe_planner = pytest.mark.skipif(
    not hasattr(extension(), "probe_width"), reason="requires updated probe planner"
)


@probe_planner
def test_probe_limits_and_overflow():
    def width(*args, cache=0):
        return extension().probe_width(*args, cache)

    assert width(8, 1000, 20, 10, 10, 20, cache=39) == 1
    assert width(8, 1000, 20, 10, 10, 20, cache=65) == 3
    assert width(8, 1000, 20, 200, 10, 20) == 1
    assert width(8, 99, 20, 10, 10, 20) == 1
    assert width(8, 100, 20, 10, 10, 20) == 2
    assert width(5, 1000, 20, 10, 10, 20) == 5
    assert width(1 << 44, 1000, 20, 10, 10, 20) == 8
    assert width(10, 2**63 - 1, 0, 2**63 - 1, 1, 1) == 1
    for bad in [0, -1, (1 << 44) + 1]:
        with pytest.raises((ValueError, RuntimeError)):
            width(bad, 1024, 0, 1, 1, 1)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires physical CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize("probes", [16, 19])
@probe_planner
def test_probe_groups_preserve_the_counter_and_each_signed_moment(
    monkeypatch, check, probes, device
):
    rng = torch.Generator().manual_seed(151)
    x, y = torch.randn(2, 3, 7, 5, generator=rng, dtype=torch.cfloat).to(device)
    sources = u.Noisy(x, 0.075), u.Noisy(y, 0.25)

    def f(x, y):
        return (
            (x * 2 + (x - y).roll(1, 2).conj()).transpose(-1, -2),
            x.real.transpose(-1, -2),
            torch.ones(5, 7, device=x.device),
        )

    calls = []
    real = u._Sensitivity.batch

    def track(self, moved):
        calls.append(tuple((t.shape[0], t.data_ptr()) for t in moved))
        return real(self, moved)

    monkeypatch.setattr(u._Sensitivity, "batch", track)
    kwargs = dict(method="probes", joint=True, probes=probes, check=check, seed=521)
    batched = u.covariance(f, *sources, **kwargs)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert all(n == 8 for n, _ in calls[0])
    with mr.memory(budget=1024):
        serial = u.covariance(f, *sources, **kwargs)
    assert len(calls) == 2 and batched.draws == serial.draws == probes
    torch.testing.assert_close(batched.maps, serial.maps, rtol=0, atol=0)
    assert batched.linearity == serial.linearity


def test_probe_graph_rejects_opaque_code_and_custom_laws(monkeypatch):
    x = torch.arange(35, dtype=torch.float32).reshape(5, 7)

    class Identity(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            return t

        @staticmethod
        def backward(ctx, grad):
            return Identity.apply(grad)

    monkeypatch.setattr(
        u._Sensitivity, "batch", lambda *a: pytest.fail("unexpected batch")
    )
    c = u.covariance(
        Identity.apply, u.Noisy(x), method="probes", probes=16, check=False
    )
    assert c.draws == 16

    class Custom(u.Noisy):
        pass

    d = u.covariance(lambda t: t, Custom(x), method="probes", probes=16, check=False)
    torch.testing.assert_close(c.maps, d.maps, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires physical CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("joint,real", [(True, 3), (False, 31)])
def test_native_group_and_legacy_serial_agree(monkeypatch, joint, real, device):
    from types import SimpleNamespace

    lib = u.moments_library(device)
    if not hasattr(lib, f"mrlang_{device}_probe_group"):
        pytest.skip("needs rebuilt native moments module")
    gen = torch.Generator().manual_seed(151230)

    def data(width):
        return [
            torch.randn(width, 2, 11, 7, generator=gen, dtype=torch.cfloat)
            .to(device)
            .conj()
            .transpose(-1, -2),
            torch.randn(width, real, 7, 22, generator=gen).to(device)[..., ::2],
        ]

    made = data(1)
    first = [x[0] for x in made]
    outputs = u._Outputs(first, 2, joint)
    a, b = (u._Moments(outputs, first[0].device, False) for _ in range(2))
    a.add(first)
    b.add(first)
    raw = u._launch
    enqueued = []

    def record(entry, *args):
        enqueued.append(entry)
        raw(entry, *args)

    monkeypatch.setattr(u, "_launch", record)
    name = f"mrlang_{device}_moments"
    old = SimpleNamespace(**{name: getattr(lib, name)})
    for width in range(2, 9):
        packed = data(width)
        enqueued.clear()
        a.add_group(packed)
        assert enqueued == ["probe_group"] * len(a.groups)
        with monkeypatch.context() as legacy:
            legacy.setattr(u, "moments_library", lambda _: old)
            b.add_group(packed)
        assert enqueued.count("moments") == len(b.groups) * width
        assert a.count == b.count
        torch.testing.assert_close(a.sum, b.sum, rtol=0, atol=0)
    with pytest.raises(ValueError, match="inconsistent"):
        a.add_group([packed[0][:-1], packed[1]])
    with pytest.raises(ValueError, match="inconsistent"):
        a.add_group(data(9))
