"""Finite moment, partition and solver witnesses. No stochastic sampling.
Use the same bounds on both backends."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import uncertainty as u

WHERE = ["cpu"] + ["cuda"] * torch.cuda.is_available()


@pytest.mark.parametrize("device", WHERE)
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("offset,scale", [(0.0, 1.0), (1024.0, 0.25), (0.0, 2.0**40)])
def test_moments(joint, centred, offset, scale, device):
    # A partial block after 1024 voxels. Real and imaginary parts are separate
    # channels. Splitting a second group at 32 applies to diagonal mode only.
    g = torch.Generator().manual_seed(173051)
    count, n, channels = 17, 1031, 3 if joint else 17
    values = torch.randn(count, n, channels, dtype=torch.complex64, generator=g)
    values = values * scale + complex(offset, -offset)
    given = values.to(device)
    outputs = u._Outputs([given[0].T], 1, joint)

    def part(a, b):
        s = u._Moments(outputs, given.device, centred)
        for t in given[a:b]:
            s.add([t.T])
        return s

    # Form an independent scalar reference over the exact stored inputs.
    raw = torch.view_as_real(values).double().flatten(2).transpose(1, 2)
    if centred:
        raw = raw - raw.mean(0)
    pairs = (
        torch.triu_indices(2 * channels, 2 * channels)
        if joint
        else torch.arange(2 * channels).repeat(2, 1)
    )
    products = raw[:, pairs[0]] * raw[:, pairs[1]]
    exact = products.sum(0) / (count - int(centred))
    together = part(0, count)
    groups = part(0, 0)
    for a, b in [(0, 3), (3, 3), (3, 10), (10, count)]:
        groups.merge(part(a, b))
    errors = []
    for sums in (together, groups):
        assert sums.count == count
        discrepancy = (sums.maps().cpu().double() - exact).abs()
        if not centred:
            # One product, at most count additions including merges, division.
            # Two more units account for the double reference comparison.
            ku = (count + 4) * 2.0**-24
            assert torch.all(discrepancy <= ku / (1 - ku) * products.abs().mean(0))
        denominator = scale**2 if centred else max(scale, offset) ** 2
        err = float(discrepancy.max() / denominator)
        assert err < (0.003 if offset and centred else 3e-6), err
        errors.append(err)
    print(device, "moment", joint, centred, offset, scale, *errors)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 2.0**80])
@pytest.mark.parametrize("device", WHERE)
def test_failure_visible(bad, device):
    healthy = torch.ones(1031, device=device)
    badrow = healthy.clone()
    badrow[-1] = bad
    outputs = u._Outputs([healthy], 1, True)
    sums = u._Moments(outputs, healthy.device, True)
    for t in (healthy, badrow, healthy):
        sums.add([t])
    maps = sums.maps().cpu()
    assert torch.equal(maps[0, :-1], torch.zeros(1030))
    assert not maps[0, -1].isfinite()
    with pytest.warns(Warning):
        u._failed(maps, "run")


def triangular(n, dtype):
    t = torch.eye(n, dtype=dtype)
    t[1, 0] = 0.3 + 0.1j if t.is_complex() else 0.3
    t[-1, 0] = -0.2
    return t


@pytest.mark.parametrize("axis", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("device", WHERE)
def test_absolute_places(axis, dtype, device):
    shape = (4, 3, 5, 2)
    data = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 53
    data = data.to(dtype)
    if data.is_complex():
        data = data + 1j * data.flip(2)
    factor = triangular(shape[axis], dtype) if axis is not None else None
    given = data.to(device)
    for dims in [(), (4, 1, 1, 1), (3, 1, 1), (4, 1, 5, 2), shape]:
        scale = torch.linspace(0.01, 0.07, math.prod(dims)).reshape(dims)
        if factor is None:
            source = u.Noisy(given, scale.to(device))
            ref = data.double() if not data.is_complex() else data.cdouble()
            ref = ref * scale
        else:
            source = u.Noisy(
                given,
                scale.to(device),
                coils=(factor @ factor.mH).to(device),
                axis=axis,
            )
            adj = factor.to(torch.complex128 if data.is_complex() else torch.float64).mH
            ref = (data.to(adj.dtype) * scale).movedim(axis, -1) @ adj.T
            ref = ref.movedim(-1, axis)
        whole = source._back(given)
        torch.testing.assert_close(whole.cpu().to(ref.dtype), ref, rtol=1e-6, atol=2e-8)
        if axis == 0:
            assert source._pieces() == [slice(0, 4)]
        else:
            parts = [source._back(given[a:b], a) for a, b in [(0, 1), (1, 3), (3, 4)]]
            torch.testing.assert_close(torch.cat(parts), whole, rtol=0, atol=0)


def real_rows(z):
    return torch.view_as_real(z.resolve_conj()).flatten()


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("device", WHERE)
def test_same_data_calibration(shared, device):
    # The same complex measurements can both calibrate a gain and supply
    # its input. Separate positional sources with identical data stay distinct.
    g = torch.Generator().manual_seed(173052)
    shape = (3, 2, 5)
    y = torch.randn(shape, dtype=torch.complex64, generator=g)
    std = torch.linspace(0.02, 0.2, 15).view(3, 1, 5)
    L = triangular(2, y.dtype)
    noisy = u.Noisy(y.to(device), std.to(device), coils=(L @ L.mH).to(device), axis=1)
    noisy._pieces = lambda: [slice(0, 1), slice(1, 3)]

    def task(data, scan=None):
        scan = data if scan is None else scan
        h = scan[:, 0].flatten()
        gain = torch.vdot(h, scan[:, 1].flatten()) / (torch.vdot(h, h).real + 0.25)
        return (data[:, 0] + gain * data[:, 1]).mean()

    sources = [noisy] if shared else [noisy, noisy]
    found = u.covariance(
        task, *sources, method="gradients", space=0, joint=True, check=False
    )
    assert found.draws == 0
    Y = y.cdouble()
    a, b = Y.unbind(1)
    den = a.abs().square().sum() + 0.25
    gain = (a.conj() * b).sum() / den
    columns = []
    for source in range(len(sources)):
        for unit in torch.eye(2 * y.numel(), dtype=torch.float64):
            z = torch.view_as_complex(unit.view(*shape, 2))
            d = torch.einsum("ab,ibj->iaj", L.cdouble(), z) * std
            da, db = d.unbind(1)
            dg = (
                (da.conj() * b + a.conj() * db).sum()
                - gain * 2 * (a.conj() * da).real.sum()
            ) / den
            tangent = (da + gain * db).mean() if source == 0 else 0
            if shared or source == 1:
                tangent = tangent + dg * b.mean()
            columns.append(real_rows(tangent))
    matrix = torch.stack(columns, 1)
    cov = matrix @ matrix.T
    torch.testing.assert_close(
        found.maps.cpu().double(),
        cov[torch.triu_indices(2, 2).unbind()],
        rtol=2e-6,
        atol=2e-9,
    )
    print("shared" if shared else "independent", cov.tolist())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", WHERE)
def test_coupled_response(dtype, device):
    # T(x,p)=tanh(Ax+p). ||A||2 < .42 gives a global contraction.
    g = torch.Generator().manual_seed(173053)
    a = torch.randn(9, 9, generator=g, dtype=dtype)
    a = a * (0.39 / torch.linalg.matrix_norm(a, ord=2))
    p, v, w = torch.randn(3, 9, generator=g, dtype=dtype)
    A = a.double()
    assert torch.linalg.matrix_norm(A, ord=2) < 0.42
    x = torch.zeros_like(p, dtype=torch.float64)
    for _ in range(60):
        x = torch.tanh(A @ x + p.double())
    d = torch.diag(1 - x**2)
    jac = torch.linalg.solve(torch.eye(9) - d @ A, d)
    jv = jac @ v.double()
    jw = jac @ w.double()
    mixed = jac @ (-2 * x * (A @ jv + v.double()) * (A @ jw + w.double()))

    rhs = jac.T @ w.double()
    a, p, v, w, x = (t.to(device) for t in (a, p, v, w, x))

    def response(**options):
        return mr.fixed_point_response(
            lambda z, b: (a @ z + b).tanh(),
            x.to(dtype),
            (p,),
            contraction=0.42,
            radius=1,
            tol=1e-5 if dtype == torch.float32 else 1e-12,
            **options,
        )

    tangent = response(tangent=(v,))
    (pull,) = response(cotangent=w)
    second = response(mixed=((v,), (w,)))
    tol = 3e-5 if dtype == torch.float32 else 3e-12
    errors = []
    for got, exact in [(tangent, jv), (pull, rhs), (second, mixed)]:
        errors.append(float((got.cpu().double() - exact).norm() / exact.norm()))
        assert errors[-1] < tol, errors
    with pytest.raises(RuntimeError, match="candidate failed fixed-point residual"):
        mr.fixed_point_response(
            lambda z, b: (a @ z + b).tanh(),
            x.to(dtype) + 0.2,
            (p,),
            contraction=0.42,
            radius=1,
            tangent=(v,),
        )
    print(dtype, errors)


def test_descriptor_limits(monkeypatch):
    x = torch.zeros(1)
    source = u.Noisy(x)

    def unreachable(*args):
        pytest.fail("the source range must be checked before execution")

    with pytest.raises(ValueError, match="channels"):
        u.Noisy(torch.zeros(32769), coils=x)
    with pytest.raises(ValueError, match="count"):
        u.replicas(unreachable, source, count=u.DRAWS + 1)
    with pytest.raises(ValueError, match="probes"):
        u.covariance(unreachable, source, method="probes", probes=u.DRAWS, check=True)
    monkeypatch.setattr(u, "REPLICAS", 1)
    with pytest.raises(ValueError, match="sources"):
        u.covariance(unreachable, source, source)


def test_moment_partition_guards(monkeypatch):
    x = torch.zeros(4, 3, 5)
    source = u.Noisy(x, coils=torch.eye(4))
    outputs = u._Outputs([x, x], 3, True)
    centred = u._Moments(outputs, x.device, True)
    centred.add([x, x])
    wrong = u._Moments(outputs, x.device, False)
    wrong.add([x, x])
    other = u._Moments(u._Outputs([x, x], 3, False), x.device, True)
    other.add([x, x])

    def unreachable(*args):
        pytest.fail("invalid descriptors must not reach a native launch")

    monkeypatch.setattr(u, "_launch", unreachable)
    for first, count in [(-1, 1), (4, 1), (1, 4), (2**64, 1), (0, 2**64)]:
        with pytest.raises(ValueError, match="partition"):
            source._drawn(0, 0, 0).part(first, count)
    with pytest.raises(ValueError, match="partition"):
        source._back(x[:2])
    with pytest.raises(ValueError, match="noise buffer"):
        source._back(x.double())
    for bad in (centred, wrong, other):
        with pytest.raises(ValueError, match="partitions"):
            centred.merge(bad)
    with pytest.raises(ValueError, match="other shapes"):
        centred.add([x.double(), x])
    outputs.pairs[1] = (0, 2)
    with pytest.raises(ValueError, match="pair outside"):
        u._Moments(outputs, x.device, True)


def test_native_moment_owners_follow_the_consumer_stream(monkeypatch):
    """Trace real descriptor construction without launching device work.
    In a merge the other sums and means are separate borrowed pointers."""
    import contextlib
    import ctypes
    from types import SimpleNamespace

    x = torch.ones(3, 4)
    source = u.Noisy(x, x, torch.eye(3))
    outputs = u._Outputs([x], 2, True)
    left, right = (u._Moments(outputs, x.device, True) for _ in range(2))
    grouped = u._Moments(outputs, x.device, False)
    stream = SimpleNamespace(cuda_stream=42)
    launch = u._launch
    seen, queued = set(), []

    def record(tensor, queue):
        assert queue is stream
        seen.add(tensor.data_ptr())

    def raw(given, way, queue):
        d = ctypes.cast(given, ctypes.POINTER(u._Sums)).contents
        assert queue == 42
        required = {d.v[0], d.mean, d.sum, d.pairs}
        if way == u.MERGE:
            required.add(d.other)
        assert required == seen
        seen.clear()
        queued.append(way)
        return 0

    def draw(given, _back, queue):
        d = ctypes.cast(given, ctypes.POINTER(u._Draw)).contents
        assert queue == 42 and seen == {d.out, d.scale, d.factor}
        seen.clear()
        queued.append("draw")
        return 0

    def group(given, lanes, queue):
        d = ctypes.cast(given, ctypes.POINTER(u._Group)).contents
        assert queue == 42 and lanes == d.sums.more == 3
        assert d.stride[0] == x.numel()
        assert seen == {d.sums.v[0], d.sums.sum, d.sums.pairs}
        seen.clear()
        queued.append("group")
        return 0

    def on_card(entry, _device, problem, way):
        launch(entry, torch.device("cuda", 0), problem, way)

    lib = SimpleNamespace(
        mrlang_cuda_draws=draw,
        mrlang_cuda_moments=raw,
        mrlang_cpu_probe_group=group,
        mrlang_cuda_probe_group=group,
    )
    monkeypatch.setattr(u, "moments_library", lambda _: lib)
    monkeypatch.setattr(u, "_launch", on_card)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.Tensor, "record_stream", record)
    monkeypatch.setattr(torch.cuda, "device", contextlib.nullcontext)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    source.draw(0, 0, 0)
    left.add([x])
    right.add([x])
    left.merge(right)
    grouped.add_group([x.repeat(3, 1, 1)])
    assert queued == ["draw", u.CENTRED, u.CENTRED, u.MERGE, "group"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs physical CUDA streams")
def test_moment_consumers_keep_other_streams_allocations():
    """Order the producer explicitly and release its storage immediately
    after enqueue. Further allocations on that producer must not reuse it
    before the last native consumer finishes."""
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    shape = (4, 65539)
    with torch.cuda.stream(producer):
        a = torch.full(shape, 2.0, device="cuda")
        scale = torch.full_like(a, 0.125)
        source = u.Noisy(a, scale, torch.eye(4, device="cuda"))
        expected = source.draw(11, 0, 3)
        outputs = u._Outputs([a], 2, True)
        other = u._Moments(outputs, a.device, True)
        other.add([a])
        batch = a.repeat(3, 1, 1)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        sampled = source.draw(11, 0, 3)
        here = u._Moments(outputs, a.device, True)
        here.add([torch.zeros_like(a)])
        here.merge(other)
        result = here.maps()
        probes = u._Moments(outputs, a.device, False)
        probes.add_group([batch])
        product = probes.maps()
    del source, scale, a, other, batch
    with torch.cuda.stream(producer):
        scratch = [torch.full(shape, -7.0, device="cuda") for _ in range(8)]
        scratch.extend(torch.full((3, *shape), -7.0, device="cuda") for _ in range(2))
    consumer.synchronize()
    producer.synchronize()
    assert torch.equal(expected, sampled)
    assert result.eq(2).all()
    assert product.eq(4).all()
    del scratch
