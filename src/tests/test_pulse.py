"""Sampled pulses against products of matrix exponentials."""

import math

import mrlang as mr
import pytest
import torch
from mrlang.design import GAMMA

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SAMPLES, POINTS, DT = 70, 37, 1e-5


def case(device="cpu", dtype=torch.float64, large=False):
    g = torch.Generator().manual_seed(4)

    def noise(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=g)

    size = 40.0 if large else 1.0  # rotations of about two radians a sample
    given = {
        "b1": size * 2e-5 * torch.complex(noise(2, SAMPLES), noise(2, SAMPLES)),
        "gradient": size * 1e-2 * noise(SAMPLES, 3),
        "positions": 5e-2 * noise(POINTS, 3),
        "off_resonance": 200 * noise(POINTS),
        "maps": torch.complex(noise(2, POINTS), noise(2, POINTS)),
    }
    twice = dtype == torch.float64
    return {
        k: (
            v.to(device, v.dtype if twice else v.to(torch.complex64).dtype)
            if v.is_complex()
            else v.to(device, dtype)
        )
        for k, v in given.items()
    }


def field(b1, gradient, positions, off_resonance, maps):
    """Rotation vectors ``(samples, points, 3)``."""
    drive = 2 * math.pi * GAMMA * DT * torch.einsum("cs,cp->sp", b1, maps)
    z = GAMMA * gradient @ positions.mT + off_resonance
    return torch.stack([drive.real, drive.imag, 2 * math.pi * DT * z], -1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("large", [False, True])
def test_the_pair_is_the_product_of_the_rotations(device, large):
    given = case(large=large)
    pauli = torch.tensor(
        [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
        dtype=torch.complex128,
    )
    turns = field(**given).to(torch.complex128)
    whole = torch.eye(2, dtype=torch.complex128).expand(POINTS, 2, 2)
    steps = -0.5j * torch.einsum("spi,iab->spab", turns, pauli)
    for step in torch.linalg.matrix_exp(steps):
        whole = step @ whole
    for dtype, close in ((torch.float64, 1e-12), (torch.float32, 1e-4)):
        a, b = mr.spinors(dt=DT, **case(device, dtype, large))
        assert a.dtype == (torch.complex128 if close < 1e-9 else torch.complex64)
        assert (a.cpu() - whole[:, 0, 0]).abs().max() < close
        assert (b.cpu() - whole[:, 0, 1]).abs().max() < close


@pytest.mark.parametrize("device", DEVICES)
def test_magnetization_turns_and_relaxes(device):
    given = case()
    T1, T2 = torch.linspace(0.5, 40, POINTS), torch.linspace(0.2, 20, POINTS)
    start = torch.nn.functional.normalize(given["positions"], dim=1)
    M = start.clone()
    e1, e2 = (torch.exp(-500 * DT / t.to(torch.float64)) for t in (T1, T2))
    decay = torch.stack([e2, e2, e1], 1)
    rest = torch.stack([0 * e1, 0 * e1, 1 - e1], 1)
    x, y, z = field(**given).unbind(-1)
    zero = torch.zeros_like(x)
    turn = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1)
    for step in torch.linalg.matrix_exp(turn.unflatten(-1, (3, 3))):
        M = (step @ (decay * M + rest)[..., None])[..., 0] * decay + rest
    got = mr.play_pulse(dt=DT, start=start, T1=T1, T2=T2, **case(device))
    assert (got.cpu() - M).abs().max() < 1e-12
    # Without relaxation the pair says the same.
    a, b = mr.spinors(dt=DT, **case(device))
    M = mr.play_pulse(dt=DT, **case(device))
    cross = -2 * (a * b).conj()
    want = torch.stack([cross.real, cross.imag, a.abs() ** 2 - b.abs() ** 2], 1)
    assert (M - want).abs().max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("large", [False, True])
def test_gradients_match_differences(device, large):
    given = case(device, large=large)
    g = torch.Generator().manual_seed(5)
    more = {
        "T1": torch.linspace(0.5, 40, POINTS, dtype=torch.float64, device=device),
        "T2": torch.linspace(0.2, 20, POINTS, dtype=torch.float64, device=device),
        "start": torch.randn((POINTS, 3), dtype=torch.float64, generator=g).to(device),
    }

    def pair(**x):
        return torch.view_as_real(torch.stack(mr.spinors(**{"dt": DT, **x})))

    def magnetization(**x):
        return mr.play_pulse(dt=DT, **x)

    dwells = DT * torch.linspace(1, 3, SAMPLES, dtype=torch.float64, device=device)
    apart = {**given, "dt": dwells}
    for f, inputs in ((pair, given), (pair, apart), (magnetization, {**given, **more})):
        leaves = {k: v.clone().requires_grad_() for k, v in inputs.items()}
        out = f(**leaves)
        by = torch.randn(out.shape, dtype=out.dtype, generator=g).to(device)
        grads = torch.autograd.grad(out, list(leaves.values()), by)
        for (name, x), grad in zip(inputs.items(), grads, strict=True):
            way = torch.randn(x.shape, dtype=x.dtype, generator=g).to(device)
            way = 1e-6 * x.abs().max() * way
            up, down = (f(**{**inputs, name: x + d}) for d in (way, -way))
            want = ((up - down) * by).sum() / 2
            got = (grad.conj() * way).sum().real
            assert abs(got - want) < 1e-6 * (grad.norm() * way.norm()), name


@pytest.mark.parametrize("device", DEVICES)
def test_one_axis_and_a_dwell_per_sample(device):
    given = case(device)
    b1, gradient = given["b1"][0], given["gradient"][:, 0]
    z = given["positions"][:, 0]
    a, b = mr.spinors(b1, DT, gradient=gradient, positions=z)
    # VERSE on resonance: slower and weaker by the same factor, the same turn.
    slow = torch.linspace(1, 3, SAMPLES, dtype=torch.float64, device=device)
    a2, b2 = mr.spinors(b1 / slow, DT * slow, gradient=gradient / slow, positions=z)
    assert (a - a2).abs().max() < 1e-12 and (b - b2).abs().max() < 1e-12
    # A sample of three dwells is three equal samples of one.
    times = 1 + torch.arange(SAMPLES, device=device) % 3
    more = {k: given[k] for k in ("positions", "off_resonance", "maps")}
    whole = mr.spinors(
        given["b1"], DT * times.double(), gradient=given["gradient"], **more
    )
    b1s, gradients = (
        given[k].repeat_interleave(times, dim)
        for k, dim in (("b1", 1), ("gradient", 0))
    )
    apart = mr.spinors(b1s, DT, gradient=gradients, **more)
    for x, y in zip(whole, apart, strict=True):
        assert (x - y).abs().max() < 1e-12
    alone = mr.spinors(b1, DT)
    with pytest.raises(ValueError, match="relaxation"):
        mr.play_pulse(b1, DT * slow, T2=50.0)
    assert alone[0].shape == (1,)
    with pytest.raises(ValueError, match="needs positions"):
        mr.spinors(b1, DT, gradient=gradient)
    with pytest.raises(ValueError, match="do not match"):
        mr.spinors(b1, DT, gradient=gradient, positions=z, off_resonance=z[:5])


@pytest.mark.parametrize("cols,places", [(2, 3), (4, 3), (3, 2), (3, 1)])
def test_bad_vector_width_cannot_reach_native_pulse(cols, places, monkeypatch):
    from mrlang import _pulse

    monkeypatch.setattr(
        _pulse, "_launch", lambda *a, **kw: pytest.fail("malformed pulse launched")
    )
    with pytest.raises(ValueError, match="gradient"):
        mr.spinors(
            torch.ones(7, dtype=torch.complex64),
            DT,
            gradient=torch.ones(7, cols),
            positions=torch.ones(5, places),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_side_stream_borrows_inputs_until_pulse_completion(monkeypatch):
    given = case("cuda", torch.float32)
    expected = mr.spinors(dt=DT, **given)
    producer = torch.cuda.current_stream()
    consumer = torch.cuda.Stream()
    consumer.wait_stream(producer)
    events = []
    original = torch.Tensor.record_stream

    def recorded(t, stream):
        events.append(stream)
        return original(t, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", recorded)
    with torch.cuda.stream(consumer):
        result = mr.spinors(dt=DT, **given)
    del given
    consumer.synchronize()
    assert consumer in events
    torch.testing.assert_close(result, expected)
