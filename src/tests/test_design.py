"""Gradient design (runtime/design): the nerve models and their gradients,
the reading of forbidden bands, and the sweep along a k-space path.

Where pypulseqpp or PyPulseq is installed the results are compared with
theirs; the other tests need neither."""

import cmath
import math

import mrlang as mr
import pytest
import torch

GAMMA = mr.design.GAMMA
DT = 10e-6
# PyPulseq's safe_example_hw(): made-up hardware, not a scanner's.
EXAMPLE = mr.design.SafeModel(
    x=(0.4, 0.1, 0.5, 0.2, 0.03, 3.0, 30.0, 0.35),
    y=(0.55, 0.15, 0.3, 1.5, 2.5, 0.15, 15.0, 0.31),
    z=(0.42, 0.4, 0.18, 2.0, 0.12, 1.0, 25.0, 0.25),
)
CHRONAXIE = mr.design.ChronaxieModel(360e-6, (20.0, 25.0, 30.0), (1.0, 0.9, 0.8))
BANDS = [mr.design.Band(540.0, 640.0), mr.design.Band(1030.0, 1250.0)]


def tones(n=400, amplitude=0.02, dtype=torch.float64):
    t = torch.arange(n, dtype=dtype) * DT
    waves = [
        torch.sin(2 * math.pi * 900 * t),
        torch.cos(2 * math.pi * 700 * t) - 1.0,
        torch.sin(2 * math.pi * 400 * t + 1.0),
    ]
    return amplitude * torch.stack(waves, -1)


def spiral(interleaves=16, fov=0.22, matrix=220, points=20000):
    kmax = matrix / fov / 2
    r = torch.linspace(0, kmax, points, dtype=torch.float64)
    angle = 2 * math.pi * (matrix / 2 / interleaves) * r / kmax
    return torch.stack([r * torch.cos(angle), r * torch.sin(angle)], -1)


def to_segment(p, a, b):
    """Distance of each point p to the segment from a to b."""
    along = ((p - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1)
    return (p - a - along.clamp(0, 1)[:, None] * (b - a)).norm(dim=-1)


def safe_reference(g, model):
    """SAFE as its paper states it, one sample at a time."""
    out = torch.zeros_like(g)
    for axis, (a1, a2, a3, t1, t2, t3, limit, scale) in enumerate(model):
        alpha = [DT * 1e3 / (tau + DT * 1e3) for tau in (t1, t2, t3)]
        s = [0.0, 0.0, 0.0]
        previous = 0.0
        for i, now in enumerate(g[:, axis].tolist()):
            slew = (now - previous) / DT
            previous = now
            s[0] = alpha[0] * slew + (1 - alpha[0]) * s[0]
            s[1] = alpha[1] * abs(slew) + (1 - alpha[1]) * s[1]
            s[2] = alpha[2] * slew + (1 - alpha[2]) * s[2]
            out[i, axis] = (a1 * abs(s[0]) + a2 * s[1] + a3 * abs(s[2])) / limit * scale
    return out


def test_safe_is_the_three_filters():
    g = tones()
    assert torch.allclose(
        mr.design.pns(g, EXAMPLE, DT), safe_reference(g, EXAMPLE), rtol=1e-12
    )


def test_safe_agrees_with_pypulseq():
    safe = pytest.importorskip("pypulseq.utils.safe_pns_prediction")
    g = tones()
    theirs, _ = safe.safe_gwf_to_pns(
        g.numpy(),
        torch.zeros(len(g)).numpy(),
        DT,
        safe.safe_example_hw(),
        do_padding=False,
    )
    # Theirs differentiates between samples and so starts one sample later,
    # in percent.
    ours = mr.design.pns(g - g[0], EXAMPLE, DT)[1:] * 100
    assert torch.allclose(ours, torch.as_tensor(theirs), rtol=1e-9, atol=1e-9)


def test_chronaxie_is_the_convolution_with_its_kernel():
    g = tones(1200)
    c = CHRONAXIE.chronaxie
    m = torch.arange(len(g) + 1, dtype=torch.float64) * DT
    kernel = c / (c + m[:-1]) - c / (c + m[1:])  # the kernel over each raster interval
    s = mr.design.slew(g, DT)
    full = torch.nn.functional.conv1d(
        s.T[:, None], kernel.flip(0)[None, None], padding=len(g) - 1
    )[:, 0, : len(g)].T
    expected = (
        full.abs() * torch.tensor(CHRONAXIE.alpha) / torch.tensor(CHRONAXIE.rheobase)
    )
    found = mr.design.pns(g, CHRONAXIE, DT)
    assert float((found - expected).abs().max() / expected.abs().max()) < 1e-4


def test_constant_slew_reaches_the_rheobase_law():
    # A ramp of slew S lasting tau responds S alpha tau / (rheobase (c + tau)).
    model = mr.design.ChronaxieModel(360e-6, 20.0)
    n, s = 100, 80.0
    g = torch.zeros(n, 3, dtype=torch.float64)
    g[:, 0] = s * DT * torch.arange(1, n + 1)
    tau = n * DT
    found = mr.design.pns(g, model, DT)[-1, 0]
    assert float(found) == pytest.approx(s * tau / (20.0 * (360e-6 + tau)), rel=1e-4)


@pytest.mark.parametrize("model", [EXAMPLE, CHRONAXIE], ids=["safe", "chronaxie"])
def test_gradient_of_the_nerve_response(model):
    g = tones(160).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: mr.design.pns(x, model, DT), (g,), eps=1e-7, atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("model", [EXAMPLE, CHRONAXIE], ids=["safe", "chronaxie"])
def test_batches_and_single_precision(model):
    g = torch.stack([tones(), 0.5 * tones().flip(0), tones().roll(1, -1)]).reshape(
        3, 1, -1, 3
    )
    together = mr.design.pns(g, model, DT)
    assert together.shape == g.shape
    for i in range(3):
        assert torch.equal(together[i, 0], mr.design.pns(g[i, 0], model, DT))
    single = mr.design.pns(g.float(), model, DT)
    assert single.dtype == torch.float32
    assert torch.allclose(single.double(), together, rtol=1e-4, atol=1e-6)


def test_lowering_a_peak_through_its_gradient():
    # What the gradient is for: a step against it lowers the peak response.
    g = tones().requires_grad_()
    peak = mr.design.pns(g, EXAMPLE, DT).norm(dim=-1).max()
    (direction,) = torch.autograd.grad(peak, g)
    lowered = mr.design.pns(g - 1e-9 * direction / direction.norm(), EXAMPLE, DT)
    assert float(lowered.detach().norm(dim=-1).max()) < float(peak.detach())


def test_what_is_not_a_model_or_a_waveform():
    with pytest.raises(TypeError, match="nerve model"):
        mr.design.pns(tones(), object(), DT)
    with pytest.raises(ValueError, match="must be 1"):
        mr.design.pns(tones(), mr.design.SafeModel(*[(1.0,) * 8] * 3), DT)
    with pytest.raises(ValueError, match="samples, 3"):
        mr.design.pns(torch.zeros(10, 2), EXAMPLE, DT)


def test_moments_and_slew():
    # A trapezoid of 10 mT/m: 1 ms ramps, 2 ms plateau.
    ramp = torch.linspace(0, 1, 101, dtype=torch.float64)[:-1] + 0.005
    lobe = 10e-3 * torch.cat([ramp, torch.ones(200, dtype=torch.float64), ramp.flip(0)])
    g = torch.zeros(len(lobe), 3, dtype=torch.float64)
    g[:, 0] = lobe
    m = mr.design.moments(g, DT)
    area, duration = 10e-3 * 3e-3, 4e-3
    assert m.shape == (3, 3)
    assert float(m[0, 0]) == pytest.approx(area, rel=1e-9)
    assert float(m[1, 0]) == pytest.approx(
        area * duration / 2, rel=1e-9
    )  # symmetric lobe
    assert float(m[:, 1:].abs().max()) == 0.0
    s = mr.design.slew(g, DT)
    assert float(s[1:100, 0].mean()) == pytest.approx(10.0, rel=1e-9)
    bipolar = torch.cat([g, -g])
    assert float(mr.design.moments(bipolar, DT)[0].abs().max()) < 1e-18


def test_event_moments_give_the_stejskal_tanner_b_value():
    # Two lobes of G lasting delta, their starts Delta apart, the second
    # reversed: b = (2 pi gamma G delta)^2 (Delta - delta / 3).
    amplitude, delta, apart = 30e-3, 5e-3, 12e-3
    lobe = torch.full((round(delta / DT),), amplitude, dtype=torch.float64)
    gap = torch.zeros(round((apart - delta) / DT), dtype=torch.float64)
    g = torch.zeros(2 * len(lobe) + len(gap), 3, dtype=torch.float64)
    g[:, 2] = torch.cat([lobe, gap, -lobe])
    event = mr.design.event_moments(g, DT)
    q = 2 * math.pi * GAMMA * amplitude * delta
    assert event.duration == pytest.approx(apart + delta)
    assert event.moments.shape == (2, 3) and event.b_integral.shape == (3, 3)
    assert float(event.moments[0].abs().max()) < 1e-9 * q  # refocused
    assert float(event.moments[1, 2]) == pytest.approx(-q * apart, rel=1e-9)  # flow
    assert float(event.b_integral.trace()) == pytest.approx(
        q**2 * (apart - delta / 3), rel=1e-9
    )
    assert float(event.b_integral[2, 2]) == float(event.b_integral.trace())
    assert float(event.k_integral[2]) == pytest.approx(q * apart, rel=1e-9)
    g = g.requires_grad_()
    mr.design.event_moments(g, DT).b_integral.trace().backward()
    assert float(g.grad[:, 2].abs().max()) > 0.0


def tone(frequency, amplitude=10e-3, seconds=0.1):
    t = (torch.arange(round(seconds / DT), dtype=torch.float64) + 0.5) * DT
    g = torch.zeros(len(t), 3, dtype=torch.float64)
    g[:, 1] = amplitude * torch.sin(2 * math.pi * frequency * t)
    return g


def test_a_tone_in_a_band_reads_its_amplitude():
    g = tone(600.0)
    reading = mr.design.read_bands(g, DT, BANDS)
    assert reading.windows == 9
    assert reading.failing.tolist() == [9, 0]  # above the 8 mT/m floor in every window
    assert float(reading.peak[0, 1]) == pytest.approx(10e-3, rel=2e-2)
    assert float(reading.frequency[0, 1]) == pytest.approx(600.0, abs=1 / (3 * 20e-3))
    assert float(reading.peak[0, 0]) == 0.0
    assert mr.design.read_bands(0.5 * g, DT, BANDS).failing.tolist() == [0, 0]


def test_a_band_with_a_tolerance_needs_the_gradient_too():
    g = tone(600.0, amplitude=7e-3)  # under the floor, over the line of 6 mT/m
    assert mr.design.read_bands(g, DT, [mr.design.Band(540, 640)]).failing.tolist() == [
        0
    ]
    assert mr.design.read_bands(
        g, DT, [mr.design.Band(540, 640, 5e-3)]
    ).failing.tolist() == [9]
    assert mr.design.read_bands(
        g, DT, [mr.design.Band(540, 640, 9e-3)]
    ).failing.tolist() == [0]


def test_a_line_beside_a_band_is_leakage():
    # 30 Hz under the band: the 20 ms window smears it into the band, the
    # longer reading finds it outside.
    g = tone(510.0, amplitude=30e-3, seconds=0.3)
    band = [mr.design.Band(540.0, 640.0)]
    assert mr.design.read_bands(g, DT, band, reread=1).failing[0] > 0
    assert mr.design.read_bands(g, DT, band).failing[0] == 0


def test_the_spectrum_is_what_the_bands_are_read_from():
    g = tones(9000, amplitude=5e-3) + tone(600.0, seconds=0.09)
    reading = mr.design.read_bands(g, DT, BANDS)
    frequency, amplitude = mr.design.spectrum(g, DT)
    assert amplitude.shape == (reading.windows, len(frequency), 3)
    for b, band in enumerate(BANDS):
        inside = (frequency >= band.f_min - 1e-9) & (frequency <= band.f_max + 1e-9)
        assert torch.allclose(
            amplitude[:, inside].amax(dim=(0, 1)), reading.peak[b], rtol=1e-9
        )
    # and it can be differentiated
    g = g.requires_grad_()
    mr.design.spectrum(g, DT)[1][:, inside].max().backward()
    assert float(g.grad.abs().max()) > 0.0


@pytest.mark.parametrize("slew, samples", [(100.0, 1020), (150.0, 835), (200.0, 754)])
def test_the_sweep_holds_the_limits_and_traces_the_path(slew, samples):
    k = spiral()
    g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=slew, dt=DT)
    assert g.shape == (samples, 3) and g.dtype == torch.float64
    assert float(g.norm(dim=-1).max()) <= 40e-3 * (1 + 1e-9)
    assert float(mr.design.slew(g, DT).norm(dim=-1).max()) <= slew
    assert float(g[:, 2].abs().max()) == 0.0
    # The waveform's integral is the path: every point of it lies on the
    # curve through the samples, within 3 % of a pixel.  (What is left is the
    # area of the ramp from rest, which shifts the whole readout.)
    traced = torch.cumsum(g[:, :2], 0) * GAMMA * DT
    nearest = torch.cdist(traced, k).argmin(dim=1).clamp(1, len(k) - 2)
    distance = torch.minimum(
        to_segment(traced, k[nearest - 1], k[nearest]),
        to_segment(traced, k[nearest], k[nearest + 1]),
    )
    pixel = 1 / 0.22
    assert float(distance.max()) < 0.03 * pixel
    assert float((traced[-1] - k[-1]).norm()) < 0.03 * pixel


@pytest.mark.parametrize("slew, samples", [(100.0, 1034), (150.0, 1002), (200.0, 1031)])
def test_the_sweep_holds_a_nerve_model(slew, samples):
    k = spiral()
    free = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=slew, dt=DT)
    g, sweeps = mr.design.traj_to_grad(
        k, max_grad=40e-3, max_slew=slew, dt=DT, pns_model=EXAMPLE, return_sweeps=True
    )
    assert len(g) == samples and 1 < sweeps <= 8

    def peak(waveform):
        # The worst of the three ways the readout axes can lie on the scanner's.
        return max(
            float(
                mr.design.pns(waveform.roll(shift, -1), EXAMPLE, DT).norm(dim=-1).max()
            )
            for shift in range(3)
        )

    assert peak(free) > 0.9
    assert peak(g) <= 0.9 * 1.01


def test_the_sweep_leaves_forbidden_bands():
    k = spiral()
    free = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=100.0, dt=DT)
    g = mr.design.traj_to_grad(
        k, max_grad=40e-3, max_slew=100.0, dt=DT, forbidden_bands=BANDS
    )
    assert int(mr.design.read_bands(free, DT, BANDS).failing.sum()) > 0
    assert int(mr.design.read_bands(g, DT, BANDS).failing.sum()) == 0
    assert len(g) > len(free)


def test_a_path_in_three_dimensions_and_single_precision():
    t = torch.linspace(0, 1, 4000)
    k = 400.0 * torch.stack(
        [t * torch.cos(40 * t), t * torch.sin(40 * t), 0.5 * t * torch.cos(9 * t)], -1
    )
    g = mr.design.traj_to_grad(k, max_grad=30e-3, max_slew=120.0, dt=DT)
    assert g.dtype == torch.float32 and g.shape[1] == 3
    assert float(g.norm(dim=-1).max()) <= 30e-3 * (1 + 1e-6)
    end = torch.cumsum(g.double(), 0)[-1] * GAMMA * DT
    assert float((end - k[-1].double()).norm()) < 1.0


def test_what_is_not_a_path():
    with pytest.raises(ValueError, match="points, 2"):
        mr.design.traj_to_grad(torch.zeros(10), max_grad=1.0, max_slew=1.0)
    with pytest.raises(ValueError, match="coincide"):
        mr.design.traj_to_grad(torch.zeros(10, 2), max_grad=1.0, max_slew=1.0)
    with pytest.raises(ValueError, match="positive"):
        mr.design.traj_to_grad(spiral(points=100), max_grad=0.0, max_slew=1.0)


PYPULSEQPP_CASES = [
    ({}, []),
    ({"pns_model": EXAMPLE}, []),
    ({"pns_model": CHRONAXIE, "pns_limit": 0.8}, []),
    ({}, BANDS),
    ({"pns_model": EXAMPLE}, [mr.design.Band(540.0, 640.0, 5e-3), BANDS[1]]),
]


@pytest.mark.parametrize("extra, bands", PYPULSEQPP_CASES)
@pytest.mark.parametrize("interleaves", [16, 4])
def test_the_sweep_is_pypulseqpp_sample_for_sample(extra, bands, interleaves):
    pp = pytest.importorskip("pypulseqpp")
    k = spiral(interleaves, matrix=220 if interleaves == 16 else 110)
    theirs = {}
    model = extra.get("pns_model")
    if isinstance(model, mr.design.ChronaxieModel):
        theirs["pns_model"] = pp.safety.ChronaxieModel(*model)
    elif model is not None:
        from types import SimpleNamespace

        fields = ("a1", "a2", "a3", "tau1", "tau2", "tau3", "stim_limit", "g_scale")
        theirs["pns_model"] = SimpleNamespace(
            **{
                axis: SimpleNamespace(**dict(zip(fields, values, strict=True)))
                for axis, values in zip("xyz", model, strict=True)
            }
        )
    if model is not None:
        theirs["pns_limit"] = (
            extra.get("pns_limit", 0.9) / 0.9
        )  # times MAX_PNS_DERATE there
    if bands:
        theirs["forbidden_bands"] = [
            pp.safety.ForbiddenBand(None, b.f_min, b.f_max, b.tolerance * 1e3)
            for b in bands
        ]
    system = pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s",
        grad_raster_time=DT, gamma=GAMMA, **theirs,
    )  # fmt: skip
    expected = torch.as_tensor(pp.traj_to_grad(k.T.numpy(), system=system).g).T
    g = mr.design.traj_to_grad(
        k, max_grad=40e-3, max_slew=150.0, dt=DT, forbidden_bands=bands, **extra
    )
    assert g.shape[0] == expected.shape[0]
    if model is None and not bands:
        # pypulseqpp then calls MRArbGrad's own solver, not its copy of it.
        assert torch.allclose(
            g[:, :2] * GAMMA, expected, rtol=0, atol=2e-4 * 40e-3 * GAMMA
        )
    else:
        assert torch.allclose(g[:, :2] * GAMMA, expected, rtol=1e-12, atol=0)


def on_the_path(g, k):
    """How far the waveform's integral leaves the curve through the samples
    of a path that starts at the centre, and how far it ends from its end."""
    traced = torch.cumsum(g[:, :2].double(), 0) * GAMMA * DT
    nearest = torch.cdist(traced, k).argmin(dim=1).clamp(1, len(k) - 2)
    distance = torch.minimum(
        to_segment(traced, k[nearest - 1], k[nearest]),
        to_segment(traced, k[nearest], k[nearest + 1]),
    )
    return float(distance.max()), float((traced[-1] - k[-1]).norm())


def worst_nerve_response(g):
    return max(
        float(mr.design.pns(g.roll(shift, -1), EXAMPLE, DT).norm(dim=-1).max())
        for shift in range(3)
    )


def test_refining_shortens_a_spiral_under_a_nerve_model():
    k = spiral()
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=EXAMPLE)
    g = mr.design.traj_to_grad(k, **limits)
    refined = mr.design.refine(k, g, **limits, steps=300, return_info=True)
    shorter = refined.gradient
    assert refined.improved and refined.before == pytest.approx(len(g) * DT)
    assert refined.after == pytest.approx(len(shorter) * DT)
    # 10.31 ms from the rules; 9.8 ms after 300 steps, 9.7 after 1000.
    assert len(shorter) < 0.97 * len(g)
    assert shorter.dtype == g.dtype and shorter.shape[1] == 3
    # Every limit the rules held is still held ...
    assert float(shorter.norm(dim=-1).max()) <= 40e-3
    assert float(mr.design.slew(shorter, DT).norm(dim=-1).max()) <= 200.0
    assert worst_nerve_response(shorter) <= 0.9 * 1.01
    # ... the waveform ends at rest, and it plays the same path to its end.
    assert float(shorter[-1].abs().max()) == 0.0
    away, short_of_end = on_the_path(shorter, k)
    pixel = 1 / 0.22
    assert away < 0.03 * pixel and short_of_end < 1e-6 * pixel


def test_refining_keeps_a_waveform_out_of_forbidden_bands():
    k = spiral()
    limits = dict(
        max_grad=40e-3, max_slew=150.0, dt=DT, pns_model=EXAMPLE, forbidden_bands=BANDS
    )
    g = mr.design.traj_to_grad(k, **limits)
    shorter = mr.design.refine(k, g, **limits, steps=300)
    # 12.63 ms from the rules; 10.4 ms after 300 steps, 10.1 after 1000.
    assert len(shorter) < 0.9 * len(g)
    assert int(mr.design.read_bands(shorter, DT, BANDS).failing.sum()) == 0
    assert float(mr.design.slew(shorter, DT).norm(dim=-1).max()) <= 150.0
    assert worst_nerve_response(shorter) <= 0.9 * 1.01
    assert on_the_path(shorter, k)[1] < 1e-6 / 0.22


def test_refining_never_returns_a_longer_or_failing_waveform():
    k = spiral()
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    g = mr.design.traj_to_grad(k, **limits)
    # Without a descent there is nothing shorter: the waveform comes back.
    same = mr.design.refine(k, g, **limits, steps=0, return_info=True)
    assert same.gradient is g and not same.improved and same.after == same.before
    # Under the plain limits the sweep is already time-optimal; whatever the
    # descent finds holds them and is no longer.
    tried = mr.design.refine(k, g, **limits, steps=50)
    assert len(tried) <= len(g)
    assert float(mr.design.slew(tried, DT).norm(dim=-1).max()) <= 200.0
    assert float(tried.norm(dim=-1).max()) <= 40e-3


def test_refining_with_unknowns_spread_evenly_and_in_single_precision():
    k = spiral().float()
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=EXAMPLE)
    g = mr.design.traj_to_grad(k, **limits)
    shorter = mr.design.refine(k, g, **limits, steps=300, points=3000)
    assert shorter.dtype == torch.float32 and len(shorter) < len(g)
    assert worst_nerve_response(shorter.double()) <= 0.9 * 1.01
    assert float(mr.design.slew(shorter, DT).norm(dim=-1).max()) <= 200.0


def test_the_curve_the_sweep_follows():
    from mrlang.design import _curve

    # A circle of radius 300, sampled evenly: the spline through it has unit
    # speed by arc length and bends by one over the radius.
    angle = torch.linspace(0, 1.5 * math.pi, 400, dtype=torch.float64)
    circle = 300.0 * torch.stack([angle.cos(), angle.sin(), 0 * angle], -1)
    length, *_ = _curve(circle, None)
    assert length == pytest.approx(300.0 * 1.5 * math.pi, rel=1e-5)
    at = torch.linspace(0.1, 0.9, 50, dtype=torch.float64) * length
    _, position, first, second = _curve(circle, at)
    assert torch.allclose(
        position.norm(dim=-1), torch.full((50,), 300.0, dtype=torch.float64), rtol=1e-8
    )
    assert torch.allclose(
        first.norm(dim=-1), torch.ones(50, dtype=torch.float64), rtol=1e-5
    )
    assert torch.allclose(
        second.norm(dim=-1),
        torch.full((50,), 1 / 300.0, dtype=torch.float64),
        rtol=1e-3,
    )


def test_what_cannot_be_refined():
    with pytest.raises(ValueError, match="points, 2 or 3"):
        mr.design.refine(torch.zeros(10), torch.zeros(5, 3), max_grad=1.0, max_slew=1.0)
    with pytest.raises(ValueError, match="at least four"):
        mr.design.refine(
            torch.zeros(3, 2), torch.zeros(5, 3), max_grad=1.0, max_slew=1.0
        )


def position_at(g, time, start):
    """Where a waveform that starts at `start` is at a time: the integral of
    its gradient, which is constant over a raster step."""
    from mrlang.design import _interp

    edges = torch.arange(len(g) + 1, dtype=torch.float64) * DT
    k = torch.cat([torch.zeros(1, 3, dtype=torch.float64), g.double().cumsum(0)])
    at = torch.tensor([time], dtype=torch.float64)
    return start + (_interp(k * GAMMA * DT, edges, at)[0])[: len(start)]


def test_the_dwell_is_on_the_adc_raster():
    assert mr.design.adc_dwell(250e3) == pytest.approx(4e-6, rel=1e-12)
    # 1 / 300 kHz is 3.33 us: 33 raster steps of 100 ns, or 3 of 1 us.
    assert mr.design.adc_dwell(300e3) == pytest.approx(3.3e-6, rel=1e-12)
    assert mr.design.adc_dwell(300e3, adc_raster=1e-6) == pytest.approx(3e-6, rel=1e-12)
    # A raster coarser than the dwell asked for sets it.
    assert mr.design.adc_dwell(2e6, adc_raster=1e-6) == pytest.approx(1e-6, rel=1e-12)
    with pytest.raises(ValueError, match="positive"):
        mr.design.adc_dwell(0.0)


def test_the_adc_window_covers_the_whole_path():
    k = spiral()
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=EXAMPLE)
    g = mr.design.refine(k, mr.design.traj_to_grad(k, **limits), **limits, steps=100)
    # 9.9 ms of waveform, 4 us between samples: 2473 samples last 9.892 ms,
    # so the waveform is played 0.02 % slower and the two end together.
    readout = mr.design.align_adc(k, g, bandwidth=250e3, dt=DT)
    window = readout.samples * readout.dwell
    assert readout.dwell == pytest.approx(4e-6) and readout.start == 0.0
    assert readout.samples == math.ceil(len(g) * DT / 4e-6 - 1e-9)
    assert readout.stretch == pytest.approx(window / (len(g) * DT))
    assert 1.0 <= readout.stretch < 1.0 + 4e-6 / (len(g) * DT)
    slower = readout.gradient
    assert slower.dtype == g.dtype and len(slower) == math.ceil(window / DT - 1e-9)
    # The ADC starts at the path's first sample and ends at its last ...
    pixel = 1 / 0.22
    assert float((position_at(slower, 0.0, k[0]) - k[0]).norm()) == 0.0
    assert float((position_at(slower, window, k[0]) - k[-1]).norm()) < 1e-6 * pixel
    # ... its samples lie along the path, half a dwell in from either end ...
    assert readout.k.shape == (readout.samples, 2) and readout.k.dtype == k.dtype
    assert float((readout.k[0] - position_at(slower, 2e-6, k[0])).norm()) < 1e-9
    assert (
        float((readout.k[-1] - position_at(slower, window - 2e-6, k[0])).norm()) < 1e-9
    )
    nearest = torch.cdist(readout.k, k).argmin(dim=1).clamp(1, len(k) - 2)
    away = torch.minimum(
        to_segment(readout.k, k[nearest - 1], k[nearest]),
        to_segment(readout.k, k[nearest], k[nearest + 1]),
    )
    assert float(away.max()) < 0.03 * pixel
    # ... and the slower waveform has the same area and holds the same limits.
    assert torch.allclose(slower.sum(0), g.sum(0), rtol=1e-12, atol=1e-15)
    assert float(slower.norm(dim=-1).max()) <= float(g.norm(dim=-1).max())
    peak = float(mr.design.slew(g, DT).norm(dim=-1).max())
    assert float(mr.design.slew(slower, DT).norm(dim=-1).max()) <= peak
    assert worst_nerve_response(slower) <= 0.9 * 1.01


def test_samples_too_far_apart_for_the_field_of_view_are_warned_of():
    import warnings

    k = spiral()
    g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=200.0, dt=DT)
    plain = mr.design.align_adc(k, g, bandwidth=250e3, dt=DT)
    # 40 mT/m for 4 us is 6.8 cycles/m; a field of view of 22 cm allows 4.5.
    assert plain.spacing == pytest.approx(
        float(torch.diff(plain.k, dim=0).norm(dim=-1).max())
    )
    assert plain.spacing > 1 / 0.22
    assert plain.spacing <= mr.design.GAMMA * 40e-3 * 4e-6 * (1 + 1e-9)
    with pytest.warns(UserWarning, match=r"1\.\d\d times 1 / fov apart") as caught:
        warned = mr.design.align_adc(k, g, bandwidth=250e3, dt=DT, fov=0.22)
    # The remedy it names: 1 / (fov gamma dwell).
    assert "26.7 mT/m" in str(caught[0].message)
    # Only a warning: the readout is the same.
    assert torch.equal(warned.gradient, plain.gradient)
    assert torch.equal(warned.k, plain.k)
    assert warned[1:4] == plain[1:4] and warned.spacing == plain.spacing
    # Samples twice as often are close enough, and so is a waveform designed
    # under the gradient the warning names.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fine = mr.design.align_adc(k, g, bandwidth=500e3, dt=DT, fov=0.22)
        assert fine.spacing <= 1 / 0.22
        slow = mr.design.traj_to_grad(k, max_grad=26.6e-3, max_slew=200.0, dt=DT)
        assert (
            mr.design.align_adc(k, slow, bandwidth=250e3, dt=DT, fov=0.22).spacing
            < 1 / 0.22
        )
        # A field of view per axis: a short one along y alone is no reason
        # to warn where the samples there lie close enough ...
        mr.design.align_adc(k, g, bandwidth=500e3, dt=DT, fov=(0.22, 0.25))
    # ... and a long one is.
    with pytest.warns(UserWarning, match="aliases along its path"):
        mr.design.align_adc(k, g, bandwidth=500e3, dt=DT, fov=(0.22, 0.6))
    with pytest.raises(ValueError, match="field of view is positive"):
        mr.design.align_adc(k, g, bandwidth=250e3, dt=DT, fov=0.0)
    with pytest.raises(ValueError, match="field of view is positive"):
        mr.design.align_adc(k, g, bandwidth=250e3, dt=DT, fov=(0.2, 0.2, 0.2))


def test_the_adc_waits_for_its_dead_time_on_its_own_raster():
    k = spiral()
    g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=150.0, dt=DT)
    # 10.05 us is not on the ADC's raster of 100 ns: the ADC starts at
    # 10.1 us, which is not on the gradient's raster of 10 us, and the
    # waveform rests until then.
    readout = mr.design.align_adc(k, g, bandwidth=250e3, dt=DT, dead_time=10.05e-6)
    assert readout.start == pytest.approx(10.1e-6, rel=1e-12)
    slower = readout.gradient
    assert float(slower[0].abs().max()) == 0.0
    # At the ADC's start the waveform has moved what it moves in 1 % of a
    # raster step from rest: less than a thousandth of a pixel.
    moved = float((position_at(slower, readout.start, k[0]) - k[0]).norm())
    assert moved < 1e-3 / 0.22
    end = readout.start + readout.samples * readout.dwell
    whole = k[0] + g[:, :2].sum(0) * GAMMA * DT
    assert float((position_at(slower, end, k[0]) - whole).norm()) < 1e-9
    assert float(mr.design.slew(slower, DT).norm(dim=-1).max()) <= 150.0


def test_a_given_number_of_samples_sets_the_stretch():
    k = spiral()
    g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=150.0, dt=DT)
    # 8.35 ms of waveform; 4096 samples of 3.3 us last 13.5 ms.
    readout = mr.design.align_adc(k, g, bandwidth=300e3, samples=4096, dt=DT)
    assert readout.samples == 4096 and readout.dwell == pytest.approx(3.3e-6)
    assert readout.stretch == pytest.approx(4096 * 3.3e-6 / (len(g) * DT))
    slower = readout.gradient
    assert len(slower) == math.ceil(4096 * 3.3e-6 / DT - 1e-9)
    assert torch.allclose(slower.sum(0), g.sum(0), rtol=1e-12, atol=1e-15)
    # Slower by 1.62: the amplitude and the slew fall by that.  (The slew of a
    # smooth waveform would fall by its square; the steps of a waveform that
    # is constant over a raster step stay steps.)
    assert float(slower.norm(dim=-1).max()) <= float(g.norm(dim=-1).max()) / 1.618
    peak = float(mr.design.slew(g, DT).norm(dim=-1).max())
    assert float(mr.design.slew(slower, DT).norm(dim=-1).max()) <= peak / 1.618
    # Too few samples cannot cover the section without breaking a limit.
    with pytest.raises(ValueError, match="at least 2088 samples"):
        mr.design.align_adc(k, g, bandwidth=250e3, samples=2048, dt=DT)
    # Where the number is chosen here it is a multiple of the divisor.
    assert mr.design.align_adc(k, g, bandwidth=250e3, divisor=64).samples == 2112


def test_the_adc_window_covers_a_section_of_the_path():
    k = spiral()
    g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=150.0, dt=DT)
    first, last = 4000, 18000
    readout = mr.design.align_adc(k, g, bandwidth=250e3, dt=DT, section=(first, last))
    steps = readout.start / 100e-9
    assert steps == pytest.approx(round(steps), abs=1e-6) and readout.start > 0
    slower = readout.gradient
    end = readout.start + readout.samples * readout.dwell
    pixel = 1 / 0.22
    # The waveform traces the path within 3 % of a pixel; so do the two ends.
    assert (
        float((position_at(slower, readout.start, k[0]) - k[first]).norm())
        < 0.03 * pixel
    )
    assert float((position_at(slower, end, k[0]) - k[last]).norm()) < 0.03 * pixel
    assert end < len(slower) * DT
    assert (
        mr.design.align_adc(k, g, bandwidth=250e3, section=(first, -1)).samples
        > readout.samples
    )
    with pytest.raises(ValueError, match="earlier sample"):
        mr.design.align_adc(k, g, bandwidth=250e3, section=(last, first))


def test_what_has_no_adc_window():
    k = spiral()
    with pytest.raises(ValueError, match="points, 2 or 3"):
        mr.design.align_adc(k[:, 0], torch.zeros(5, 3), bandwidth=250e3)
    with pytest.raises(ValueError, match="does not move"):
        mr.design.align_adc(k, torch.zeros(5, 3), bandwidth=250e3)
    with pytest.raises(ValueError, match="at least 1"):
        mr.design.align_adc(k, torch.ones(5, 3), bandwidth=250e3, samples=0)


def on_axis(g, axis=0):
    """A lobe as a waveform, on one axis."""
    w = torch.zeros(len(g), 3, dtype=g.dtype)
    w[:, axis] = g
    return w


def steps_of(g, start=0.0, end=0.0):
    """The slew of every step of a lobe, the ones from and to rest included."""
    edges = torch.cat([torch.tensor([start]), g.double(), torch.tensor([end])])
    return torch.diff(edges) / DT


@pytest.mark.parametrize("area", [2e-6, 1e-5, 4e-5])
def test_the_shortest_lobe_of_an_area_is_the_triangle_or_the_trapezoid(area):
    gmax, smax = 40e-3, 150.0
    g = mr.design.lobe((area,), max_grad=gmax, max_slew=smax, dt=DT)
    # A triangle while it stays under the gradient limit, then a trapezoid.
    if area <= gmax**2 / smax:
        shortest = 2 * math.sqrt(area / smax)
    else:
        shortest = area / gmax + gmax / smax
    assert abs(len(g) * DT - shortest) <= 1.5 * DT
    assert g.dtype == torch.float64 and g.ndim == 1
    assert float(g.sum()) * DT == pytest.approx(area, rel=1e-12)
    assert float(g.abs().max()) <= gmax and float(steps_of(g).abs().max()) <= smax


@pytest.mark.parametrize(
    "wanted, samples",
    [
        ((1e-5, 0.0), 107),  # flow compensated
        ((1e-5, 0.0, 0.0), 180),  # and acceleration compensated
        ((0.0, 11.74e-9), 138),  # velocity encoding, 100 cm/s
        ((0.0, 11.74e-9, 0.0), 265),
        ((1e-5, None, 0.0), 82),  # the first moment left free
    ],
)
def test_a_lobe_has_its_moments_exactly(wanted, samples):
    g = mr.design.lobe(wanted, max_grad=40e-3, max_slew=150.0, dt=DT)
    assert len(g) == samples
    found = mr.design.moments(on_axis(g), DT)[:, 0]
    # Each moment to rounding, against the size of what is summed.
    time = (torch.arange(len(g), dtype=torch.float64) + 0.5) * DT
    for order, value in enumerate(wanted):
        if value is not None:
            size = float((g.abs() * time**order).sum()) * DT
            assert abs(float(found[order]) - value) <= 1e-12 * size
    assert float(g.abs().max()) <= 40e-3
    assert float(steps_of(g).abs().max()) <= 150.0


def test_velocity_encoding_is_no_longer_than_two_trapezoids():
    gmax, smax, m1 = 40e-3, 150.0, 11.74e-9
    g = mr.design.lobe((0.0, m1), max_grad=gmax, max_slew=smax, dt=DT)
    # Two opposite trapezoids back to back: area A each, a lobe's length L
    # apart, M1 = A L, with A = gmax (ramp + flat) and L = 2 ramp + flat.
    ramp = gmax / smax
    flat = (-3 * ramp + math.sqrt(ramp**2 + 4 * m1 / gmax)) / 2
    assert len(g) * DT <= 2 * (2 * ramp + flat) + DT


def test_moments_counted_from_the_end_of_a_lobe():
    wanted = (1e-5, 0.0)
    g = mr.design.lobe(wanted, max_grad=40e-3, max_slew=150.0, dt=DT, origin="end")
    time = (torch.arange(len(g), dtype=torch.float64) + 0.5 - len(g)) * DT
    assert float(g.sum()) * DT == pytest.approx(1e-5, rel=1e-12)
    assert (
        abs(float((g * time).sum()) * DT)
        < 1e-12 * float((g.abs() * time.abs()).sum()) * DT
    )
    # It is the lobe counted from the start, played backwards.
    forward = mr.design.lobe(wanted, max_grad=40e-3, max_slew=150.0, dt=DT)
    assert len(g) == len(forward)
    with pytest.raises(ValueError, match='"start" or its "end"'):
        mr.design.lobe(wanted, max_grad=40e-3, max_slew=150.0, origin="middle")


def test_a_lobe_between_two_amplitudes():
    # From the end of a readout at 25 mT/m to rest, undoing its area.
    g = mr.design.lobe((-8e-6,), max_grad=40e-3, max_slew=150.0, dt=DT, start=25e-3)
    assert float(g.sum()) * DT == pytest.approx(-8e-6, rel=1e-12)
    assert float(steps_of(g, start=25e-3).abs().max()) <= 150.0
    assert float(g.abs().max()) <= 40e-3
    # Only a ramp where no moment is asked: 25 mT/m at 150 T/m/s is 0.167 ms.
    ramp = mr.design.lobe((), max_grad=40e-3, max_slew=150.0, dt=DT, start=25e-3)
    assert len(ramp) == 16
    assert float(steps_of(ramp, start=25e-3).abs().max()) <= 150.0
    # And nothing where nothing is asked.
    assert len(mr.design.lobe((None, None), max_grad=40e-3, max_slew=150.0)) == 0
    assert len(mr.design.lobe((0.0,), max_grad=40e-3, max_slew=150.0)) == 0


@pytest.mark.parametrize("model", [EXAMPLE, CHRONAXIE], ids=["safe", "chronaxie"])
def test_a_lobe_under_a_nerve_model(model):
    wanted, limits = (1e-5, 0.0, 0.0), dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    free = mr.design.lobe(wanted, **limits)
    held = mr.design.lobe(wanted, **limits, pns_model=model)

    def peak(g, axes=(0, 1, 2)):
        return max(
            float(mr.design.pns(on_axis(g, axis), model, DT)[:, axis].max())
            for axis in axes
        )

    assert peak(free) > 0.9 * 1.01
    assert peak(held) <= 0.9 * 1.01 and len(held) > len(free)
    found = mr.design.moments(on_axis(held), DT)[:, 0]
    assert float(found[0]) == pytest.approx(1e-5, rel=1e-12)
    assert abs(float(found[1])) < 1e-20 and abs(float(found[2])) < 1e-23
    assert float(steps_of(held).abs().max()) <= 200.0
    # Played on one known axis it only has to pass there.
    for axis in range(3):
        on_one = mr.design.lobe(wanted, **limits, pns_model=model, axis=axis)
        assert peak(on_one, [axis]) <= 0.9 * 1.01 and len(on_one) <= len(held)


@pytest.mark.parametrize("model", [EXAMPLE, CHRONAXIE], ids=["safe", "chronaxie"])
def test_a_nerve_model_held_by_cuts_or_by_the_slew(model):
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=model)

    def peak(g):
        return max(
            float(mr.design.pns(on_axis(g, axis), model, DT)[:, axis].max())
            for axis in range(3)
        )

    for wanted in [(1e-5,), (1e-5, 0.0), (0.0, 11.74e-9)]:
        cut = mr.design.lobe(wanted, **limits)
        slowed = mr.design.lobe(wanted, pns_hold="slew", **limits)
        # Cuts hold the model itself: under the limit with nothing to spare,
        # and shorter than slowing the lobe down where it is over.
        assert 0.89 < peak(cut) <= 0.9
        assert peak(slowed) <= 0.9 * 1.01
        assert len(cut) < 0.95 * len(slowed)
        found = mr.design.moments(on_axis(cut), DT)[:, 0]
        for order, moment in enumerate(wanted):
            size = (
                float((cut.abs() * (torch.arange(len(cut)) * DT) ** order).sum()) * DT
            )
            assert abs(float(found[order]) - moment) < 1e-12 * size
        assert float(cut.abs().max()) <= 40e-3
        assert float(steps_of(cut).abs().max()) <= 200.0
    with pytest.raises(ValueError, match='"cuts" or by "slew"'):
        mr.design.lobe((1e-5,), pns_hold="rule", **limits)


@pytest.mark.parametrize("wanted", [(1e-5,), (1e-5, 0.0)])
def test_a_lobe_under_the_chronaxie_model_is_the_shortest_there_is(wanted):
    # Under the chronaxie model the response is the magnitude of a linear
    # filter of the slew, so whether a lobe of a given length exists is a
    # linear program, which SciPy's HiGHS decides exactly.
    numpy = pytest.importorskip("numpy")
    optimize = pytest.importorskip("scipy.optimize")
    chronaxie, rheobase, alpha = CHRONAXIE
    g = mr.design.lobe(
        wanted, max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=CHRONAXIE
    )

    def exists(n):
        nodes = numpy.exp(-11.0 + 0.6 * numpy.arange(24)) / chronaxie
        weight = chronaxie * 0.6 * nodes * numpy.exp(-nodes * chronaxie)
        weight = weight * (1.0 - numpy.exp(-nodes * DT))
        lag = numpy.arange(n)[:, None]
        kernel = (weight * numpy.exp(-nodes * DT) ** lag).sum(1)
        filtered = numpy.zeros((n, n))
        for i in range(n):
            filtered[i, : i + 1] = kernel[i::-1]
        slew = (numpy.eye(n) - numpy.eye(n, k=-1)) / DT
        rows = [filtered @ slew * (alpha[axis] / rheobase[axis]) for axis in range(3)]
        steps = numpy.eye(n + 1, n) - numpy.eye(n + 1, n, -1)
        response = numpy.vstack(rows)
        upper = numpy.vstack([steps, -steps, response, -response])
        bound = [200.0 * DT] * (2 * n + 2) + [0.9] * (6 * n)
        t = (numpy.arange(n) + 0.5) * DT
        equal = numpy.array([t**k * DT for k in range(len(wanted))])
        scale = numpy.abs(equal).max(axis=1)
        found = optimize.linprog(
            numpy.zeros(n),
            A_ub=upper,
            b_ub=bound,
            A_eq=equal / scale[:, None],
            b_eq=numpy.array(wanted) / scale,
            bounds=[(-40e-3, 40e-3)] * n,
            method="highs",
        )
        return found.status == 0

    # Ours passes the model as the program writes it, and two raster steps
    # under it no lobe exists (measured: equal to the shortest, or one over).
    assert exists(len(g)) and not exists(len(g) - 2)


# Lobes with moments over parts of them: the moments of the whole, the parts
# as (start, end, moments, time zero) and where time is counted from.
PARTED = {
    "an area in the first ms, none in all": ((0.0,), [(0.0, 1e-3, (1e-5,))], "start"),
    "velocity encoded in 1.5 ms, then a spoiler": (
        (3e-5,),
        [(0.0, 1.5e-3, (0.0, 11.74e-9))],
        "start",
    ),
    "flow compensated at two echoes": (
        (None,),
        [(0.0, 1e-3, (5e-6, 0.0), 1e-3), (0.0, 2.5e-3, (1e-5, 0.0), 2.5e-3)],
        "start",
    ),
    "the last ms rewinds, all is flow compensated": (
        (0.0, 0.0),
        [(-1e-3, 0.0, (-1e-5,))],
        "end",
    ),
    "a first moment about the middle of a part": (
        (1e-5,),
        [(0.0, 0.8e-3, (None, 2e-9), 0.4e-3)],
        "start",
    ),
}


@pytest.mark.parametrize("name", PARTED)
def test_moments_over_parts_of_a_lobe(name):
    whole, parts, origin = PARTED[name]
    parts = [mr.design.Part(*part) for part in parts]
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    g = mr.design.lobe(whole, parts=parts, origin=origin, **limits)
    n = len(g)

    def equalities(count):
        """Rows and values of every moment asked of a lobe of `count` samples."""
        at = (torch.arange(count, dtype=torch.float64) + 0.5) * DT
        at = at - (count * DT if origin == "end" else 0.0)
        rows, values = [], []
        for order, moment in enumerate(whole):
            if moment is not None:
                rows.append(at**order * DT)
                values.append(moment)
        for part in parts:
            first = round(part.start / DT) + (count if origin == "end" else 0)
            last = round(part.end / DT) + (count if origin == "end" else 0)
            if first < 0 or last > count:
                return None
            for order, moment in enumerate(part.moments):
                if moment is not None:
                    row = torch.zeros(count, dtype=torch.float64)
                    row[first:last] = (at[first:last] - part.zero) ** order * DT
                    rows.append(row)
                    values.append(moment)
        return torch.stack(rows), torch.tensor(values, dtype=torch.float64)

    # Every moment, of the whole and of each part, to rounding.
    rows, values = equalities(n)
    sizes = rows.abs() @ g.abs()
    assert bool(((rows @ g - values).abs() < 1e-11 * sizes).all())
    assert float(g.abs().max()) <= 40e-3
    assert float(steps_of(g).abs().max()) <= 200.0

    # Whether a lobe of a length exists is a linear program: ours is the
    # shortest, or one raster step over.
    optimize = pytest.importorskip("scipy.optimize")

    def exists(count):
        asked = equalities(count)
        if asked is None:
            return False
        rows, values = asked
        scale = rows.abs().amax(dim=1)
        steps = (
            torch.eye(count + 1, count) - torch.diag(torch.ones(count), -1)[:, :count]
        )
        found = optimize.linprog(
            [0.0] * count,
            A_ub=torch.cat([steps, -steps]).numpy(),
            b_ub=[200.0 * DT] * (2 * count + 2),
            A_eq=(rows / scale[:, None]).numpy(),
            b_eq=(values / scale).numpy(),
            bounds=[(-40e-3, 40e-3)] * count,
            method="highs",
        )
        return found.status == 0

    assert exists(n) and not exists(n - 2)


def test_parts_of_a_lobe_under_a_nerve_model_and_what_is_refused():
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    part = mr.design.Part(0.0, 1e-3, (1e-5,))
    free = mr.design.lobe((0.0,), parts=[part], **limits)
    held = mr.design.lobe((0.0,), parts=[part], pns_model=EXAMPLE, **limits)
    assert len(held) > len(free)
    assert float(held[:100].sum()) * DT == pytest.approx(1e-5, rel=1e-11)
    assert abs(float(held.sum())) * DT < 1e-16
    assert (
        max(
            float(mr.design.pns(on_axis(held, axis), EXAMPLE, DT)[:, axis].max())
            for axis in range(3)
        )
        <= 0.9
    )
    # A part the limits cannot fill: no lobe of any length.
    with pytest.raises(ValueError, match="no lobe"):
        mr.design.lobe((0.0,), parts=[(0.0, 0.1e-3, (1e-5,))], **limits)
    with pytest.raises(ValueError, match="on the raster"):
        mr.design.lobe((0.0,), parts=[(0.0, 1.0001e-3, (1e-5,))], **limits)
    with pytest.raises(ValueError, match="ends after it starts"):
        mr.design.lobe((0.0,), parts=[(1e-3, 0.5e-3, (1e-5,))], **limits)
    with pytest.raises(ValueError, match="before its end"):
        mr.design.lobe((0.0,), parts=[part], origin="end", **limits)
    with pytest.raises(ValueError, match="four parts"):
        mr.design.lobe((0.0,), parts=[part] * 5, **limits)
    with pytest.raises(ValueError, match="order 0, 1 and 2"):
        mr.design.lobe((0.0,), parts=[(0.0, 1e-3, (1.0, 0.0, 0.0, 0.0))], **limits)


def test_what_is_not_a_lobe():
    with pytest.raises(ValueError, match="order 0, 1 and 2"):
        mr.design.lobe((1.0, 0.0, 0.0, 0.0), max_grad=40e-3, max_slew=150.0)
    with pytest.raises(ValueError, match="must be positive"):
        mr.design.lobe((1e-5,), max_grad=0.0, max_slew=150.0)
    with pytest.raises(ValueError, match="within the gradient limit"):
        mr.design.lobe((1e-5,), max_grad=40e-3, max_slew=150.0, start=50e-3)
    with pytest.raises(ValueError, match="axis is 0, 1 or 2"):
        mr.design.lobe((1e-5,), max_grad=40e-3, max_slew=150.0, axis=3)
    assert (
        mr.design.lobe(
            (1e-5,), max_grad=40e-3, max_slew=150.0, dtype=torch.float32
        ).dtype
        == torch.float32
    )


def sinc_pulse(samples=400, dtype=torch.complex128):
    t = torch.linspace(-2, 2, samples, dtype=torch.float64)
    return (5e-6 * torch.sinc(t) * torch.hann_window(samples, periodic=False)).to(dtype)


def test_energy_peak_and_rms_of_a_pulse():
    b1, dt = sinc_pulse(), 2e-6
    power = mr.design.rf_power(b1, dt)
    assert float(power.energy) == pytest.approx(float((b1.abs() ** 2).sum()) * dt)
    assert float(power.peak_power) == pytest.approx(float(b1.abs().max()) ** 2)
    assert float(power.rms) == pytest.approx(
        math.sqrt(float(power.energy) / (400 * dt))
    )
    # A rectangular pulse of 10 uT for 1 ms: its RMS is its amplitude; over a
    # repetition of 10 ms it is that over the root of ten.
    hard = torch.full((500,), 10e-6)
    assert float(mr.design.rf_power(hard, dt).rms) == pytest.approx(10e-6)
    over_tr = mr.design.rf_power(hard, dt, duration=10e-3)
    assert float(over_tr.rms) == pytest.approx(10e-6 / math.sqrt(10), rel=1e-6)
    # Channels add their powers; batches stay batches.
    both = torch.stack([b1, 2j * b1])
    assert mr.design.rf_power(both, dt).energy.shape == (2,)
    summed = mr.design.rf_power(both, dt, channel_dim=0)
    assert float(summed.energy) == pytest.approx(5 * float(power.energy))
    assert float(summed.peak_power) == pytest.approx(5 * float(power.peak_power))
    with pytest.raises(ValueError, match="last axis"):
        mr.design.rf_power(both, dt, channel_dim=-1)


def test_the_power_of_a_pulse_agrees_with_pypulseqpp():
    pp = pytest.importorskip("pypulseqpp")
    from types import SimpleNamespace

    b1, dt = sinc_pulse() * torch.exp(1j * torch.linspace(0, 3, 400)), 2e-6
    times = (torch.arange(400, dtype=torch.float64) + 0.5) * dt
    event = SimpleNamespace(
        t=times.numpy(), signal=(b1 * GAMMA).numpy(), shape_dur=400 * dt
    )
    energy, peak, rms = pp.calc_rf_power(event, dt=dt)
    power = mr.design.rf_power(b1, dt)
    assert float(power.energy) * GAMMA**2 == pytest.approx(energy, rel=1e-12)
    assert float(power.peak_power) * GAMMA**2 == pytest.approx(peak, rel=1e-12)
    assert float(power.rms) * GAMMA == pytest.approx(rms, rel=1e-12)


def example_points(channels=4, points=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(
        points + 1, channels, channels, 2, generator=generator, dtype=torch.float64
    )
    a = torch.view_as_complex(a)
    q = a @ a.mH  # Hermitian, positive
    return mr.design.VopModel(vops=q[:points], global_matrix=0.1 * q[points])


def test_sar_is_the_energy_each_point_takes_over_the_duration():
    model, dt, drive = example_points(), 2e-6, 3e7
    b1 = sinc_pulse()
    shim = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex128) / 2
    found = mr.design.sar(
        b1, model, dt, drive_per_tesla=drive, shim=shim, duration=10e-3
    )
    # Sample by sample: v = drive * shim * b1(t), energy = sum of v^H Q v dt.
    energy = torch.zeros(6, dtype=torch.float64)
    whole = 0.0
    for sample in b1:
        v = drive * shim * sample
        energy += torch.einsum("i,kij,j->k", v.conj(), model.vops, v).real * dt
        whole += float((v.conj() @ model.global_matrix @ v).real) * dt
    assert torch.allclose(found.per_vop, energy / 10e-3, rtol=1e-12)
    assert float(found.local) == pytest.approx(float(energy.max()) / 10e-3)
    assert int(found.vop) == int(energy.argmax())
    assert float(found.whole) == pytest.approx(whole / 10e-3)
    # Twice the amplitude is four times the SAR; a safety factor multiplies it.
    twice = mr.design.sar(
        2 * b1,
        model,
        dt,
        drive_per_tesla=drive,
        shim=shim,
        duration=10e-3,
        safety_factor=1.5,
    )
    assert float(twice.local) == pytest.approx(6 * float(found.local))
    assert float(twice.whole) == pytest.approx(4 * float(found.whole))
    # One waveform per channel, with equal weights, is the shimmed pulse.
    per_channel = (shim * 2)[:, None] * b1
    same = mr.design.sar(
        per_channel, model, dt, drive_per_tesla=drive, duration=10e-3, channel_dim=0
    )
    assert torch.allclose(same.per_vop, found.per_vop, rtol=1e-12)


def test_sar_and_power_have_gradients_by_the_pulse_and_the_shim():
    model, dt = example_points(channels=3, points=4), 1e-5
    generator = torch.Generator().manual_seed(1)
    b1 = torch.randn(12, 2, generator=generator, dtype=torch.float64)
    b1 = torch.view_as_complex(b1).requires_grad_()
    shim = torch.view_as_complex(
        torch.randn(3, 2, generator=generator, dtype=torch.float64)
    )
    shim = shim.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda b, s: mr.design.sar(b, model, dt, drive_per_tesla=2.0, shim=s).per_vop,
        (b1, shim),
    )
    assert torch.autograd.gradcheck(lambda b: mr.design.rf_power(b, dt).energy, (b1,))
    # Lowering the largest point's SAR by its gradient lowers it.
    worst = mr.design.sar(b1, model, dt, drive_per_tesla=2.0, shim=shim).local
    (slope,) = torch.autograd.grad(worst, shim)
    moved = (shim - 1e-3 * slope / slope.abs().max()).detach()
    lower = mr.design.sar(b1.detach(), model, dt, drive_per_tesla=2.0, shim=moved).local
    assert float(lower) < float(worst.detach())


def test_what_is_not_a_sar_model():
    model, b1 = example_points(), sinc_pulse()
    with pytest.raises(ValueError, match="Hermitian"):
        skew = mr.design.VopModel(model.vops + 1j * torch.ones(4, 4))
        mr.design.sar(b1, skew, 1e-6, drive_per_tesla=1.0)
    with pytest.raises(ValueError, match="plays 3 channels"):
        mr.design.sar(b1.repeat(3, 1), model, 1e-6, drive_per_tesla=1.0, channel_dim=0)
    with pytest.raises(ValueError, match="at least 1"):
        mr.design.sar(b1, model, 1e-6, drive_per_tesla=1.0, safety_factor=0.5)
    with pytest.raises(ValueError, match="4 channels"):
        mr.design.sar(b1, model, 1e-6, drive_per_tesla=1.0, shim=torch.ones(3))
    # Single precision in, single precision out.
    single = mr.design.sar(b1.to(torch.complex64), model, 1e-6, drive_per_tesla=1.0)
    assert single.local.dtype == torch.float32


def spinors(b1, dt, freqs, scale=None, offset=0.0):
    """What a pulse does to spins at the frequencies `freqs` (Hz): the
    Cayley-Klein pair of the simulation's RF operator, `mr.spinors`.  `scale`
    multiplies the frequencies sample by sample, as a gradient that changes
    during the pulse does, and `offset` (Hz) is added to all."""
    scale = torch.ones(len(b1), dtype=torch.float64) if scale is None else scale
    return mr.spinors(
        b1.to(torch.complex128),
        dt,
        gradient=scale.to(torch.float64),
        positions=freqs.to(torch.float64) / mr.design.GAMMA,
        off_resonance=torch.full((len(freqs),), float(offset), dtype=torch.float64),
    )


def slice_of(kind, flip, **options):
    """A pulse of 4 ms selecting 2 kHz, and the frequencies inside and outside
    its band once the transition is left out."""
    duration, dt, time_bandwidth = 4e-3, 4e-6, 8.0
    b1 = mr.design.slr(
        flip,
        duration=duration,
        dt=dt,
        time_bandwidth=time_bandwidth,
        kind=kind,
        **options,
    )
    band = time_bandwidth / duration
    freqs = torch.linspace(-3.0 * band, 3.0 * band, 601, dtype=torch.float64)
    alpha, beta = spinors(b1, dt, freqs)
    return b1, alpha, beta, freqs.abs() < 0.35 * band, freqs.abs() > 0.75 * band


def test_slr_small_tip_pulse_selects_its_band():
    flip = math.radians(20.0)
    b1, alpha, beta, inside, outside = slice_of("st", flip)
    assert b1.shape == (1000,) and b1.dtype == torch.complex128
    # The area is the flip.
    area = 2.0 * math.pi * mr.design.GAMMA * float(b1.sum().abs()) * 4e-6
    assert area == pytest.approx(flip, rel=1e-12)
    transverse = (2.0 * alpha.conj() * beta).abs()
    assert float((transverse[inside] - math.sin(flip)).abs().max()) < 0.01
    assert float(transverse[outside].max()) < 0.005


@pytest.mark.parametrize("filter", ["ls", "ms"])
def test_slr_excitation_tips_its_band_and_leaves_the_rest(filter):
    b1, alpha, beta, inside, outside = slice_of("ex", math.pi / 2.0, filter=filter)
    transverse = (2.0 * alpha.conj() * beta).abs()
    assert float(transverse[inside].min()) > 0.99
    assert float(transverse[outside].max()) < 0.02
    longitudinal = alpha.abs() ** 2 - beta.abs() ** 2
    assert float(longitudinal[outside].min()) > 0.999


def test_slr_refocusing_and_inversion():
    b1, alpha, beta, inside, outside = slice_of("se", math.pi)
    refocused = (beta**2).abs()
    assert float(refocused[inside].min()) > 0.98
    assert float(refocused[outside].max()) < 0.01
    b1, alpha, beta, inside, outside = slice_of("inv", math.pi)
    longitudinal = alpha.abs() ** 2 - beta.abs() ** 2
    assert float(longitudinal[inside].max()) < -0.97
    assert float(longitudinal[outside].min()) > 0.99


def test_slr_root_flip_keeps_the_profile_and_lowers_the_peak():
    plain, _, beta, inside, outside = slice_of("se", math.pi)
    flipped, _, turned, _, _ = slice_of("se", math.pi, root_flip=True)
    # 46.9 against 19.2 uT here.
    assert float(flipped.abs().max()) < 0.45 * float(plain.abs().max())
    refocused = (turned**2).abs()
    assert float(refocused[inside].min()) > 0.98
    assert float(refocused[outside].max()) < 0.01
    # The energy barely moves: the peak is spread, not removed.
    before = mr.design.rf_power(plain, 4e-6)
    after = mr.design.rf_power(flipped, 4e-6)
    assert 0.7 < float(after.energy / before.energy) < 1.05
    assert float(after.peak_power) < 0.2 * float(before.peak_power)
    # Twice the same pulse, bit for bit, whatever the threads did.
    again, *_ = slice_of("se", math.pi, root_flip=True)
    assert torch.equal(flipped, again)


def test_the_nominal_flip_is_the_one_at_the_centre_of_the_slice():
    # Matteo, 2026-12-23: "for standard pulses the nominal flip angle is the
    # one in center of slice, not the average over it".
    centre = torch.zeros(1, dtype=torch.float64)

    def reached(b1, dt=4e-6):
        _, beta = spinors(b1, dt, centre)
        return 2.0 * math.asin(min(1.0, float(beta.abs())))

    asked = {"st": 0.3, "ex": math.pi / 2, "sat": math.pi / 2}
    asked |= {"se": math.pi, "inv": math.pi}
    for kind, flip in asked.items():
        for shape in ("ls", "pm", "ms", "min", "max"):
            b1 = mr.design.slr(
                flip,
                duration=4e-3,
                dt=4e-6,
                time_bandwidth=8.0,
                kind=kind,
                filter=shape,
            )
            # (The angle is steep in beta near 180 degrees.)
            assert reached(b1) == pytest.approx(flip, rel=2e-3 if flip > 3 else 1e-5)
    # Root-flipped too, where a pulse can: pypulseqpp 0.0.111 leaves the
    # centre of these up to 7 % over the flip or 2 % under it.
    for kind, band, duration in (
        ("ex", 6.0, 2e-3),
        ("ex", 8.0, 4e-3),
        ("sat", 4.0, 2e-3),
    ):
        b1 = mr.design.slr(
            math.pi / 2,
            duration=duration,
            dt=4e-6,
            time_bandwidth=band,
            kind=kind,
            root_flip=True,
        )
        assert reached(b1) == pytest.approx(math.pi / 2, rel=1e-4)
    # A root-flipped 180 degree pulse cannot be raised to it: its profile
    # peaks beside the centre and beta is at most 1.  The centre is under the
    # flip by the ripple: 1.3 % of the refocused signal here.
    b1 = mr.design.slr(
        math.pi, duration=4e-3, dt=4e-6, time_bandwidth=8.0, kind="se", root_flip=True
    )
    _, beta = spinors(b1, 4e-6, centre)
    assert 0.985 < float(beta.abs()) ** 2 < 1.0
    # Each band of a multiband pulse has the single pulse's.
    single = mr.design.slr(0.3, duration=3e-3, dt=4e-6, time_bandwidth=4.0)
    pulse, offsets, _ = mr.design.multiband(single, 4e-6, 3, 4000.0)
    _, beta = spinors(pulse, 4e-6, offsets.double())
    assert torch.allclose(
        2.0 * beta.abs().asin(), torch.full((3,), 0.3).double(), rtol=2e-3
    )


def test_slr_scales_with_the_flip_and_takes_a_precision():
    whole = mr.design.slr(
        math.pi, duration=2e-3, dt=4e-6, kind="inv", root_flip=True, time_bandwidth=6.0
    )
    part = mr.design.slr(
        0.8 * math.pi,
        duration=2e-3,
        dt=4e-6,
        kind="inv",
        root_flip=True,
        time_bandwidth=6.0,
    )
    assert torch.allclose(part, 0.8 * whole, rtol=1e-12, atol=0.0)
    single = mr.design.slr(0.3, duration=1e-3, dt=4e-6, dtype=torch.complex64)
    assert single.dtype == torch.complex64 and single.shape == (250,)


def test_slr_agrees_with_pypulseqpp():
    pp = pytest.importorskip("pypulseqpp")
    for kind, flip, options in (
        ("st", 0.3, {}),
        ("ex", math.pi / 2.0, {}),
        ("ex", math.pi / 2.0, {"cancel_alpha_phase": True}),
        ("se", math.pi, {"filter_type": "ms"}),
        ("sat", math.pi / 2.0, {"passband_ripple": 0.02, "stopband_ripple": 0.002}),
        ("ex", math.pi / 2.0, {"filter_type": "pm"}),
        ("se", math.pi, {"filter_type": "min"}),
        ("inv", math.pi, {"filter_type": "max"}),
    ):
        event = pp.make_slr_pulse(
            flip,
            duration=3e-3,
            dwell=4e-6,
            time_bw_product=6.0,
            pulse_type=kind,
            **options,
        )
        ours = dict(options)
        if "filter_type" in ours:
            ours["filter"] = ours.pop("filter_type")
        b1 = mr.design.slr(
            flip, duration=3e-3, dt=4e-6, time_bandwidth=6.0, kind=kind, **ours
        )
        theirs = torch.as_tensor(event.signal) / mr.design.GAMMA
        assert float((b1 - theirs).abs().max() / theirs.abs().max()) < 1e-9
    # Root flipping: patterns whose peaks differ by rounding are a tie, which
    # the two break differently, so the peaks agree and the pulses may not.
    for kind, flip in (("se", math.pi), ("inv", math.pi), ("ex", math.pi / 2.0)):
        event = pp.make_slr_pulse(
            flip,
            duration=3e-3,
            dwell=4e-6,
            time_bw_product=8.0,
            pulse_type=kind,
            root_flip=True,
        )
        b1 = mr.design.slr(
            flip,
            duration=3e-3,
            dt=4e-6,
            time_bandwidth=8.0,
            kind=kind,
            root_flip=True,
        )
        theirs = float(torch.as_tensor(event.signal).abs().max()) / mr.design.GAMMA
        if kind == "ex":
            # pypulseqpp 0.0.111 sets the top of the ripple; here the centre
            # of the slice gets the flip, which is 4.3 % less pulse.
            assert float(b1.abs().max()) == pytest.approx(0.9565 * theirs, rel=1e-3)
            continue
        assert float(b1.abs().max()) == pytest.approx(theirs, rel=1e-8)


def test_slr_least_squares_filter_is_scipys():
    signal = pytest.importorskip("scipy.signal")
    from mrlang import _slr

    for taps, edges, weight in (
        (65, [0.0, 0.2, 0.3, 1.0], [1.0, 10.0]),
        (129, [0.0, 0.05, 0.08, 1.0], [1.0, 1.0]),
        (255, [0.0, 0.01, 0.02, 1.0], [3.0, 1.0]),
    ):
        theirs = signal.firls(taps, edges, [1.0, 1.0, 0.0, 0.0], weight=weight)
        ours = _slr._firls_odd(taps, edges, [1.0, 1.0, 0.0, 0.0], weight)
        assert abs(ours - theirs).max() < 1e-10 * abs(theirs).max()


def test_slr_equiripple_filters():
    # The centre of the band gets the flip exactly, and an equiripple filter
    # ripples there as much as anywhere, so the rest of the band lies up to
    # twice the ripple below: 0.953 where the least-squares filter has 0.997.
    b1, alpha, beta, inside, outside = slice_of("ex", math.pi / 2.0, filter="pm")
    transverse = (2.0 * alpha.conj() * beta).abs()
    assert 0.95 < float(transverse[inside].min()) < 0.96
    assert float(transverse[outside].max()) < 0.015
    assert float((b1 - b1.flip(0)).abs().max()) < 1e-9 * float(b1.abs().max())
    # Minimum and maximum phase: the same band, the energy late or early, a
    # lower peak than with linear phase, and one the other played backwards.
    late, alpha, beta, inside, outside = slice_of("ex", math.pi / 2.0, filter="min")
    early = slice_of("ex", math.pi / 2.0, filter="max")[0]
    transverse = (2.0 * alpha.conj() * beta).abs()
    assert float(transverse[inside].min()) > 0.95
    assert float(transverse[outside].max()) < 0.015
    assert int(late.abs().argmax()) > 0.8 * len(late)
    assert int(early.abs().argmax()) < 0.2 * len(early)
    assert float((late - early.flip(0)).abs().max()) < 1e-9 * float(late.abs().max())
    assert float(late.abs().max()) < 0.9 * float(b1.abs().max())


def test_slr_equiripple_filter_is_scipys():
    signal = pytest.importorskip("scipy.signal")
    from mrlang import _slr

    for taps, edges, gains, weight in (
        (64, [0.0, 0.05, 0.08, 0.5], [1.0, 0.0], [1.0, 10.0]),
        (255, [0.0, 0.012, 0.02, 0.5], [1.0, 0.0], [1.0, 3.0]),
        (1000, [0.0, 0.0033, 0.0047, 0.5], [1.0, 0.0], [1.0, 10.0]),
        (91, [0.0, 0.1, 0.15, 0.3, 0.35, 0.5], [0.0, 1.0, 0.0], [5.0, 1.0, 5.0]),
    ):
        theirs = signal.remez(taps, edges, gains, weight=weight, fs=1.0)
        ours = _slr._remez(taps, edges, gains, weight)
        # The same program, compiled here: the same taps.
        assert abs(ours - theirs).max() <= 1e-12 * abs(theirs).max()
    with pytest.raises(ValueError, match="monotonic"):
        _slr._remez(31, [0.0, 0.3, 0.2, 0.5], [1.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="1/2 the sampling"):
        _slr._remez(31, [0.0, 0.2, 0.3, 0.6], [1.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="too close together"):
        _slr._remez(301, [0.0, 0.0001, 0.3, 0.3001], [1.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="twice this length"):
        _slr._remez(31, [0.0, 0.2, 0.3], [1.0, 0.0], [1.0, 1.0])


def test_what_is_not_an_slr_pulse():
    with pytest.raises(ValueError, match="four samples"):
        mr.design.slr(0.3, duration=10e-6, dt=4e-6)
    with pytest.raises(ValueError, match="positive"):
        mr.design.slr(0.3, duration=0.0)
    with pytest.raises(ValueError, match="nominal flip"):
        mr.design.slr(0.3, duration=2e-3, dt=4e-6, kind="st", root_flip=True)
    with pytest.raises(ValueError, match="root flipping"):
        mr.design.slr(
            1.5,
            duration=2e-3,
            dt=4e-6,
            kind="ex",
            root_flip=True,
            cancel_alpha_phase=True,
        )
    with pytest.raises(ValueError, match="filter"):
        mr.design.slr(0.3, duration=2e-3, dt=4e-6, filter="other")
    with pytest.raises(ValueError, match="wider than the band"):
        mr.design.slr(math.pi, duration=2e-3, dt=4e-6, time_bandwidth=2.0, kind="inv")


def refocusing_under(max_b1):
    """A 4 ms refocusing pulse for a 5 mm slice (47 uT at its peak), its
    constant gradient, and the shortest pair under `max_b1`."""
    dt = 2e-6
    b1 = mr.design.slr(math.pi, duration=4e-3, dt=dt, time_bandwidth=8.0, kind="se")
    flat = 2000.0 / (mr.design.GAMMA * 5e-3)
    pair = mr.design.min_time_verse(
        b1, flat, dt=dt, max_b1=max_b1, max_grad=40e-3, max_slew=150.0
    )
    return b1, flat, dt, pair


def test_verse_onto_a_gradient_keeps_the_flip_and_the_weighting():
    dt = 2e-6
    b1 = mr.design.slr(0.5, duration=2e-3, dt=dt, time_bandwidth=6.0)
    # The same gradient: the same pulse.
    same = mr.design.verse(b1, torch.full((1000,), 8e-3, dtype=torch.float64), dt=dt)
    assert torch.allclose(same, b1, rtol=1e-12, atol=1e-18)
    # A trapezoid of the same area, twice as long: every place in excitation
    # k-space gets what it got, and the flip stays.
    ramp = torch.linspace(0.0, 1.0, 400, dtype=torch.float64)
    shape = torch.cat([ramp, torch.ones(1200, dtype=torch.float64), ramp.flip(0)])
    gradient = shape * (8e-3 * 1000 / float(shape.sum()))
    onto = mr.design.verse(b1, gradient, dt=dt)
    assert onto.shape == (2000,)
    assert float(onto.sum().abs() / b1.sum().abs()) == pytest.approx(1.0, abs=2e-5)
    assert float(onto.abs().max()) < 0.7 * float(b1.abs().max())
    # Half the samples at twice the raster: the same pulse, coarser.
    coarse = mr.design.verse(
        b1, torch.full((500,), 8e-3, dtype=torch.float64), dt=2 * dt, source_dt=dt
    )
    assert float(coarse.sum().abs() / b1.sum().abs()) == pytest.approx(0.5, abs=1e-4)
    with pytest.raises(ValueError, match="one sign"):
        mr.design.verse(b1, torch.linspace(-1.0, 1.0, 100), dt=dt)
    with pytest.raises(ValueError, match="no area"):
        mr.design.verse(b1, torch.zeros(100), dt=dt)


def test_verse_onto_a_trapezoid_is_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    from pypulseqpp import _rf_pulses

    dt = 2e-6
    b1 = mr.design.slr(0.5, duration=2e-3, dt=dt, time_bandwidth=6.0)
    trapezoid = pp.make_trapezoid(
        "z", amplitude=300e3, rise_time=300e-6, flat_time=1.6e-3, fall_time=300e-6
    )
    theirs = torch.as_tensor(_rf_pulses._verse_to_trapezoid(b1.numpy(), trapezoid, dt))
    gradient = torch.as_tensor(_rf_pulses._sample_trapezoid(trapezoid, dt))
    ours = mr.design.verse(b1, gradient, dt=dt)
    # pypulseqpp scales by the gradient over its maximum; here by the gradient
    # over the constant gradient of the same area and the pulse's duration.
    factor = float(gradient.max()) / (float(gradient.sum()) / len(b1))
    assert torch.allclose(ours, theirs * factor, rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("max_b1, samples", [(25e-6, 183), (15e-6, 238), (10e-6, 313)])
def test_min_time_verse_holds_its_limits_and_keeps_the_slice(max_b1, samples):
    b1, flat, dt, pair = refocusing_under(max_b1)
    # 4 ms become 1.83, 2.38 and 3.13 ms.
    assert pair.gradient.shape == (samples,) and pair.b1.shape == (5 * samples,)
    assert float(pair.b1.abs().max()) <= max_b1
    assert float(pair.b1.abs().max()) > 0.99 * max_b1
    assert float(pair.gradient.abs().max()) <= 40e-3
    steps = torch.diff(pair.gradient, prepend=torch.zeros(1), append=torch.zeros(1))
    assert float(steps.abs().max()) / 10e-6 <= 150.0
    # The same area, so the same thickness, and the same flip.
    area = float(pair.played.sum()) * dt
    assert area == pytest.approx(flat * 4e-3, rel=1e-4)
    assert float(pair.b1.sum().abs() / b1.sum().abs()) == pytest.approx(1.0, abs=1e-4)
    # On resonance the slice is the one of the pulse given.
    freqs = torch.linspace(-6000.0, 6000.0, 301, dtype=torch.float64)
    _, before = spinors(b1, dt, freqs)
    _, after = spinors(pair.b1, dt, freqs, pair.played / flat)
    assert float(((after**2).abs() - (before**2).abs()).abs().max()) < 1e-3


def test_min_time_verse_says_what_off_resonance_costs():
    b1, flat, dt, pair = refocusing_under(15e-6)
    # The gradient is lowest where the given pulse is strongest: its middle.
    assert float(pair.shift[len(pair.shift) // 2]) > 3.0
    assert pair.mean_shift == pytest.approx(1.62, abs=0.02)
    moving = pair.played.abs() > 0.0
    assert torch.allclose(
        (pair.shift * pair.played.abs())[moving],
        torch.full_like(pair.shift, flat)[moving],
    )
    # 440 Hz off (fat at 3 T): the given pulse refocuses a displaced slice
    # fully, the reshaped one loses a sixth at the slice's best place.
    freqs = torch.linspace(-6000.0, 6000.0, 301, dtype=torch.float64)
    _, given = spinors(b1, dt, freqs, None, 440.0)
    _, reshaped = spinors(pair.b1, dt, freqs, pair.played / flat, 440.0)
    assert float((given**2).abs().max()) > 0.999
    assert 0.80 < float((reshaped**2).abs().max()) < 0.88
    # A limit above the pulse's peak costs nothing off resonance on average
    # and is still shorter: the edges of the pulse are played faster.
    b1, flat, dt, loose = refocusing_under(50e-6)
    assert len(loose.gradient) < 200 and loose.mean_shift < 1.0


def test_min_time_verse_takes_a_negative_gradient_and_refuses_nonsense():
    dt = 2e-6
    b1 = mr.design.slr(0.5, duration=2e-3, dt=dt, time_bandwidth=6.0)
    limits = {"max_grad": 40e-3, "max_slew": 150.0}
    up = mr.design.min_time_verse(b1, 8e-3, dt=dt, max_b1=2e-6, **limits)
    down = mr.design.min_time_verse(b1, -8e-3, dt=dt, max_b1=2e-6, **limits)
    assert torch.equal(up.gradient, -down.gradient) and torch.equal(up.b1, down.b1)
    assert float(down.played.max()) <= 0.0
    single = mr.design.min_time_verse(
        b1.to(torch.complex64), 8e-3, dt=dt, max_b1=2e-6, **limits
    )
    assert single.b1.dtype == torch.complex64
    with pytest.raises(ValueError, match="multiple"):
        mr.design.min_time_verse(b1, 8e-3, dt=4e-6, max_b1=2e-6, **limits)
    with pytest.raises(ValueError, match="not zero"):
        mr.design.min_time_verse(b1, 0.0, dt=dt, max_b1=2e-6, **limits)


def test_gradient_limit_along_the_path():
    # A straight path whose middle third allows a quarter of the gradient.
    k = torch.zeros(301, 2, dtype=torch.float64)
    k[:, 0] = torch.linspace(0.0, 3000.0, 301, dtype=torch.float64)
    limit = torch.full((301,), 40e-3, dtype=torch.float64)
    limit[100:201] = 10e-3
    g = mr.design.traj_to_grad(k, max_grad=limit, max_slew=150.0)
    free = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=150.0)
    assert len(g) > len(free)
    where = torch.cumsum(g[:, 0], 0) * 10e-6 * mr.design.GAMMA
    inside = (where > 1050.0) & (where < 1950.0)
    assert float(g[inside, 0].max()) <= 10e-3 * (1.0 + 1e-6)
    assert float(g[:, 0].max()) > 30e-3
    assert float(where[-1]) == pytest.approx(3000.0, abs=1.0)
    with pytest.raises(ValueError, match="one value per sample"):
        mr.design.traj_to_grad(k, max_grad=limit[:10], max_slew=150.0)
    with pytest.raises(ValueError, match="positive"):
        mr.design.traj_to_grad(k, max_grad=limit * 0.0, max_slew=150.0)


def slab_profile(b1, dt, band, parts):
    """The rephased transverse magnetisation a slab pulse leaves, averaged
    over the middle of each of `parts` equal sub-bands, and the largest
    outside the slab."""
    freqs = torch.linspace(-1.2 * band, 1.2 * band, 481, dtype=torch.float64)
    alpha, beta = spinors(b1, dt, freqs)
    # The rephasing lobe after the pulse undoes the phase of its second half.
    rephased = torch.exp(-2j * math.pi * freqs * len(b1) * dt / 2.0)
    transverse = -2.0 * (alpha * beta).conj() * rephased
    means = []
    for j in range(parts):
        low = (-0.5 + (j + 0.25) / parts) * band
        high = (-0.5 + (j + 0.75) / parts) * band
        means.append(transverse[(freqs > low) & (freqs < high)].mean())
    return torch.stack(means), float(transverse[freqs.abs() > 0.62 * band].abs().max())


@pytest.mark.parametrize("subslice", [0, 1, 2])
def test_gslider_phases_one_sub_slice(subslice):
    duration, dt, time_bandwidth = 6e-3, 4e-6, 12.0
    b1 = mr.design.gslider(
        math.pi / 2.0, 3, subslice, duration=duration, dt=dt, time_bandwidth=12.0
    )
    assert b1.shape == (1500,)
    means, outside = slab_profile(b1, dt, time_bandwidth / duration, 3)
    # A full excitation everywhere in the slab, none outside.
    assert float(means.abs().min()) > 0.98 and outside < 0.02
    # The chosen sub-slice is opposite in phase to the other two.
    others = [j for j in range(3) if j != subslice]
    for other in others:
        turned = torch.angle(means[subslice] / means[other]).abs()
        assert float(turned) == pytest.approx(math.pi, abs=0.3)
    assert float(torch.angle(means[others[0]] / means[others[1]]).abs()) < 0.3


def test_hadamard_signs_the_sub_bands():
    duration, dt, time_bandwidth = 6e-3, 4e-6, 12.0
    rows = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    for row, signs in enumerate(rows):
        b1 = mr.design.hadamard(
            math.pi / 2.0, 4, row, duration=duration, dt=dt, time_bandwidth=12.0
        )
        means, outside = slab_profile(b1, dt, time_bandwidth / duration, 4)
        # Sub-bands of alternating sign leak most: 0.058 for row 1.
        assert float(means.abs().min()) > 0.98 and outside < 0.07
        relative = (means / means[0]).real
        assert [round(float(value)) for value in relative] == signs


def test_recursive_train_excites_the_same_signal_every_time():
    dt = 4e-6
    train = mr.design.recursive_slr(5, duration=4e-3, dt=dt, time_bandwidth=4.0)
    assert train.shape == (5, 1000)
    freqs = torch.linspace(-300.0, 300.0, 25, dtype=torch.float64)
    longitudinal = torch.ones(25, dtype=torch.float64)
    signals, peaks = [], []
    for pulse in train:
        alpha, beta = spinors(pulse, dt, freqs)
        signals.append(longitudinal * (2.0 * alpha.conj() * beta).abs())
        longitudinal = longitudinal * (alpha.abs() ** 2 - beta.abs() ** 2)
        peaks.append(float(pulse.abs().max()))
    signals = torch.stack(signals)
    # A fifth of the magnetisation's energy each: 1 / sqrt(5) = 0.447.
    assert float((signals - 5.0**-0.5).abs().max()) < 0.015
    assert peaks == sorted(peaks)
    # The last pulse uses up nearly all that is left (0.12 at most remains).
    assert float(longitudinal.abs().max()) < 0.15
    # Around a refocusing pulse, which comes back too.
    train, refocusing = mr.design.recursive_slr(
        3, duration=4e-3, dt=dt, time_bandwidth=4.0, spin_echo=True
    )
    assert train.shape == (3, 1000) and refocusing.shape == (1000,)
    with pytest.raises(ValueError, match="at least one"):
        mr.design.recursive_slr(0, duration=4e-3, dt=dt)


def test_slab_and_train_designs_are_pypulseqpps():
    pytest.importorskip("pypulseqpp")
    from pypulseqpp import _slr as theirs

    scale = 2.0 * math.pi * 4e-6 * mr.design.GAMMA
    ours = mr.design.gslider(1.2, 5, 3, duration=2e-3, dt=4e-6, time_bandwidth=16.0)
    reference = theirs.design_gslider(500, 16.0, 5, 3, flip_angle=1.2)
    assert torch.allclose(
        ours * scale, torch.as_tensor(reference), rtol=1e-9, atol=1e-12
    )
    ours = mr.design.hadamard(1.2, 8, 5, duration=2e-3, dt=4e-6, time_bandwidth=16.0)
    reference = theirs.design_hadamard(500, 16.0, 8, 5, flip_angle=1.2)
    assert torch.allclose(
        ours * scale, torch.as_tensor(reference), rtol=1e-9, atol=1e-12
    )
    # 1000 samples: a core of 256, resampled, as make_recursive_slr_pulses.
    ours = mr.design.recursive_slr(4, duration=4e-3, dt=4e-6, relaxation=0.05)
    reference, _ = theirs.design_recursive_slr(4, 256, 4.0, relaxation=0.05)
    for j in range(4):
        resampled = torch.as_tensor(theirs._resampled(reference[:, j], 1000))
        assert torch.allclose(ours[j] * scale, resampled, rtol=1e-6, atol=1e-9)


def test_what_is_not_a_slab_pulse():
    with pytest.raises(ValueError, match="subslice"):
        mr.design.gslider(1.0, 3, 3, duration=4e-3, dt=4e-6)
    with pytest.raises(ValueError, match="power of two"):
        mr.design.hadamard(1.0, 3, 0, duration=4e-3, dt=4e-6)
    with pytest.raises(ValueError, match="narrower than their transitions"):
        mr.design.gslider(1.0, 8, 0, duration=4e-3, dt=4e-6, time_bandwidth=8.0)


def test_multiband_excites_a_slice_at_each_band():
    dt = 4e-6
    b1 = mr.design.slr(0.3, duration=3e-3, dt=dt, time_bandwidth=4.0)
    pulse, offsets, weights = mr.design.multiband(b1, dt, 3, 4000.0)
    assert offsets.tolist() == [-4000.0, 0.0, 4000.0]
    assert torch.allclose(weights, torch.ones(3, dtype=torch.complex128))
    # Each band gets the single pulse's excitation; between them, nothing.
    at = torch.tensor([-4000.0, 0.0, 4000.0, -2000.0, 2000.0], dtype=torch.float64)
    alpha, beta = spinors(pulse, dt, at)
    transverse = (2.0 * alpha.conj() * beta).abs()
    assert float((transverse[:3] - math.sin(0.3)).abs().max()) < 0.01
    assert float(transverse[3:].max()) < 0.01
    # An even count keeps 0 Hz and puts the unpaired band above it.
    _, offsets, _ = mr.design.multiband(b1, dt, 4, 1000.0)
    assert offsets.tolist() == [-1000.0, 0.0, 1000.0, 2000.0]
    # Half the power in the sidebands: amplitudes of 0.707.
    _, _, weights = mr.design.multiband(b1, dt, 3, 4000.0, sideband_power=0.5)
    assert torch.allclose(
        weights.abs(), torch.tensor([0.5**0.5, 1.0, 0.5**0.5]).double()
    )


def test_band_phases_lower_the_peak():
    dt = 4e-6
    b1 = mr.design.slr(0.3, duration=3e-3, dt=dt, time_bandwidth=4.0)
    single = float(b1.abs().max())
    peaks = {}
    for schedule in (None, "quadratic", "wong", "malik"):
        pulse, _, _ = mr.design.multiband(b1, dt, 8, 1500.0, phases=schedule)
        peaks[schedule] = float(pulse.abs().max()) / single
    # 7.3 times the single band's peak in phase; 3.9, 3.2 and 4.0 with phases.
    assert peaks[None] > 7.0
    assert peaks["wong"] < peaks["quadratic"] < 4.0 and peaks["malik"] < 4.1
    # Malik's phases are Hermitian: with symmetric bands the modulation is real.
    pulse, _, _ = mr.design.multiband(
        b1.real.to(torch.complex128), dt, 5, 1500.0, phases="malik"
    )
    assert float(pulse.imag.abs().max()) < 1e-12 * float(pulse.abs().max())
    assert mr.design.band_phases(4, "malik").tolist() == [0.0, math.pi, math.pi, 0.0]
    with pytest.raises(ValueError, match="tabulated for 3 to 16"):
        mr.design.band_phases(2, "wong")
    with pytest.raises(ValueError, match="one value per band"):
        mr.design.band_phases(3, "other")
    with pytest.raises(ValueError, match="positive spacing"):
        mr.design.multiband(b1, dt, 2, 0.0)
    with pytest.raises(ValueError, match="one per band"):
        mr.design.multiband(b1, dt, 3, 1000.0, sideband_power=[1.0, 1.0])


def test_multiband_is_pypulseqpps():
    pytest.importorskip("pypulseqpp")
    from pypulseqpp import _rf_pulses

    dt = 4e-6
    b1 = mr.design.slr(0.3, duration=3e-3, dt=dt, time_bandwidth=4.0)
    time = (torch.arange(750, dtype=torch.float64) + 0.5) * dt
    for bands, phases, power in ((2, None, 1.0), (5, "wong", 0.5), (6, "malik", 1.0)):
        offsets = torch.as_tensor(_rf_pulses._band_offsets(bands, 1500.0))
        weights = torch.as_tensor(_rf_pulses._band_weights(bands, power, phases))
        turns = torch.exp(2j * math.pi * offsets[:, None] * time)
        theirs = b1 * (weights[:, None] * turns).sum(dim=0)
        ours, at, by = mr.design.multiband(
            b1, dt, bands, 1500.0, sideband_power=power, phases=phases
        )
        assert torch.allclose(ours, theirs, rtol=1e-12, atol=1e-20)
        assert torch.equal(at, offsets) and torch.allclose(by, weights)


def test_hyperbolic_secant_inverts_whatever_the_b1():
    dt = 4e-6
    b1 = mr.design.adiabatic("hypsec", duration=10e-3, dt=dt)
    assert b1.shape == (2500,)
    # The sweep covers mu * beta / pi = 1.25 kHz; well inside it, Mz is
    # inverted, and half as much B1 again changes nothing.
    freqs = torch.linspace(-400.0, 400.0, 9, dtype=torch.float64)
    for scale in (1.0, 1.5, 2.0):
        alpha, beta = spinors(scale * b1, dt, freqs)
        assert float((alpha.abs() ** 2 - beta.abs() ** 2).max()) < -0.98
    # Far outside the sweep nothing happens.
    alpha, beta = spinors(b1, dt, torch.tensor([4000.0], dtype=torch.float64))
    assert float(alpha.abs() ** 2 - beta.abs() ** 2) > 0.99
    with pytest.raises(ValueError, match="'hypsec', 'wurst', 'bir4' or 'goia_wurst'"):
        mr.design.adiabatic("other", duration=10e-3)
    with pytest.raises(ValueError, match="eight samples"):
        mr.design.adiabatic("hypsec", duration=20e-6, dt=4e-6)


def test_bir4_turns_by_its_flip_over_a_range_of_b1():
    dt = 4e-6
    b1 = mr.design.adiabatic(
        "bir4", duration=6e-3, dt=dt, flip=math.pi / 2.0, bandwidth=20e3
    )
    on_resonance = torch.zeros(1, dtype=torch.float64)
    for scale in (1.0, 1.5, 2.0):
        alpha, beta = spinors(scale * b1, dt, on_resonance)
        assert float((2.0 * alpha.conj() * beta).abs()) > 0.98


def test_adiabatic_pulses_are_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    cases = (
        ("hypsec", {"duration": 10e-3}, {}),
        ("hypsec", {"duration": 8.002e-3, "beta": 600.0, "mu": 6.0}, {}),
        ("wurst", {"duration": 5e-3, "bandwidth": 20e3, "n_fac": 20}, {}),
        ("bir4", {"duration": 6e-3, "bandwidth": 10e3, "beta": 6.0}, {"flip": 1.0}),
    )
    for kind, shared, ours in cases:
        theirs = dict(shared)
        if "flip" in ours:
            theirs["flip_angle"] = ours["flip"]
        event = pp.make_adiabatic_pulse(kind, dwell=4e-6, adiabaticity=5, **theirs)
        b1 = mr.design.adiabatic(kind, dt=4e-6, adiabaticity=5, **shared, **ours)
        reference = torch.as_tensor(event.signal) / mr.design.GAMMA
        assert torch.allclose(b1, reference, rtol=1e-11, atol=1e-18)
    event, _, _ = pp.make_adiabatic_pulse(
        "goia_wurst",
        bandwidth=10e3,
        duration=5e-3,
        dwell=4e-6,
        return_gz=True,
        slice_thickness=0.01,
    )
    b1, gradient = mr.design.adiabatic(
        "goia_wurst", bandwidth=10e3, duration=5e-3, dt=4e-6
    )
    reference = torch.as_tensor(event.signal) / mr.design.GAMMA
    assert torch.allclose(b1, reference, rtol=1e-11, atol=1e-18)
    # The gradient dips to a tenth of its peak at the pulse's centre.
    assert float(gradient.max()) == 1.0
    assert float(gradient.min()) == pytest.approx(0.1, abs=1e-12)
    down, up = pp.make_half_passages(4e-3)
    ours_down, ours_up = mr.design.half_passages(4e-3)
    reference = torch.as_tensor(down.signal) / mr.design.GAMMA
    assert torch.allclose(ours_down, reference, rtol=1e-11, atol=1e-18)
    reference = torch.as_tensor(up.signal) / mr.design.GAMMA
    assert torch.allclose(ours_up, reference, rtol=1e-11, atol=1e-18)


def test_half_passages_mirror_each_other():
    down, up = mr.design.half_passages(4e-3)
    assert down.shape == (400,) and torch.equal(up, down.flip(0).conj())
    # The first one brings +z into the transverse plane, at 1 and 1.5 times
    # the amplitude alike.
    for scale in (1.0, 1.5):
        alpha, beta = spinors(scale * down, 10e-6, torch.zeros(1, dtype=torch.float64))
        assert float((2.0 * alpha.conj() * beta).abs()) > 0.97
    with pytest.raises(ValueError, match="'hypsec' or 'wurst'"):
        mr.design.half_passages(4e-3, kind="bir4")


def test_b1_selective_pulse_excites_a_band_of_b1():
    dt = 4e-6
    b1 = mr.design.b1_selective(0.5, 10e-6, dt=dt)
    # Constant amplitude: the frequency does the selecting.
    assert torch.allclose(b1.abs(), torch.full((len(b1),), 10e-6, dtype=torch.float64))
    on_resonance = torch.zeros(1, dtype=torch.float64)
    excited = {}
    for scale in (0.6, 0.8, 0.95, 1.0, 1.05, 1.2, 1.4):
        alpha, beta = spinors(scale * b1, dt, on_resonance)
        excited[scale] = float((2.0 * alpha.conj() * beta).abs())
    # The band is 0.9 to 1.1 of the nominal B1: sin(0.5) = 0.479 inside.
    for scale in (0.95, 1.0, 1.05):
        assert excited[scale] == pytest.approx(math.sin(0.5), abs=0.02)
    for scale in (0.6, 0.8, 1.2, 1.4):
        assert excited[scale] < 0.003
    with pytest.raises(ValueError, match="above zero B1"):
        mr.design.b1_selective(0.5, 10e-6, center=0.1, width=0.3)


def test_b1_selective_sub_bands_carry_their_signs():
    dt = 4e-6
    on_resonance = torch.zeros(1, dtype=torch.float64)

    def left(b1, scale):
        alpha, beta = spinors(scale * b1, dt, on_resonance)
        return complex(2.0 * alpha.conj() * beta)

    def opposite(first, second):
        return abs(abs(cmath.phase(first / second)) - math.pi) < 0.25

    def alike(first, second):
        return abs(cmath.phase(first / second)) < 0.25

    # gSlider along B1: the band 0.75 to 1.25 in two halves, the lower one
    # at 180 degrees to the upper.
    b1 = mr.design.b1_gslider(0.5, 10e-6, 2, 0, dt=dt)
    assert torch.allclose(b1.abs(), torch.full((len(b1),), 10e-6, dtype=torch.float64))
    low, high = left(b1, 0.875), left(b1, 1.125)
    assert abs(low) == pytest.approx(math.sin(0.5), abs=0.02)
    assert abs(high) == pytest.approx(math.sin(0.5), abs=0.02)
    assert opposite(low, high)
    assert abs(left(b1, 0.5)) < 0.005 and abs(left(b1, 1.5)) < 0.005
    # Hadamard along B1: row 0 is the plain band 0.5 to 1.5, row 1 signs its
    # halves + and -.
    plain = mr.design.b1_hadamard(0.5, 10e-6, 2, 0, dt=dt)
    signed = mr.design.b1_hadamard(0.5, 10e-6, 2, 1, dt=dt)
    assert alike(left(plain, 0.75), left(plain, 1.25))
    assert opposite(left(signed, 0.75), left(signed, 1.25))
    for pulse in (plain, signed):
        for scale in (0.75, 1.25):
            assert abs(left(pulse, scale)) == pytest.approx(math.sin(0.5), abs=0.02)
        assert abs(left(pulse, 0.3)) < 0.005 and abs(left(pulse, 1.7)) < 0.005
    with pytest.raises(ValueError, match="sub-slice lies in"):
        mr.design.b1_gslider(0.5, 10e-6, 2, 2)
    with pytest.raises(ValueError, match="power of two"):
        mr.design.b1_hadamard(0.5, 10e-6, 3, 0)
    with pytest.raises(ValueError, match="row lies in"):
        mr.design.b1_hadamard(0.5, 10e-6, 4, 4)
    with pytest.raises(ValueError, match="above zero B1"):
        mr.design.b1_gslider(0.5, 10e-6, 2, 0, center=0.2, width=0.5)


def test_bloch_siegert_pulse_leaves_mz_and_phases_by_b1_squared():
    dt = 4e-6
    plus = mr.design.bloch_siegert(10e-6, 6e-3, dt=dt)
    minus = mr.design.bloch_siegert(10e-6, 6e-3, dt=dt, frequency_sign=-1)
    assert plus.shape == (1500,) and torch.equal(minus, plus.conj())
    on_resonance = torch.zeros(1, dtype=torch.float64)
    phases = []
    for scale in (0.2, 0.4, 1.0):
        alpha, beta = spinors(scale * plus, dt, on_resonance)
        # Nothing is tipped.
        assert float(beta.abs()) < 0.02
        # Transverse magnetisation is turned by the phase of alpha squared.
        phases.append(float(torch.angle(alpha**2)))
    # 0.146 and 0.58 rad: four times the phase at twice the B1.  (At the
    # full amplitude it is 3.4 rad, past the wrap.)
    assert phases[0] == pytest.approx(0.146, abs=0.005)
    assert phases[0] / phases[1] == pytest.approx(0.25, abs=0.01)
    with pytest.raises(ValueError, match="reaches resonance"):
        mr.design.bloch_siegert(80e-6, 6e-3, dt=dt)


def test_b1_pulses_are_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    event = pp.make_b1_selective_pulse(
        flip_angle=math.pi / 2.0,
        amplitude=15e-6,
        passband_center=1.2,
        passband_width=0.3,
        time_bw_product=6.0,
        pulse_type="ex",
        dwell=2e-6,
    )
    b1 = mr.design.b1_selective(
        math.pi / 2.0,
        15e-6,
        center=1.2,
        width=0.3,
        time_bandwidth=6.0,
        kind="ex",
        dt=2e-6,
    )
    reference = torch.as_tensor(event.signal) / mr.design.GAMMA
    assert torch.allclose(b1, reference, rtol=1e-11, atol=1e-18)
    event = pp.make_bloch_siegert_pulse(10e-6, 6e-3, dwell=4e-6, frequency_sign=-1)
    b1 = mr.design.bloch_siegert(10e-6, 6e-3, dt=4e-6, frequency_sign=-1)
    reference = torch.as_tensor(event.signal) / mr.design.GAMMA
    assert torch.allclose(b1, reference, rtol=1e-11, atol=1e-18)
    from pypulseqpp import _b1_pulses

    for subslices, subslice in ((2, 0), (3, 1), (5, 4)):
        event = _b1_pulses._b1_gslider_pulse(
            0.6,
            12e-6,
            subslices,
            subslice,
            subslice_phase=2.0,
            passband_center=1.2,
            passband_width=0.4,
            time_bw_product=16.0,
            pulse_type="ex",
            dwell=4e-6,
        )
        b1 = mr.design.b1_gslider(
            0.6,
            12e-6,
            subslices,
            subslice,
            subslice_phase=2.0,
            center=1.2,
            width=0.4,
            time_bandwidth=16.0,
            kind="ex",
            dt=4e-6,
        )
        reference = torch.as_tensor(event.signal) / mr.design.GAMMA
        assert torch.allclose(b1, reference, rtol=1e-11, atol=1e-18)
    for order, row in ((1, 0), (2, 1), (4, 2), (8, 5)):
        event = _b1_pulses._b1_hadamard_pulse(0.6, 12e-6, order, row, dwell=4e-6)
        b1 = mr.design.b1_hadamard(0.6, 12e-6, order, row, dt=4e-6)
        reference = torch.as_tensor(event.signal) / mr.design.GAMMA
        assert torch.allclose(b1, reference, rtol=1e-11, atol=1e-18)


def steady(train, T1, T2, states=8):
    """The samples of a train that repeats forever, (samples, tissues)."""
    sequence = mr.EPGSequence(train, states=states, repetitions="auto")
    return sequence(torch.as_tensor(T1), torch.as_tensor(T2)).abs()


def test_tune_finds_the_ernst_angle():
    repetition, echo = 10e-3, 2e-3

    def score(p):
        train = mr.Train().pulse(p["flip"]).wait(echo).sample()
        return steady(train.wait(repetition - echo).spoil(), [1000.0], [80.0]).sum()

    best = mr.design.tune(score, {"flip": math.radians(40.0)}, {"flip": (0.0, 1.5)})
    e1 = math.exp(-repetition / 1.0)
    ernst = math.acos(e1)
    assert float(best.values["flip"]) == pytest.approx(ernst, abs=math.radians(0.05))
    signal = math.sin(ernst) * (1 - e1) / (1 - e1 * math.cos(ernst))
    assert best.score == pytest.approx(signal * math.exp(-echo / 0.08), rel=1e-4)
    assert best.improved and best.feasible and best.before < 0.5 * best.score
    assert best.limits == {} and best.steps == 200


def test_tune_finds_the_best_balanced_flip():
    half = 2.5e-3

    def score(p):
        train = mr.Train().pulse(p["flip"], 0.0).wait(half).sample().wait(half)
        train.pulse(p["flip"], math.pi).wait(half).sample(math.pi).wait(half)
        return steady(train, [1000.0], [80.0]).mean()

    best = mr.design.tune(score, {"flip": math.radians(20.0)}, {"flip": (0.0, 1.5)})
    e1, e2 = math.exp(-2 * half / 1.0), math.exp(-2 * half / 0.08)
    flip = math.acos((e1 - e2) / (1 - e1 * e2))
    assert float(best.values["flip"]) == pytest.approx(flip, abs=math.radians(0.05))
    signal = (1 - e1) * math.sin(flip) / (1 - (e1 - e2) * math.cos(flip) - e1 * e2)
    assert best.score == pytest.approx(signal * math.sqrt(e2), rel=1e-4)


def test_tune_two_numbers_under_a_limit():
    # The contrast of two tissues per square root of time, by the flip angle
    # and the repetition time of a spoiled gradient echo, against the formula
    # on a grid; then with a limit on the pulse's power, which binds.
    echo, tissues = 2e-3, ((0.8, 0.07), (1.3, 0.1))

    def score(p):
        train = mr.Train().pulse(p["flip"]).wait(echo).sample()
        train.wait(p["tr"] - echo).spoil()
        signal = steady(train, [800.0, 1300.0], [70.0, 100.0])[0]
        return (signal[0] - signal[1]) / torch.sqrt(p["tr"])

    def formula(flip, tr):
        signal = []
        for t1, t2 in tissues:
            e1 = torch.exp(-tr / t1)
            steady_state = torch.sin(flip) * (1 - e1) / (1 - e1 * torch.cos(flip))
            signal.append(steady_state * math.exp(-echo / t2))
        return (signal[0] - signal[1]) / torch.sqrt(tr)

    low, high = math.radians(1.0), math.pi / 2.0
    flip, tr = torch.meshgrid(
        torch.linspace(low, high, 891, dtype=torch.float64),
        torch.linspace(5e-3, 50e-3, 451, dtype=torch.float64),
        indexing="ij",
    )
    grid = formula(flip, tr)
    start = {"flip": math.radians(8.0), "tr": 20e-3}
    bounds = {"flip": (low, high), "tr": (5e-3, 50e-3)}
    free = mr.design.tune(score, start, bounds)
    assert free.score == pytest.approx(float(grid.max()), rel=2e-4)
    assert free.score == pytest.approx(float(formula(**free.values)), rel=1e-4)
    assert free.score > 2.0 * free.before

    cap = math.radians(12.0) ** 2 / 10e-3  # a 12 degree pulse every 10 ms
    held = mr.design.tune(
        score, start, bounds, limits={"power": lambda p: p["flip"] ** 2 / p["tr"] / cap}
    )
    allowed = grid[flip**2 / tr <= cap].max()
    assert 0.99 < held.limits["power"] <= 1.0 and held.feasible and held.improved
    assert 0.995 * float(allowed) < held.score <= float(allowed) * (1 + 1e-4)
    assert held.score < free.score


def test_tune_a_refocusing_train_under_a_power_limit():
    # 16 refocusing angles for the highest mean echo at 35 % of the power of
    # 180 degree pulses: more signal than the constant train of that power.
    count, spacing, repetition = 16, 8e-3, 2.0

    def echoes(flips):
        train = mr.Train().pulse(math.pi / 2.0, 0.0)
        for k in range(count):
            train.wait(spacing / 2).dephase().pulse(flips[k], math.pi / 2.0)
            train.dephase().wait(spacing / 2).sample(math.pi / 2.0)
        train.wait(repetition - count * spacing)
        return steady(train, [1000.0], [100.0], states=count + 2)[:, 0]

    budget = 0.35 * count * math.pi**2
    constant = torch.full((count,), math.sqrt(budget / count), dtype=torch.float64)
    with torch.no_grad():
        flat = float(echoes(constant).mean())
        full = float(echoes(torch.full((count,), math.pi)).mean())
    best = mr.design.tune(
        lambda p: echoes(p["flips"]).mean(),
        {"flips": 0.98 * constant},
        {"flips": (math.radians(20.0), math.pi)},
        limits={"power": lambda p: (p["flips"] ** 2).sum() / budget},
    )
    assert best.values["flips"].shape == (count,)
    assert 0.99 < best.limits["power"] <= 1.0
    assert best.score > 1.1 * flat and best.score > 0.97 * full
    # The known shape: a high first angle, a dip, and a rise to the end.
    flips = best.values["flips"]
    assert int(flips.argmax()) == 0 and float(flips[2:5].max()) < float(
        flips[-3:].min()
    )


def test_tune_from_several_starts():
    # Two optima, the lower one next to the start.
    def score(p):
        x = p["x"]
        return torch.exp(-((x - 0.2) ** 2) / 0.005) + 2 * torch.exp(
            -((x - 0.8) ** 2) / 0.005
        )

    one = mr.design.tune(score, {"x": 0.25}, {"x": (0.0, 1.0)}, step=0.005)
    assert float(one.values["x"]) == pytest.approx(0.2, abs=2e-3)
    assert one.start == 0 and one.steps == 200
    several = mr.design.tune(
        score, {"x": 0.25}, {"x": (0.0, 1.0)}, step=0.005, starts=4
    )
    assert float(several.values["x"]) == pytest.approx(0.8, abs=2e-3)
    assert several.score == pytest.approx(2.0, abs=1e-3)
    assert several.start > 0 and several.steps == 800 and several.improved
    # The same again, each descent ending once it has stopped rising.
    patient = mr.design.tune(
        score, {"x": 0.25}, {"x": (0.0, 1.0)}, step=0.005, starts=4, patience=20
    )
    assert float(patient.values["x"]) == pytest.approx(0.8, abs=2e-3)
    assert patient.steps < 600

    # Starts spread over the bounds of every number, whatever its shape.
    def both(p):
        return score({"x": p["x"]}) + score({"x": p["y"]}).sum()

    wide = mr.design.tune(
        both,
        {"x": 0.25, "y": torch.tensor([0.25, 0.3])},
        {"x": (0.0, 1.0), "y": (0.0, 1.0)},
        step=0.005,
        starts=16,
    )
    assert wide.score > 3.9
    with pytest.raises(ValueError, match="starts is at least 1"):
        mr.design.tune(score, {"x": 0.25}, {"x": (0.0, 1.0)}, starts=0)


def test_tune_the_phase_increment_of_rf_spoiling():
    # How far a spoiled gradient echo is from ideal spoiling depends on the
    # phase increment with many optima; the descent from 117 degrees finds
    # the one next to it, several starts a better one.
    T1 = torch.tensor([600.0, 900.0, 1200.0, 1600.0])
    T2 = torch.tensor([40.0, 70.0, 100.0, 150.0])
    TR, TE, flip, repetitions = 10e-3, 3e-3, math.radians(20.0), 200
    decay = torch.exp(-TR * 1e3 / T1)
    ideal = math.sin(flip) * (1 - decay) / (1 - math.cos(flip) * decay)
    ideal = ideal * torch.exp(-TE * 1e3 / T2)

    def score(p):
        train = mr.Train()
        for index in range(repetitions):
            phase = 0.5 * index * (index + 1) * p["increment"]
            train.pulse(flip, phase).wait(TE)
            if index >= repetitions - 20:
                train.sample(phase)
            train.wait(TR - TE).dephase()
        signal = mr.EPGSequence(train, states=24)(T1, T2).abs()
        return -((signal - ideal) / ideal).pow(2).mean().sqrt()

    settings = {"iters": 80, "step": 0.002, "patience": 20}
    start, bounds = {"increment": math.radians(117.0)}, {"increment": (0.0, math.pi)}
    near = mr.design.tune(score, start, bounds, **settings)
    assert near.improved and near.start == 0
    assert abs(math.degrees(float(near.values["increment"])) - 117.0) < 3.0
    far = mr.design.tune(score, start, bounds, starts=6, **settings)
    assert far.score > near.score and far.start > 0
    assert -far.score < 0.5 * -near.score


def test_tune_a_whole_number_with_a_flip():
    # How many echoes after each pulse of a spoiled gradient echo, and the
    # flip, for the T1 contrast of two tissues per square root of time, over
    # all echoes together.  Every echo adds signal and lengthens the
    # repetition; the formula on a grid of flips gives the best count.
    dead, gap, tissues = 10e-3, 5e-3, ((0.8, 0.03), (1.3, 0.03))

    def score(p):
        echoes = int(p["echoes"])
        assert p["echoes"].dtype == torch.int64
        train = mr.Train().pulse(p["flip"])
        for _ in range(echoes):
            train.wait(gap).sample()
        signal = steady(
            train.wait(dead).spoil(),
            [1e3 * t1 for t1, _ in tissues],
            [1e3 * t2 for _, t2 in tissues],
        )
        contrast = (signal[:, 0] - signal[:, 1]).pow(2).sum().sqrt()
        return contrast / math.sqrt(dead + echoes * gap)

    flips = torch.linspace(0.0, 1.5, 15001, dtype=torch.float64)

    def known(echoes):
        repetition, total = dead + echoes * gap, 0.0
        for k in range(1, echoes + 1):
            apart = 0.0
            for sign, (t1, t2) in zip((1.0, -1.0), tissues, strict=True):
                e1 = math.exp(-repetition / t1)
                height = torch.sin(flips) * (1 - e1) / (1 - e1 * torch.cos(flips))
                apart = apart + sign * height * math.exp(-k * gap / t2)
            total = total + apart**2
        per_time = total.sqrt() / math.sqrt(repetition)
        return float(per_time.max()), float(flips[per_time.argmax()])

    best_count = max(range(1, 41), key=lambda n: known(n)[0])
    assert best_count == 20
    start = {"flip": 0.3, "echoes": 3}
    bounds = {"flip": (0.0, 1.5), "echoes": (1, 40)}
    best = mr.design.tune(
        score, start, bounds, whole=("echoes",), tries=12, patience=20
    )
    # The optimum is flat (19 and 21 echoes are 3e-5 under 20).
    assert abs(int(best.values["echoes"]) - 20) <= 1
    assert best.values["echoes"].dtype == torch.int64
    assert best.score == pytest.approx(known(20)[0], rel=5e-5)
    assert float(best.values["flip"]) == pytest.approx(known(20)[1], abs=5e-3)
    assert best.improved and best.feasible and 1 < best.tried <= 12
    # With a limit on the repetition time the count ends against it.
    held = mr.design.tune(
        score,
        start,
        bounds,
        whole="echoes",
        tries=12,
        patience=20,
        limits={"time": lambda p: (dead + p["echoes"] * gap) / 62e-3},
    )
    assert int(held.values["echoes"]) == 10 and held.feasible
    assert held.score == pytest.approx(known(10)[0], rel=5e-5)
    assert held.limits["time"] == pytest.approx(60 / 62)


def test_ready_made_scores_find_the_known_optima():
    # The Ernst angle, from a description of the sequence alone.
    repetition, echo = 10e-3, 2e-3

    def spoiled(p):
        train = mr.Train().pulse(p["flip"]).wait(echo).sample()
        return train.wait(p.get("tr", repetition) - echo).spoil()

    score = mr.design.signal_score(spoiled, 1000.0, 80.0, states=8)
    best = mr.design.tune(score, {"flip": math.radians(40.0)}, {"flip": (0.0, 1.5)})
    e1 = math.exp(-repetition / 1.0)
    ernst = math.acos(e1)
    assert float(best.values["flip"]) == pytest.approx(ernst, abs=math.radians(0.05))
    signal = math.sin(ernst) * (1 - e1) / (1 - e1 * math.cos(ernst))
    assert best.score == pytest.approx(signal * math.exp(-echo / 0.08), rel=1e-4)

    # The contrast of two tissues per square root of time, by the flip and
    # the repetition time, against the formula on a grid.
    tissues = ((0.8, 0.07), (1.3, 0.1))

    def formula(flip, tr):
        signal = []
        for t1, t2 in tissues:
            e1 = torch.exp(-tr / t1)
            steady_state = torch.sin(flip) * (1 - e1) / (1 - e1 * torch.cos(flip))
            signal.append(steady_state * math.exp(-echo / t2))
        return (signal[0] - signal[1]) / torch.sqrt(tr)

    low, high = math.radians(1.0), math.pi / 2.0
    flip, tr = torch.meshgrid(
        torch.linspace(low, high, 891, dtype=torch.float64),
        torch.linspace(5e-3, 50e-3, 451, dtype=torch.float64),
        indexing="ij",
    )
    score = mr.design.contrast_score(
        spoiled, [800.0, 1300.0], [70.0, 100.0], per_time=True, states=8
    )
    best = mr.design.tune(
        score,
        {"flip": math.radians(8.0), "tr": 20e-3},
        {"flip": (low, high), "tr": (5e-3, 50e-3)},
    )
    assert best.score == pytest.approx(float(formula(flip, tr).max()), rel=2e-4)
    assert best.score == pytest.approx(float(formula(**best.values)), rel=1e-4)
    assert best.score > 2.0 * best.before


def test_ready_made_scores_are_the_simulation_combined():
    gap, dead = 5e-3, 10e-3

    def number(tensor):
        return float(tensor.detach())

    T1, T2 = torch.tensor([800.0, 1300.0]), torch.tensor([30.0, 60.0])

    def echoes(p):
        train = mr.Train().pulse(p["flip"])
        for _ in range(int(p.get("echoes", 3))):
            train.wait(gap).sample()
        return train.wait(p["dead"]).spoil()

    numbers = {
        "flip": torch.tensor(0.4, dtype=torch.float64, requires_grad=True),
        "dead": torch.tensor(dead, dtype=torch.float64, requires_grad=True),
    }
    played = steady(echoes(numbers), T1, T2, states=10)  # (3 echoes, 2 tissues)
    duration = numbers["dead"] + 3 * gap
    assert number(mr.design.train_duration(echoes(numbers))) == pytest.approx(25e-3)
    for combine, heights in (
        ("mean", played.mean(dim=0)),
        ("rss", played.pow(2).sum(dim=0).sqrt()),
        ("min", played.min(dim=0).values),
    ):
        score = mr.design.signal_score(echoes, T1, T2, combine=combine)
        assert number(score(numbers)) == pytest.approx(number(heights.mean()), rel=1e-6)
    per_time = mr.design.signal_score(echoes, T1, T2, per_time=True)(numbers)
    assert number(per_time) == pytest.approx(
        number(played.mean() / duration.sqrt()), rel=1e-6
    )
    # The time has its gradient: by the dead time, the signal's own and the
    # square root's.
    (slope,) = torch.autograd.grad(per_time, numbers["dead"])
    (known,) = torch.autograd.grad(played.mean() / duration.sqrt(), numbers["dead"])
    assert (
        number(slope) == pytest.approx(number(known), rel=1e-5) and number(slope) != 0
    )

    apart = played[:, 0] - played[:, 1]
    contrast = mr.design.contrast_score(echoes, T1, T2)
    assert number(contrast(numbers)) == pytest.approx(number(apart.norm()), rel=1e-6)
    weakest = mr.design.contrast_score(echoes, T1, T2, combine="min")
    assert number(weakest(numbers)) == pytest.approx(
        number(apart.abs().min()), rel=1e-6
    )
    # A whole number arrives as tune gives it.
    five = {**numbers, "echoes": torch.tensor(5)}
    more = steady(echoes(five), T1, T2, states=10)
    assert number(contrast(five)) == pytest.approx(
        number((more[:, 0] - more[:, 1]).norm()), rel=1e-6
    )
    # One T2 for both tissues, and a B1 for the simulation.
    shared = mr.design.contrast_score(echoes, T1, 40.0, B1=torch.tensor(0.8))
    low = {**numbers, "flip": 0.8 * numbers["flip"]}
    both = steady(echoes(low), T1, torch.tensor([40.0, 40.0]), states=10)
    assert number(shared(numbers)) == pytest.approx(
        number((both[:, 0] - both[:, 1]).norm()), rel=1e-5
    )

    # A sequence made by the caller is simulated as it is: here an inversion
    # recovery read once, where one tissue is inverted and the other not.
    def inverted(p):
        train = mr.Train().invert().wait(p["delay"]).pulse(math.pi / 2).wait(gap)
        return mr.EPGSequence(train.sample(), states=4)

    at = {"delay": torch.tensor(0.7, dtype=torch.float64, requires_grad=True)}
    signal = inverted(at)(T1, T2)[0]
    assert number(signal[0].abs()) > 0.1 and number(signal[1].abs()) > 0.1
    assert number((signal[0] / signal[1]).real) < 0  # opposite signs
    complex_ = mr.design.contrast_score(inverted, T1, T2)(at)
    shown = mr.design.contrast_score(inverted, T1, T2, magnitude=True)(at)
    assert number(complex_) == pytest.approx(number((signal[0] - signal[1]).abs()))
    assert number(shown) == pytest.approx(
        number((signal[0].abs() - signal[1].abs()).abs())
    )
    assert number(shown) < 0.5 * number(complex_)

    with pytest.raises(ValueError, match="between two tissues"):
        mr.design.contrast_score(echoes, [800.0, 1000.0, 1300.0], 40.0)
    with pytest.raises(ValueError, match="between two tissues"):
        mr.design.contrast_score(echoes, 800.0, 40.0)
    with pytest.raises(ValueError, match="combine is one of"):
        mr.design.signal_score(echoes, 800.0, 40.0, combine="sum")
    with pytest.raises(TypeError, match="function of the tuned numbers"):
        mr.design.signal_score(echoes(numbers), 800.0, 40.0)
    with pytest.raises(TypeError, match="mr.Train or a mr.EPGSequence, not float"):
        mr.design.signal_score(lambda p: 1.0, 800.0, 40.0)(numbers)


def test_tune_whole_numbers_alone_and_what_is_refused():
    def score(p):
        return -float((p["n"] - torch.tensor([3, 11])).pow(2).sum())

    # Few settings: all are tried.
    start, bounds = {"n": torch.tensor([0, 0])}, {"n": (0, 6)}
    best = mr.design.tune(score, start, {"n": (0, 6)}, whole=["n"])
    assert best.values["n"].tolist() == [3, 6] and best.tried == 49
    assert best.steps == 0 and best.score == -25.0 and best.before == -130.0
    # Many: searched by steps.
    best = mr.design.tune(score, start, {"n": (0, 200)}, whole=["n"])
    assert best.values["n"].tolist() == [3, 11] and best.tried <= 64
    with pytest.raises(ValueError, match="m is not among"):
        mr.design.tune(score, start, bounds, whole=["m"])
    with pytest.raises(ValueError, match="whole numbers"):
        mr.design.tune(score, {"n": 1.5}, bounds, whole=["n"])
    with pytest.raises(ValueError, match="whole numbers"):
        mr.design.tune(score, {"n": 1}, {"n": (0.5, 6)}, whole=["n"])
    with pytest.raises(ValueError, match="outside of its bounds"):
        mr.design.tune(score, {"n": 9}, bounds, whole=["n"])


def test_what_tune_keeps_and_refuses():
    bounds = {"x": (0.0, 1.0)}

    def score(p):
        return -((p["x"] - 0.3) ** 2).sum()

    # At the optimum already: the start is returned.
    best = mr.design.tune(score, {"x": 0.3}, bounds, iters=20)
    assert float(best.values["x"]) == 0.3 and not best.improved and best.feasible
    # A limit that nothing holds: the start, marked as not feasible.
    best = mr.design.tune(
        score, {"x": 0.9}, bounds, limits={"never": lambda p: p["x"] + 2.0}, iters=20
    )
    assert float(best.values["x"]) == 0.9 and not best.feasible and not best.improved
    assert best.limits["never"] == pytest.approx(2.9)
    # A start over a limit that can be held: the result holds it.
    best = mr.design.tune(
        score, {"x": 0.9}, bounds, limits={"cap": lambda p: p["x"] / 0.6}
    )
    assert best.feasible and best.limits["cap"] <= 1.0
    # Bounds are never left.
    best = mr.design.tune(
        lambda p: p["x"].sum(), {"x": torch.tensor([0.2, 0.9])}, bounds
    )
    assert float(best.values["x"].max()) <= 1.0 and float(best.values["x"].min()) > 0.9
    with pytest.raises(ValueError, match="no bounds for y"):
        mr.design.tune(score, {"x": 0.3, "y": 1.0}, bounds)
    with pytest.raises(ValueError, match="outside of its bounds"):
        mr.design.tune(score, {"x": 1.3}, bounds)
    with pytest.raises(ValueError, match="high above low"):
        mr.design.tune(score, {"x": 0.3}, {"x": (1.0, 0.0)})
    with pytest.raises(ValueError, match="one real number"):
        mr.design.tune(lambda p: p["x"] * torch.ones(2), {"x": 0.3}, bounds)
    with pytest.raises(ValueError, match="nothing to tune"):
        mr.design.tune(score, {}, {})


def test_spectral_spatial_excites_a_slice_within_a_band():
    flip, dt = math.radians(30.0), 2e-6
    pulse = mr.design.spectral_spatial(
        flip,
        10e-3,
        300.0,
        max_grad=40e-3,
        max_slew=180.0,
        subpulses=12,
        dt=dt,
        grad_dt=20e-6,
    )
    samples = len(pulse.b1)
    assert samples == 12 * 420 and pulse.gradient.shape == (samples,)
    area = 2.0 * math.pi * mr.design.GAMMA * float(pulse.b1.sum().abs()) * dt
    assert area == pytest.approx(flip, rel=1e-12)
    # Lobes of alternating sign within the limits; an even number after the
    # centre leaves nothing to rephase.
    lobes = pulse.gradient.reshape(12, 420)
    assert bool((lobes[0::2] > 0).all()) and bool((lobes[1::2] < 0).all())
    assert float(pulse.gradient.abs().max()) <= 40e-3
    steepest = (pulse.amplitudes.diff() / pulse.times.diff()).abs().max()
    assert float(steepest) <= 180.0 * (1 + 1e-9)
    assert pulse.rephase_area == 0.0

    def transverse(positions, hertz):
        a, b = mr.spinors(
            pulse.b1,
            dt,
            gradient=pulse.gradient,
            positions=positions,
            off_resonance=hertz,
        )
        return (2.0 * (a * b).conj()).abs()

    # At the slice's centre: the flip on resonance, half of it at the band's
    # edges, nothing from 300 to 700 Hz, and the band again at one over the
    # time between subpulses (1190 Hz).
    hertz = torch.tensor(
        [0.0, 150.0, -150.0, 300.0, -440.0, 700.0, 1.0 / (420 * dt)],
        dtype=torch.float64,
    )
    centre = transverse(torch.zeros(len(hertz), dtype=torch.float64), hertz)
    assert float(centre[0]) == pytest.approx(math.sin(flip), abs=2e-3)
    assert 0.5 < float(centre[1]) / float(centre[0]) < 0.65
    assert float(centre[2]) == pytest.approx(float(centre[1]), rel=1e-6)
    assert float(centre[3:6].max()) < 0.01
    assert float(centre[6]) == pytest.approx(float(centre[0]), abs=5e-3)
    # Across the slice on resonance: 10 mm wide, nothing outside.
    z = torch.linspace(-15e-3, 15e-3, 301, dtype=torch.float64)
    profile = transverse(z, torch.zeros(301, dtype=torch.float64))
    inside = z[profile > 0.5 * profile.max()]
    assert 1e3 * float(inside.max() - inside.min()) == pytest.approx(10.0, abs=0.6)
    assert float(profile[z.abs() > 7.5e-3].max()) < 0.01
    # Off the band nothing is excited anywhere along the slice axis that
    # compares: 6 % at the fat frequency of 3 T.
    fat = transverse(z, torch.full((301,), -440.0, dtype=torch.float64))
    assert float(fat.max()) < 0.07


def test_spectral_spatial_timing_and_what_it_refuses():
    limits = dict(max_grad=40e-3, max_slew=180.0, dt=2e-6, grad_dt=20e-6)
    # An odd number of lobes after the centre leaves one lobe to rephase, and
    # an odd count is rounded up.
    ten = mr.design.spectral_spatial(0.5, 5e-3, 300.0, subpulses=9, **limits)
    lobe = float(ten.times[3])
    assert len(ten.b1) == 10 * round(lobe / 2e-6)
    one = float(ten.gradient[: round(lobe / 2e-6)].sum()) * 2e-6
    assert ten.rephase_area == pytest.approx(one, rel=1e-3)
    # With a timing thickness, thicker slices share the pulse and the timing.
    thin = mr.design.spectral_spatial(0.5, 5e-3, 300.0, timing_thickness=5e-3, **limits)
    thick = mr.design.spectral_spatial(
        0.5, 8e-3, 300.0, timing_thickness=5e-3, **limits
    )
    assert torch.equal(thin.times, thick.times)
    assert float((thin.b1 - thick.b1).abs().max()) < 1e-12 * float(thin.b1.abs().max())
    ratio = float(thick.amplitudes.abs().max() / thin.amplitudes.abs().max())
    assert ratio == pytest.approx(5.0 / 8.0, rel=1e-12)
    with pytest.raises(ValueError, match="at least 8 subpulses"):
        mr.design.spectral_spatial(0.5, 5e-3, 300.0, subpulses=6, **limits)
    with pytest.raises(ValueError, match="too large for this number"):
        mr.design.spectral_spatial(0.5, 5e-3, 5000.0, subpulses=16, **limits)
    with pytest.raises(ValueError, match="too\\s+thin"):
        mr.design.spectral_spatial(0.5, 0.2e-3, 1200.0, **limits)
    with pytest.raises(ValueError, match="positive"):
        mr.design.spectral_spatial(0.5, 0.0, 300.0, **limits)


def test_spectral_spatial_is_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    gamma = mr.design.GAMMA
    system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=180, slew_unit="T/m/s")
    for thickness, band, count, timing in (
        (10e-3, 300.0, 12, None),
        (5e-3, 200.0, 10, None),
        (8e-3, 300.0, 8, 5e-3),
    ):
        rf, gz, rephase = pp.make_spsp_pulse(
            0.7,
            thickness,
            band,
            n_subpulses=count,
            timing_thickness=timing,
            system=system,
        )
        ours = mr.design.spectral_spatial(
            0.7,
            thickness,
            band,
            subpulses=count,
            timing_thickness=timing,
            max_grad=system.max_grad / gamma,
            max_slew=system.max_slew / gamma,
            dt=system.rf_raster_time,
            grad_dt=system.grad_raster_time,
        )
        theirs = torch.as_tensor(rf.signal) / gamma
        assert torch.allclose(ours.b1, theirs, rtol=1e-11, atol=1e-18)
        assert torch.allclose(ours.times, torch.as_tensor(gz.tt), rtol=0, atol=1e-12)
        corners = torch.as_tensor(gz.waveform) / gamma
        assert torch.allclose(ours.amplitudes, corners, rtol=1e-11, atol=1e-15)
        area = 0.0 if rephase is None else rephase.area / gamma
        assert ours.rephase_area == pytest.approx(area, rel=1e-11)


def closed_spiral(fov, matrix, dt):
    """A single-shot spiral gradient from the sweep, out and back, and where
    it goes out."""
    reach = matrix / fov / 2.0
    radius = torch.linspace(0.0, reach, 4000, dtype=torch.float64)
    angle = math.pi * matrix * radius / reach
    path = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], -1)
    out = mr.design.traj_to_grad(path, max_grad=40e-3, max_slew=150.0, dt=dt)
    gradient = torch.cat([out, -out.flip(0)])
    return gradient, torch.arange(len(gradient)) < len(out)


def excited(b1, gradient, dt, fov, points=41):
    """The transverse magnetization a 2-D pulse leaves on a grid, and the
    grid's coordinates."""
    axis = torch.linspace(-fov / 2.0, fov / 2.0, points, dtype=torch.float64)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    places = torch.stack([x.reshape(-1), y.reshape(-1), torch.zeros(points**2)], 1)
    a, b = mr.spinors(b1, dt, gradient=gradient, positions=places.double())
    return (-2.0 * (a * b).conj()).reshape(points, points), x, y


def test_selective_2d_excites_a_disc():
    fov, matrix, dt, flip = 0.2, 24, 10e-6, math.radians(20.0)
    gradient, going_out = closed_spiral(fov, matrix, dt)
    b1 = mr.design.selective_2d(
        flip,
        gradient[:, :2],
        dt,
        fov=fov,
        matrix=matrix,
        selective_size=0.06,
        active=going_out,
    )
    assert b1.shape == (len(gradient),) and b1.dtype == torch.complex128
    assert float(b1[~going_out].abs().max()) == 0.0
    transverse, x, y = excited(b1, gradient, dt, fov)
    radius = (x**2 + y**2).sqrt()
    inside, outside = transverse[radius < 0.02], transverse[radius > 0.045]
    # The flip asked for is the one at the centre of the disc, as the nominal
    # flip of a slice-selective pulse is the one at the centre of the slice.
    centre = torch.zeros((1, 3), dtype=torch.float64)
    reached = left_by(b1[None], gradient, dt, centre)[0]
    assert float(reached.abs()) == pytest.approx(math.sin(flip), rel=1e-3)
    assert float(torch.angle(1j * reached).abs()) < 1e-6
    # A disc of 60 mm at the flip, with one phase, and little outside.
    assert float(inside.abs().mean()) == pytest.approx(math.sin(flip), abs=0.01)
    assert 0.30 < float(inside.abs().min()) and float(inside.abs().max()) < 0.38
    assert float(inside.angle().max() - inside.angle().min()) < 0.15
    assert float(outside.abs().max()) < 0.05 and float(outside.abs().mean()) < 0.015


def test_selective_2d_follows_a_target_and_what_it_refuses():
    fov, matrix, dt = 0.2, 24, 10e-6
    gradient, going_out = closed_spiral(fov, matrix, dt)
    # Two patches a quarter turn apart: one at the centre and one to its side.
    axis = (torch.arange(matrix) - (matrix - 1) / 2.0) * (fov / matrix)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    target = torch.zeros(matrix, matrix, dtype=torch.complex128)
    target[(x.abs() < 0.02) & (y.abs() < 0.03)] = 1.0
    target[((x - 0.06).abs() < 0.02) & (y.abs() < 0.03)] = 1.0j
    b1 = mr.design.selective_2d(
        0.2,
        gradient[:, :2],
        dt,
        fov=fov,
        matrix=matrix,
        target=target,
        active=going_out,
    )
    transverse, px, py = excited(b1, gradient, dt, fov)
    middle = transverse[(px.abs() < 0.012) & (py.abs() < 0.02)]
    side = transverse[((px - 0.06).abs() < 0.012) & (py.abs() < 0.02)]
    away = transverse[py.abs() > 0.06]
    # The flip is the one at the points deepest inside the pattern; patches
    # this small on this grid ring, so a mean over part of one is near it,
    # not on it.
    assert float(middle.abs().mean()) == pytest.approx(math.sin(0.2), rel=0.12)
    ratio = float(side.abs().mean() / middle.abs().mean())
    assert 0.85 < ratio < 1.15
    # And not at the place mirrored through the centre.
    mirrored = transverse[((px + 0.06).abs() < 0.012) & (py.abs() < 0.02)]
    assert float(mirrored.abs().mean()) < 0.2 * float(side.abs().mean())
    assert float(away.abs().max()) < 0.45 * float(middle.abs().mean())
    turn = torch.angle(side.mean() / middle.mean())
    assert float(turn) == pytest.approx(math.pi / 2.0, abs=0.1)
    with pytest.raises(ValueError, match="\\(samples, 2\\)"):
        mr.design.selective_2d(0.2, gradient, dt, fov=fov, matrix=matrix)
    with pytest.raises(ValueError, match="target of shape"):
        mr.design.selective_2d(
            0.2, gradient[:, :2], dt, fov=fov, matrix=matrix, target=target[:5]
        )
    with pytest.raises(ValueError, match="diameter lies in"):
        mr.design.selective_2d(
            0.2, gradient[:, :2], dt, fov=fov, matrix=matrix, selective_size=0.5
        )
    with pytest.raises(ValueError, match="active marks every sample"):
        mr.design.selective_2d(
            0.2, gradient[:, :2], dt, fov=fov, matrix=matrix, active=going_out[:9]
        )


def test_selective_2d_off_the_centre_and_under_a_fast_gradient():
    # Two faults of the formula as pypulseqpp 0.0.111 has it, which a centred
    # disc on a gentle gradient hides.  Scaled by its area, a pattern that is
    # zero at the centre came out at several times the flip; and with
    # k-space counted from the start of each sample instead of its middle,
    # the pattern blurs where the gradient moves far in one sample.
    fov, matrix, dt, flip = 0.2, 24, 10e-6, math.radians(20.0)
    gradient, going_out = closed_spiral(fov, matrix, dt)
    axis = (torch.arange(matrix, dtype=torch.float64) - (matrix - 1) / 2.0) * (
        fov / matrix
    )
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    places = torch.stack([x.reshape(-1), y.reshape(-1), torch.zeros(matrix**2)], 1)
    places = places.double()
    disc = ((x / 0.03) ** 2 + (y / 0.03) ** 2 <= 1).double()
    patch = (((x - 0.05) / 0.03) ** 2 + ((y + 0.03) / 0.025) ** 2 <= 1).double()
    middle = slice(matrix // 2 - 1, matrix // 2 + 1)
    assert float(patch[middle, middle].sum()) == 0.0
    # Where each pattern is deepest: the patch on the grid row nearest its axis.
    spots = (torch.zeros(2), torch.tensor([0.05, -3.5 * fov / matrix]))
    for target, near, spot in ((disc, 1.35, spots[0]), (patch, 1.8, spots[1])):
        b1 = mr.design.selective_2d(
            flip,
            gradient[:, :2],
            dt,
            fov=fov,
            matrix=matrix,
            target=target,
            active=going_out,
        )
        best = mr.design.small_tip(
            flip * target.reshape(-1), gradient, dt, places, active=going_out
        )
        wanted = -1j * math.sin(flip) * target.reshape(-1)
        inside = target.reshape(-1) > 0.5

        def error(pulse, wanted=wanted):
            left = left_by(pulse[None], gradient, dt, places)
            return float((left - wanted).abs().pow(2).mean().sqrt())

        left = left_by(b1[None], gradient, dt, places)
        # The flip asked for at the centre of the pattern (the points
        # farthest from its edge: four about the middle of the disc, two in
        # the patch), in the pulse's phase; the mean over the pattern, edges
        # included, is 4 and 8 % under it.
        values, deepest = mr.design._flip_reference(
            target.reshape(-1).to(torch.complex128), places[:, :2], target, matrix
        )
        assert len(deepest) == (4 if target is disc else 2)
        assert bool((values == 1).all())
        assert float(deepest.mean(dim=0).sub(spot).abs().max()) < 1e-8
        deep = torch.cat([deepest, deepest.new_zeros(len(deepest), 1)], dim=1)
        nominal = 1j * left_by(b1[None], gradient, dt, deep).mean()
        assert float(nominal.real) == pytest.approx(math.sin(flip), rel=2e-3)
        assert 0.90 * math.sin(flip) < float(left.abs()[inside].mean())
        assert float(left.abs()[inside].mean()) < math.sin(flip)
        assert float(left.abs()[~inside].max()) < 0.4 * math.sin(flip)
        assert float(left.abs()[~inside].mean()) < 0.05 * math.sin(flip)
        assert float(torch.angle(1j * left[inside]).abs().max()) < 0.2
        assert float(b1.abs().max()) < 1.2 * float(best.abs().max())
        # Close to the least-squares design (1.2 and 1.6 times its error),
        # which counting k-space from the start of the samples is not (1.6
        # and 3.1 times).
        assert error(b1) < near * error(best)
    # Another nucleus: the same pulse on a gradient scaled by the ratio.
    sodium = 11.262e6
    ratio = mr.design.GAMMA / sodium
    settings = {"fov": fov, "matrix": matrix, "target": patch, "active": going_out}
    protons = mr.design.selective_2d(flip, gradient[:, :2], dt, **settings)
    slow = mr.design.selective_2d(
        flip, gradient[:, :2] * ratio, dt, gamma=sodium, **settings
    )
    assert torch.allclose(slow, protons * ratio, rtol=1e-9, atol=1e-15)


def transmit_setup(matrix=16, fov=0.2, max_grad=40e-3, max_slew=150.0):
    """A closed spiral, a grid, three channels that each reach one side
    best, an off-centre patch, and an off-resonance map."""
    dt = 10e-6
    reach = matrix / fov / 2.0
    radius = torch.linspace(0.0, reach, 3000, dtype=torch.float64)
    angle = math.pi * matrix * radius / reach
    path = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], -1)
    out = mr.design.traj_to_grad(path, max_grad=max_grad, max_slew=max_slew, dt=dt)
    gradient = torch.cat([out, -out.flip(0)])
    going_out = torch.arange(len(gradient)) < len(out)
    axis = (torch.arange(matrix, dtype=torch.float64) - (matrix - 1) / 2.0) * (
        fov / matrix
    )
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    places = torch.stack([x.reshape(-1), y.reshape(-1), torch.zeros(matrix**2)], 1)
    maps = torch.stack(
        [
            cmath.exp(1j * turn)
            / (
                0.3
                + torch.hypot(x - 0.12 * math.cos(turn), y - 0.12 * math.sin(turn))
                / 0.1
            )
            for turn in (0.0, 2.0, 4.0)
        ]
    ).to(torch.complex128)
    patch = (((x - 0.03) / 0.04) ** 2 + ((y + 0.02) / 0.035) ** 2 <= 1).double()
    detuning = 40.0 * x / 0.1 + 20.0
    return gradient, going_out, dt, places.double(), maps, patch, detuning


def left_by(b1, gradient, dt, places, maps=None, detuning=None):
    """The transverse magnetization a pulse leaves, by the simulator."""
    a, b = mr.spinors(
        b1,
        dt,
        gradient=gradient,
        positions=places,
        off_resonance=None if detuning is None else detuning.reshape(-1),
        maps=None if maps is None else maps.reshape(len(maps), -1),
    )
    return -2.0 * (a * b).conj()


def test_the_small_tip_response_is_the_simulator_and_has_its_adjoint():
    from mrlang import _ptx

    gradient, going_out, dt, places, maps, _, detuning = transmit_setup(12)
    flat = maps.reshape(3, -1).to(torch.complex64)
    model = _ptx._response(
        gradient.float(),
        dt,
        places.float(),
        flat,
        detuning.reshape(-1).float(),
        going_out,
        None,
    )
    generator = torch.Generator().manual_seed(0)
    flips = torch.randn(model.ishape, dtype=torch.complex64, generator=generator)
    other = torch.randn(model.ishape, dtype=torch.complex64, generator=generator)
    moved = torch.randn(model.oshape, dtype=torch.complex64, generator=generator)
    # Linear, although the simulator is not: it is asked at a tiny flip.
    both = model(2.0 * flips - 3.0j * other)
    assert torch.allclose(both, 2.0 * model(flips) - 3.0j * model(other), rtol=1e-4)
    # <A x, y> = <x, A^H y>, the adjoint being the simulator's backward pass.
    ahead = torch.vdot(moved, model(flips))
    back = torch.vdot(model.H(moved).reshape(-1), flips.reshape(-1))
    assert abs(ahead - back) < 1e-4 * abs(ahead)
    # The simulator in double precision on a small pulse says the same.
    unit = 2.0 * math.pi * mr.design.GAMMA * dt
    b1 = torch.zeros(3, len(gradient), dtype=torch.complex128)
    b1[:, going_out] = 1e-4 * flips.to(torch.complex128) / unit
    played = left_by(b1, gradient, dt, places, maps, detuning) / 1e-4
    assert torch.allclose(
        model(flips).to(torch.complex128), played, rtol=2e-3, atol=2e-3
    )


def test_small_tip_puts_a_patch_where_it_is_asked_for():
    gradient, going_out, dt, places, maps, patch, detuning = transmit_setup()
    flip = math.radians(20.0)
    inside = patch.reshape(-1) > 0.5
    wanted = math.sin(flip) * patch.reshape(-1)

    def rms(left):
        return float((left.abs() - wanted).pow(2).mean().sqrt())

    # One channel, uniform: the patch off the centre, where the closed form
    # of selective_2d cannot be scaled.
    b1 = mr.design.small_tip(
        flip * patch.reshape(-1), gradient, dt, places, active=going_out
    )
    assert b1.shape == (len(gradient),) and b1.dtype == torch.complex128
    assert not bool(b1[~going_out].any())
    left = left_by(b1, gradient, dt, places)
    assert float(left.abs()[inside].mean()) == pytest.approx(math.sin(flip), rel=0.05)
    assert float(left.abs()[~inside].max()) < 0.25 * math.sin(flip)
    assert rms(left) < 0.02
    # A real target is what a real pulse leaves: Mxy = -i sin(flip).
    assert float(torch.angle(1j * left[inside]).abs().max()) < 0.2
    uniform = rms(left)

    # On a body that detunes, the same pulse loses the phase; designed for
    # the detuning, it keeps it.
    blind = left_by(b1, gradient, dt, places, None, detuning)
    aware = mr.design.small_tip(
        flip * patch.reshape(-1),
        gradient,
        dt,
        places,
        active=going_out,
        off_resonance=detuning.reshape(-1),
    )
    seen = left_by(aware, gradient, dt, places, None, detuning)
    assert float(torch.angle(1j * blind[inside]).std()) > 0.2
    assert float(torch.angle(1j * seen[inside]).std()) < 0.05
    assert rms(seen) < 1.1 * uniform

    # Three channels with their maps do at least as well as a uniform field,
    # and the uniform design played through one coil's map does worse.
    flat = maps.reshape(3, -1)
    several = mr.design.small_tip(
        flip * patch.reshape(-1), gradient, dt, places, maps=flat, active=going_out
    )
    assert several.shape == (3, len(gradient))
    through = left_by(several, gradient, dt, places, maps)
    one_coil = left_by(b1[None], gradient, dt, places, maps[:1])
    assert rms(through) < 1.1 * uniform
    assert rms(one_coil) > 1.5 * rms(through)

    # A ridge trades error for power.
    ridged = mr.design.small_tip(
        flip * patch.reshape(-1),
        gradient,
        dt,
        places,
        maps=flat,
        active=going_out,
        regularization=100.0,
    )
    assert float(ridged.abs().pow(2).sum()) < 0.7 * float(several.abs().pow(2).sum())
    assert rms(left_by(ridged, gradient, dt, places, maps)) < 3.0 * rms(through)

    # Positions with no weight are free.
    counted = (places[:, 0] > -0.05).double()
    free = mr.design.small_tip(
        flip * patch.reshape(-1),
        gradient,
        dt,
        places,
        maps=flat,
        active=going_out,
        weight=counted,
        regularization=100.0,
    )
    there = left_by(free, gradient, dt, places, maps)
    kept = counted > 0
    assert float((there.abs() - wanted)[kept].pow(2).mean()) <= 1.05 * float(
        (left_by(ridged, gradient, dt, places, maps).abs() - wanted)[kept].pow(2).mean()
    )


def test_small_tip_with_the_phase_left_free():
    gradient, going_out, dt, places, maps, patch, _ = transmit_setup()
    flip = math.radians(20.0)
    wanted = math.sin(flip) * patch.reshape(-1)
    flat = maps.reshape(3, -1)
    settings = {"maps": flat, "active": going_out, "regularization": 30.0}
    fixed = mr.design.small_tip(
        flip * patch.reshape(-1), gradient, dt, places, **settings
    )
    free = mr.design.small_tip(
        flip * patch.reshape(-1), gradient, dt, places, magnitude_only=True, **settings
    )

    def cost(b1):
        left = left_by(b1, gradient, dt, places, maps)
        unit = 2.0 * math.pi * mr.design.GAMMA * dt
        power = 30.0 * float((unit * b1).abs().pow(2).sum())
        return float((left.abs() - wanted).pow(2).sum()) + power

    assert cost(free) < cost(fixed)


def test_small_tip_agrees_with_pypulseqpp_where_the_models_do():
    pp = pytest.importorskip("pypulseqpp")
    from pypulseqpp._ext import ptx

    assert pp is not None
    # pypulseqpp's model plays each sample as an instant, mr.spinors turns
    # the gradient within it: they agree on a gradient that moves little per
    # sample.  A ridge makes the answer one both solvers can reach.
    gradient, going_out, dt, places, maps, patch, detuning = transmit_setup(
        10, max_grad=1e-3, max_slew=4.0
    )
    gamma = mr.design.GAMMA
    flip = math.radians(15.0)
    flat = maps.reshape(3, -1)
    target = flip * patch.reshape(-1)
    left = -(gamma * gradient[:, :2]).flip(0).cumsum(0).flip(0) * dt
    # The moment still to come from the middle of each sample.
    middle = 0.5 * (left + torch.cat([left[1:], left.new_zeros(1, 2)]))
    times = (torch.arange(len(gradient), dtype=torch.float64) + 0.5) * dt
    weight = 0.5 + (places[:, 0] > 0).double()
    for detuned, weighted, free in ((False, True, False), (True, False, True)):
        ours = mr.design.small_tip(
            target,
            gradient,
            dt,
            places,
            maps=flat,
            active=going_out,
            off_resonance=detuning.reshape(-1) if detuned else None,
            weight=weight if weighted else None,
            regularization=5.0,
            magnitude_only=free,
            iters=100,
            tol=1e-7,
        )
        theirs = ptx.design(
            target.to(torch.complex128).numpy(),
            weight.numpy() if weighted else torch.ones(len(places)).double().numpy(),
            flat.numpy(),
            places[:, :2].contiguous().numpy(),
            middle[going_out].contiguous().numpy(),
            times[going_out].contiguous().numpy(),
            len(gradient) * dt,
            2.0 * math.pi * dt,
            (
                detuning.reshape(-1).numpy()
                if detuned
                else torch.zeros(0).double().numpy()
            ),
            5.0 * (2.0 * math.pi * dt) ** 2,
            100,
            1e-7,
            10 if free else 0,
        )
        # Their target is the magnetization, ours the flip with the pulse's
        # phase: a quarter turn apart.
        theirs = -1j * torch.as_tensor(theirs) / gamma
        difference = torch.linalg.vector_norm(ours[:, going_out] - theirs)
        assert float(difference) < 5e-3 * float(torch.linalg.vector_norm(theirs))


def test_selective_2d_with_maps_and_what_small_tip_refuses():
    gradient, going_out, dt, places, maps, patch, detuning = transmit_setup()
    flip = math.radians(20.0)
    settings = {"fov": 0.2, "matrix": 16, "target": patch, "active": going_out}
    b1 = mr.design.selective_2d(
        flip, gradient[:, :2], dt, maps=maps, off_resonance=detuning, **settings
    )
    direct = mr.design.small_tip(
        flip * patch.reshape(-1),
        gradient,
        dt,
        places,
        maps=maps.reshape(3, -1),
        off_resonance=detuning.reshape(-1),
        active=going_out,
    )
    assert torch.equal(b1, direct)
    # Another nucleus: the gradient turns it less, the pulse too.
    sodium = 11.262e6
    slow = mr.design.selective_2d(
        flip,
        gradient[:, :2] * mr.design.GAMMA / sodium,
        dt,
        maps=maps,
        gamma=sodium,
        **settings,
    )
    protons = mr.design.selective_2d(flip, gradient[:, :2], dt, maps=maps, **settings)
    assert torch.allclose(
        slow, protons * mr.design.GAMMA / sodium, rtol=1e-3, atol=1e-9
    )
    with pytest.raises(ValueError, match="maps are"):
        mr.design.selective_2d(flip, gradient[:, :2], dt, maps=maps[:, :8], **settings)
    with pytest.raises(ValueError, match="off_resonance is"):
        mr.design.selective_2d(
            flip, gradient[:, :2], dt, off_resonance=detuning[:8], **settings
        )
    target = flip * patch.reshape(-1)
    with pytest.raises(ValueError, match="one value per position"):
        mr.design.small_tip(target[:-1], gradient, dt, places)
    with pytest.raises(ValueError, match="positions are"):
        mr.design.small_tip(target, gradient, dt, places[:, 0])
    with pytest.raises(ValueError, match="maps are"):
        mr.design.small_tip(target, gradient, dt, places, maps=maps)
    with pytest.raises(ValueError, match="zero everywhere"):
        mr.design.small_tip(target, gradient, dt, places, maps=0 * maps.reshape(3, -1))
    with pytest.raises(ValueError, match="at least one is on"):
        mr.design.small_tip(target, gradient, dt, places, active=~(going_out | True))
    with pytest.raises(ValueError, match="none negative"):
        mr.design.small_tip(target, gradient, dt, places, weight=-patch.reshape(-1))
    with pytest.raises(ValueError, match="not negative"):
        mr.design.small_tip(target, gradient, dt, places, regularization=-1.0)


def test_rf_shim_evens_the_field():
    _, _, _, _, maps, _, _ = transmit_setup()
    mask = maps.abs().sum(0) > 0
    weights = mr.design.rf_shim(maps, target=1.0)
    assert weights.shape == (3,) and weights.dtype == torch.complex128

    def error(drive):
        field = torch.einsum("c,cxy->xy", drive, maps)
        return float((field.abs() - 1.0)[mask].pow(2).mean().sqrt())

    # Better than the same drive on every channel at its best amplitude, and
    # than each channel alone.
    equal = torch.ones(3, dtype=torch.complex128)
    best = min(error(scale * equal) for scale in torch.linspace(0.05, 3.0, 60))
    assert error(weights) < 0.9 * best
    for channel in range(3):
        alone = torch.zeros(3, dtype=torch.complex128)
        alone[channel] = 1.0
        assert error(weights) < min(
            error(scale * alone) for scale in torch.linspace(0.05, 3.0, 60)
        )
    # The phase of the whole drive is free, a mask and a target map are taken.
    half = torch.zeros_like(mask)
    half[:8] = True
    local = mr.design.rf_shim(maps, half, target=torch.full(mask.shape, 2.0).double())
    field = torch.einsum("c,cxy->xy", local, maps)
    assert float((field.abs() - 2.0)[half].pow(2).mean().sqrt()) < 2.0 * error(weights)
    ridged = mr.design.rf_shim(maps, regularization=50.0)
    assert float(ridged.abs().pow(2).sum()) < float(weights.abs().pow(2).sum())
    with pytest.raises(ValueError, match="mask"):
        mr.design.rf_shim(maps, torch.zeros_like(mask))
    with pytest.raises(ValueError, match="mask"):
        mr.design.rf_shim(maps, mask[:4])
    with pytest.raises(ValueError, match="channels"):
        mr.design.rf_shim(maps[0, 0, 0])


def test_rf_shim_is_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    generator = torch.Generator().manual_seed(1)
    for trial in range(24):
        channels = int(torch.randint(2, 9, (1,), generator=generator))
        grid = tuple(int(v) for v in torch.randint(6, 20, (2,), generator=generator))
        maps = torch.randn(channels, *grid, dtype=torch.complex128, generator=generator)
        mask = torch.rand(grid, generator=generator) > 0.3 if trial % 2 else None
        if trial % 5 == 0:
            maps[0] = 0  # a channel that reaches nothing
        target = (
            1.0
            if trial % 3
            else 0.5 + torch.rand(grid, dtype=torch.float64, generator=generator)
        )
        ridge = 0.0 if trial % 4 else 0.3
        ours = mr.design.rf_shim(maps, mask, target=target, regularization=ridge)
        theirs = pp.calc_rf_shim(
            maps.numpy(),
            None if mask is None else mask.numpy(),
            target=target if isinstance(target, float) else target.numpy(),
            regularization=ridge,
        )
        assert torch.allclose(ours, torch.as_tensor(theirs), rtol=1e-10, atol=1e-12)


def ring_of_channels(channels, matrix, fov):
    """Maps of channels around the body, each with its own phase slope."""
    axis = (torch.arange(matrix, dtype=torch.float64) - (matrix - 1) / 2.0) * (
        fov / matrix
    )
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    maps = []
    for channel in range(channels):
        turn = 2.0 * math.pi * channel / channels
        along = x * math.cos(turn) + y * math.sin(turn)
        away = torch.hypot(
            x - 0.6 * fov * math.cos(turn), y - 0.6 * fov * math.sin(turn)
        )
        maps.append(
            cmath.exp(1j * turn)
            * torch.exp(2j * math.pi * along / (2.5 * fov))
            / (0.3 + away / (0.4 * fov))
        )
    return torch.stack(maps).to(torch.complex128), x, y


def test_spokes_even_the_flip_in_the_slice():
    channels, matrix, fov, thickness, flip = 8, 16, 0.22, 0.005, math.radians(20.0)
    maps, x, y = ring_of_channels(channels, matrix, fov)
    mask = (x / (0.45 * fov)) ** 2 + (y / (0.4 * fov)) ** 2 <= 1
    in_plane = torch.stack([x[mask], y[mask], torch.zeros(int(mask.sum()))], 1).double()
    z = torch.linspace(-0.012, 0.012, 97, dtype=torch.float64)
    through = torch.stack([torch.zeros(97), torch.zeros(97), z], 1).double()
    middle = maps[:, matrix // 2, matrix // 2, None].expand(channels, 97)

    def played(pulse, places, fields):
        # The pulse, then what must follow it, as 0.2 ms of gradient.
        after = (pulse.rephase / 200e-6).expand(200, 3)
        gradient = torch.cat([pulse.gradient, after])
        b1 = torch.cat([pulse.b1, pulse.b1.new_zeros((channels, 200))], 1)
        a, b = mr.spinors(b1, 1e-6, gradient=gradient, positions=places, maps=fields)
        return (-2.0 * (a * b).conj()).abs()

    spread = {}
    for count in (1, 3):
        pulse = mr.design.spokes(
            flip,
            maps,
            fov,
            thickness,
            max_grad=40e-3,
            max_slew=150.0,
            count=count,
            mask=mask,
        )
        samples = pulse.b1.shape[1]
        assert pulse.b1.shape == (channels, samples)
        assert pulse.gradient.shape == (samples, 3)
        assert pulse.kspace.shape == (count, 2)
        assert pulse.weights.shape == (channels, count)
        assert bool((pulse.kspace == 0).all(dim=1).any())
        # Within the limits, corner points on the gradient raster.
        assert float(pulse.gradient.abs().max()) <= 40e-3 * (1 + 1e-9)
        for times, levels in pulse.corners:
            steps = times / 10e-6
            assert torch.allclose(steps, steps.round(), atol=1e-6)
            if len(times) > 1:
                slews = levels.diff() / times.diff()
                assert float(slews.abs().max()) <= 150.0 * (1 + 1e-9)
        flips = played(pulse, in_plane, maps[:, mask])
        spread[count] = float(flips.std() / flips.mean())
        assert float(flips.mean()) == pytest.approx(math.sin(flip), rel=0.03)
        profile = played(pulse, through, middle)
        wide = z[profile >= 0.5 * profile.max()]
        assert float(wide.max() - wide.min()) == pytest.approx(thickness, rel=0.2)
        assert float(profile[z.abs() > 1.5 * thickness].max()) < 0.02 * math.sin(flip)
    assert spread[1] > 0.03
    assert spread[3] < 0.3 * spread[1]

    with pytest.raises(ValueError, match="maps are"):
        mr.design.spokes(flip, maps[0], fov, thickness, max_grad=40e-3, max_slew=150.0)
    with pytest.raises(ValueError, match="mask"):
        mr.design.spokes(
            flip, maps, fov, thickness, max_grad=40e-3, max_slew=150.0, mask=mask[:4]
        )
    with pytest.raises(ValueError, match="number of spokes"):
        mr.design.spokes(
            flip, maps, fov, thickness, max_grad=40e-3, max_slew=150.0, count=0
        )
    with pytest.raises(ValueError, match="whole number"):
        mr.design.spokes(
            flip, maps, fov, thickness, max_grad=40e-3, max_slew=150.0, dt=3e-6
        )


def test_spokes_are_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    gamma = mr.design.GAMMA
    generator = torch.Generator().manual_seed(3)

    def draw(low, high):
        return low + (high - low) * float(torch.rand(1, generator=generator))

    for trial in range(10):
        channels = 2 + trial % 7
        matrix = 10 + 2 * (trial % 6)
        fov, thickness = draw(0.18, 0.28), draw(0.002, 0.01)
        maps, x, y = ring_of_channels(channels, matrix, fov)
        maps = maps * torch.exp(
            2j * math.pi * torch.rand(channels, 1, 1, generator=generator)
        )
        mask = (
            (x / (0.45 * fov)) ** 2 + (y / (0.4 * fov)) ** 2 <= 1 if trial % 2 else None
        )
        ridge = 0.0 if trial % 3 else 1.0
        max_grad, max_slew = (40e-3, 150.0) if trial % 4 else (20e-3, 60.0)
        flip, count = math.radians(draw(5.0, 30.0)), 1 + trial % 5
        system = pp.Opts(
            max_grad=max_grad * gamma,
            max_slew=max_slew * gamma,
            grad_raster_time=10e-6,
            rf_raster_time=1e-6,
            rf_dead_time=0.0,
            rf_ringdown_time=0.0,
        )
        rf, gradients, rephasers = pp.make_spokes_pulse(
            flip,
            maps.numpy(),
            fov,
            thickness,
            n_spokes=count,
            mask=None if mask is None else mask.numpy(),
            time_bw_product=3.0 if trial % 5 == 0 else 4.0,
            regularization=ridge,
            system=system,
        )
        ours = mr.design.spokes(
            flip,
            maps,
            fov,
            thickness,
            max_grad=max_grad,
            max_slew=max_slew,
            count=count,
            mask=mask,
            time_bandwidth=3.0 if trial % 5 == 0 else 4.0,
            regularization=ridge,
        )
        theirs = torch.as_tensor(pp.split_ptx_pulse(rf)) / gamma
        assert theirs.shape == ours.b1.shape
        assert torch.allclose(
            ours.b1, theirs, rtol=1e-8, atol=1e-9 * float(theirs.abs().max())
        )
        by_axis = {event.channel: event for event in gradients}
        for axis, name in enumerate("xyz"):
            times, levels = ours.corners[axis]
            if name not in by_axis:
                assert len(times) == 1
                continue
            assert torch.allclose(times, torch.as_tensor(by_axis[name].tt), atol=1e-12)
            assert torch.allclose(
                levels, torch.as_tensor(by_axis[name].waveform) / gamma, atol=1e-12
            )
        areas = {event.channel: event.area / gamma for event in rephasers}
        for axis, name in enumerate("xyz"):
            assert float(ours.rephase[axis]) == pytest.approx(
                areas.get(name, 0.0), abs=1e-12
            )


def test_large_tip_improves_on_the_small_tip_design():
    gradient, going_out, dt, places, maps, patch, _ = transmit_setup()
    flip = math.radians(90.0)
    target = flip * patch.reshape(-1)
    across, along = torch.sin(target), torch.cos(target)

    def errors(b1, fields=None):
        b1 = b1 if b1.ndim == 2 else b1[None]
        a, b = mr.spinors(b1, dt, gradient=gradient, positions=places, maps=fields)
        mxy, mz = -2.0 * (a * b).conj(), a.abs() ** 2 - b.abs() ** 2
        fixed = ((mxy + 1j * across).abs() ** 2 + (mz - along) ** 2).sum()
        free = ((mxy.abs() - across) ** 2 + (mz - along) ** 2).sum()
        return float(fixed), float(free)

    settings = {"active": going_out, "power": 1.0, "iters": 150}
    start = mr.design.small_tip(
        target, gradient, dt, places, active=going_out, regularization=1.0
    )
    # With the phase fixed the small-tip design on a closed spiral is close
    # already (such trajectories keep their design to large flips); the
    # descent does not make it worse.
    fixed = mr.design.large_tip(target, gradient, dt, places, **settings)
    assert fixed.shape == start.shape and not bool(fixed[~going_out].any())
    assert errors(fixed)[0] < errors(start)[0]
    # With the phase free there is much to gain.
    free = mr.design.large_tip(
        target, gradient, dt, places, magnitude_only=True, **settings
    )
    assert errors(free)[1] < 0.5 * errors(start)[1]
    # Under a peak limit, which the start is first brought within.
    cap = 0.7 * float(free.abs().max())
    held = mr.design.large_tip(
        target, gradient, dt, places, magnitude_only=True, max_b1=cap, **settings
    )
    assert float(held.abs().max()) <= cap * (1 + 1e-9)
    assert errors(held)[1] < 0.6 * errors(start)[1]
    # Several channels, from a start that is given.
    flat = maps.reshape(3, -1)
    first = mr.design.small_tip(
        target, gradient, dt, places, maps=flat, active=going_out, regularization=1.0
    )
    several = mr.design.large_tip(
        target, gradient, dt, places, maps=flat, start=first, **settings
    )
    assert several.shape == (3, len(gradient))
    assert errors(several, flat)[0] < errors(first, flat)[0]

    with pytest.raises(ValueError, match="one value per position"):
        mr.design.large_tip(target[:-1], gradient, dt, places)
    with pytest.raises(ValueError, match="the start is a pulse of shape"):
        mr.design.large_tip(target, gradient, dt, places, start=first)
    with pytest.raises(ValueError, match="that is zero"):
        mr.design.large_tip(target, gradient, dt, places, start=0 * start)
    with pytest.raises(ValueError, match="max_b1 is positive"):
        mr.design.large_tip(target, gradient, dt, places, start=start, max_b1=0.0)
    with pytest.raises(ValueError, match="step in"):
        mr.design.large_tip(target, gradient, dt, places, start=start, step=2.0)


def test_lobes_on_three_axes_end_together():
    wanted = [(1e-5, 0.0), (4e-6,), (-2e-5,)]
    limits = dict(max_grad=40e-3, max_slew=150.0, dt=DT)
    block = mr.design.lobes(wanted, **limits)
    alone = [mr.design.lobe(row, **limits) for row in wanted]
    # As long as the longest of the three, which is played as it is ...
    assert block.shape == (max(len(g) for g in alone), 3) == (len(alone[0]), 3)
    assert torch.equal(block[:, 0], alone[0])
    # ... and the others have the same moments at a lower amplitude and slew.
    found = mr.design.moments(block, DT)
    assert found[0].tolist() == pytest.approx([1e-5, 4e-6, -2e-5], rel=1e-12)
    assert abs(float(found[1, 0])) < 1e-20
    padded = torch.cat([block.new_zeros(1, 3), block, block.new_zeros(1, 3)])
    steps = torch.diff(padded, dim=0).abs().amax(0) / DT
    assert float(block.abs().max()) <= 40e-3 and float(steps.max()) <= 150.0
    for axis in (1, 2):
        assert float(block[:, axis].abs().max()) < 0.7 * float(alone[axis].abs().max())
        assert float(steps[axis]) < 0.9 * 150.0
    # A lobe of a given length is the same thing on one axis.
    again = mr.design.lobe(wanted[2], samples=len(block), **limits)
    assert torch.equal(again, block[:, 2])

    # An axis with nothing asked stays at zero; amplitudes before and after
    # the block are per axis.
    idle = mr.design.lobes([(), (None,), (3e-6,)], **limits)
    assert float(idle[:, :2].abs().max()) == 0.0 and len(idle) > 0
    bridge = mr.design.lobes(
        [(-5e-6,), (), (0.0,)],
        start=(25e-3, 0.0, 10e-3),
        end=(0.0, 0.0, -5e-3),
        **limits,
    )
    edges = torch.stack([bridge[0] - torch.tensor([25e-3, 0.0, 10e-3]), bridge[-1]])
    edges[1] -= torch.tensor([0.0, 0.0, -5e-3])
    assert float(edges.abs().max()) <= 150.0 * DT * (1 + 1e-9)
    assert mr.design.moments(bridge, DT)[0].tolist() == pytest.approx(
        [-5e-6, 0.0, 0.0], abs=1e-17
    )
    assert mr.design.lobes(wanted, dtype=torch.float32, **limits).dtype == torch.float32

    with pytest.raises(ValueError, match="three rows"):
        mr.design.lobes(wanted[:2], **limits)
    with pytest.raises(ValueError, match="one value or one per axis"):
        mr.design.lobes(wanted, start=(0.0, 0.0), **limits)
    with pytest.raises(ValueError, match="between 1 and 200000"):
        mr.design.lobe(wanted[0], samples=0, **limits)
    with pytest.raises(ValueError, match="no lobe of this many samples"):
        mr.design.lobe(wanted[0], samples=len(alone[0]) // 2, **limits)


def test_lobes_together_under_a_nerve_model():
    wanted = [(1e-5, 0.0), (4e-6,), (-2e-5,)]
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    free = mr.design.lobes(wanted, **limits)
    held = mr.design.lobes(wanted, **limits, pns_model=EXAMPLE)

    def together(block):
        return float(mr.design.pns(block, EXAMPLE, DT).norm(dim=-1).max())

    # It is the three together that are held.
    assert together(free) > 1.0
    assert together(held) <= 0.9 * 1.01 and len(held) > len(free)
    assert mr.design.moments(held, DT)[0].tolist() == pytest.approx(
        [1e-5, 4e-6, -2e-5], rel=1e-12
    )


# Blocks for the next test, with the fewest samples for which three lobes
# exist whose response together is at most 0.9: a second-order cone program,
# solved with Clarabel outside of the tests (40 mT/m, 200 T/m/s, 10 us).
BLOCKS = {
    "one long axis": ([(1e-5, 0.0), (4e-6,), (-2e-5,)], 96, 184),
    "three alike": ([(2e-5,), (2e-5,), (2e-5,)], 84, 159),
    "two flow compensated": ([(1e-5, 0.0), (-2e-5, 0.0), (5e-6,)], 166, 264),
}


@pytest.mark.parametrize("name", BLOCKS)
@pytest.mark.parametrize("model", [EXAMPLE, CHRONAXIE], ids=["safe", "chronaxie"])
def test_lobes_hold_the_three_axes_together_as_one_constraint(name, model):
    wanted, *shortest = BLOCKS[name]
    shortest = shortest[model is CHRONAXIE]
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=model)
    block = mr.design.lobes(wanted, **limits)
    together = mr.design.pns(block, model, DT).norm(dim=-1)
    # Under the limit with little to spare, and at most a hundredth longer
    # than the shortest block there is (measured: 0 to 2 samples).
    assert 0.89 < float(together.max()) <= 0.9
    assert shortest <= len(block) <= shortest + max(1, shortest // 100)
    found = mr.design.moments(block, DT)
    for axis, row in enumerate(wanted):
        for order, moment in enumerate(row):
            size = (
                float(
                    (
                        block[:, axis].abs() * (torch.arange(len(block)) * DT) ** order
                    ).sum()
                )
                * DT
            )
            assert abs(float(found[order, axis]) - moment) < 1e-12 * size
    assert float(block.abs().max()) <= 40e-3
    ends = torch.zeros(1, 3, dtype=block.dtype)
    steps = torch.cat([ends, block, ends]).diff(dim=0) / DT
    assert float(steps.abs().max()) <= 200.0
    # Holding each axis by the slew rule and lowering all three by a ratio is
    # the quick way, and longer.
    slowed = mr.design.lobes(wanted, pns_hold="slew", **limits)
    assert len(block) < 0.95 * len(slowed)


def test_lobes_held_together_between_amplitudes_and_with_an_idle_axis():
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT, pns_model=CHRONAXIE)
    start, end = (0.01, 0.0, -0.02), (0.0, 0.005, 0.0)
    block = mr.design.lobes(
        [(1e-5,), (4e-6,), (-2e-5,)], start=start, end=end, **limits
    )
    before = torch.tensor([start], dtype=block.dtype)
    after = torch.tensor([end], dtype=block.dtype)
    assert (
        float(torch.cat([before, block, after]).diff(dim=0).abs().max()) <= 200.0 * DT
    )
    # Read from rest at the amplitudes before the block.
    assert float(mr.design.pns(block - before, CHRONAXIE, DT).norm(dim=-1).max()) <= 0.9
    assert mr.design.moments(block, DT)[0].tolist() == pytest.approx(
        [1e-5, 4e-6, -2e-5], rel=1e-12
    )
    # Time counted from the end, and an axis with nothing asked.
    late = mr.design.lobes([(1e-5, 2e-9), (), (-2e-5, 0.0)], origin="end", **limits)
    t = (torch.arange(len(late), dtype=torch.float64) + 0.5 - len(late)) * DT
    assert float((late[:, 0] * t).sum() * DT) == pytest.approx(2e-9, rel=1e-9)
    assert abs(float((late[:, 2] * t).sum() * DT)) < 1e-18
    assert float(late[:, 1].abs().max()) == 0.0
    assert float(mr.design.pns(late, CHRONAXIE, DT).norm(dim=-1).max()) <= 0.9
    assert mr.design.lobes([(), (), ()], **limits).shape == (0, 3)
    with pytest.raises(ValueError, match="order 0, 1 and 2"):
        mr.design.lobes([(1e-5, 0.0, 0.0, 0.0), (), ()], **limits)


# Blocks whose axes have moments over parts of them: the moments of each
# axis, its parts, and the fewest samples for which the block exists without
# a nerve model and under the chronaxie model at 0.9 (linear and cone
# programs, the latter by Clarabel outside of the tests).
PARTED_BLOCKS = {
    "one axis encodes a velocity, then spoils": (
        [(3e-5,), (4e-6,), (-2e-5,)],
        [[(0.0, 2.5e-3, (0.0, 11.74e-9))], [], []],
        (335, 394),
    ),
    "flow compensated at two echoes, and a bipolar axis": (
        [(None,), (0.0,), (1e-5,)],
        [
            [(0.0, 2e-3, (5e-6, 0.0), 2e-3), (0.0, 4e-3, (1e-5, 0.0), 4e-3)],
            [(0.0, 1.5e-3, (1e-5,))],
            [],
        ],
        (400, 422),
    ),
}


@pytest.mark.parametrize("name", PARTED_BLOCKS)
@pytest.mark.parametrize(
    "model", [None, EXAMPLE, CHRONAXIE], ids=["free", "safe", "chronaxie"]
)
def test_lobes_with_moments_over_parts_of_their_axes(name, model):
    wanted, parts, (free, held) = PARTED_BLOCKS[name]
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    block = mr.design.lobes(wanted, parts=parts, pns_model=model, **limits)
    n = len(block)
    at = (torch.arange(n, dtype=torch.float64) + 0.5) * DT
    for axis in range(3):
        g = block[:, axis]
        asked = [(0, n, wanted[axis], 0.0)]
        for part in parts[axis]:
            part = mr.design.Part(*part)
            asked.append(
                (round(part.start / DT), round(part.end / DT), part.moments, part.zero)
            )
        for first, last, moments, zero in asked:
            for order, moment in enumerate(moments):
                if moment is None:
                    continue
                weights = (at[first:last] - zero) ** order * DT
                size = float(weights.abs() @ g[first:last].abs())
                assert abs(float(weights @ g[first:last]) - moment) < 1e-11 * size
    assert float(block.abs().max()) <= 40e-3
    ends = torch.zeros(1, 3, dtype=block.dtype)
    assert float(torch.cat([ends, block, ends]).diff(dim=0).abs().max()) <= 200.0 * DT
    if model is None:
        assert n == free
    elif model is EXAMPLE:
        # SAFE lets these blocks be as short as the limits do.
        assert n == free
        assert float(mr.design.pns(block, model, DT).norm(dim=-1).max()) <= 0.9
    else:
        assert held <= n <= held + held // 100
        assert 0.89 < float(mr.design.pns(block, model, DT).norm(dim=-1).max()) <= 0.9


def test_what_lobes_refuse_of_parts():
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    wanted = [(1e-5,), (), ()]
    with pytest.raises(ValueError, match="three lists"):
        mr.design.lobes(wanted, parts=[[], []], **limits)
    with pytest.raises(ValueError, match="on the raster"):
        mr.design.lobes(wanted, parts=[[(0.0, 1.0001e-3, (1e-5,))], [], []], **limits)
    # A part the nerve model leaves no room for: no block, with cuts or without.
    part = [[(0.0, 1.5e-3, (0.0, 11.74e-9))], [], []]
    for hold in ("cuts", "slew"):
        with pytest.raises(ValueError, match="no (block|lobe)"):
            mr.design.lobes(
                wanted, parts=part, pns_model=CHRONAXIE, pns_hold=hold, **limits
            )
    # An axis with parts alone is played.
    alone = mr.design.lobes(
        [(), (), ()], parts=[[], [(0.0, 1e-3, (1e-5,))], []], **limits
    )
    assert float(alone[:100, 1].sum()) * DT == pytest.approx(1e-5, rel=1e-11)
    assert float(alone[:, [0, 2]].abs().max()) == 0.0


def test_eddy_currents_left_by_a_waveform():
    # A rectangle: a step up at its start and one down at its end.
    dt, amplitude, constant = 10e-6, 0.03, 2e-3
    g = torch.full((400,), amplitude, dtype=torch.float64)
    left = mr.design.eddy_residual(g, dt, (constant, 1e9))
    expected = amplitude * (math.exp(-400 * dt / constant) - 1.0)
    assert float(left[0]) == pytest.approx(expected, rel=1e-12)
    # A current that never decays remembers nothing of a waveform that
    # returns to where it began.
    assert abs(float(left[1])) < 1e-9 * amplitude
    # From and to the rectangle's own amplitude there is no step at all.
    held = mr.design.eddy_residual(g, dt, (constant,), start=amplitude, end=amplitude)
    assert float(held.abs().max()) == 0.0
    both = mr.design.eddy_residual(torch.stack([g, -2 * g]), dt, (constant,))
    assert both[:, 0].tolist() == pytest.approx([expected, -2 * expected], rel=1e-12)
    leaf = g.clone().requires_grad_()
    (slope,) = torch.autograd.grad(
        mr.design.eddy_residual(leaf, dt, (constant,)).sum(), leaf
    )
    assert float((slope * g).sum()) == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError, match="at least one sample"):
        mr.design.eddy_residual(torch.zeros(0), dt, (constant,))


def test_a_lobe_that_leaves_no_eddy_currents():
    limits = dict(max_grad=40e-3, max_slew=150.0, dt=DT)
    plain = mr.design.lobe((1e-5,), **limits)
    for constants in [(1e-3,), (0.3e-3, 5e-3)]:
        g = mr.design.lobe((1e-5,), eddy_nulled=constants, **limits)
        left = mr.design.eddy_residual(g, DT, constants)
        before = mr.design.eddy_residual(plain, DT, constants)
        assert float(left.abs().max()) < 1e-12 * float(before.abs().min())
        assert float(g.sum()) * DT == pytest.approx(1e-5, rel=1e-12)
        assert len(g) > len(plain)
        assert float(g.abs().max()) <= 40e-3
        assert float(steps_of(g).abs().max()) <= 150.0
    # Between two amplitudes the steps in and out count as well.
    bridge = mr.design.lobe((), start=20e-3, eddy_nulled=(1e-3,), **limits)
    left = mr.design.eddy_residual(bridge, DT, (1e-3,), start=20e-3)
    assert abs(float(left)) < 1e-14
    with pytest.raises(ValueError, match="up to three"):
        mr.design.lobe((1e-5,), eddy_nulled=(1e-3,) * 4, **limits)
    with pytest.raises(ValueError, match="must be positive"):
        mr.design.lobe((1e-5,), eddy_nulled=(0.0,), **limits)


# Diffusion encoding ---------------------------------------------------------

NEURO = dict(start=5.8e-3, refocus_duration=4.3e-3, time_to_echo=27.1e-3)


def test_b_value_of_a_stejskal_tanner_pair():
    # Two rectangular lobes of duration delta, their starts Delta apart, about
    # a refocusing pulse: b = (gamma G delta)^2 (Delta - delta / 3), exactly.
    dt, amplitude = 50e-6, 0.04
    delta, separation = 8e-3, 21e-3
    g = torch.zeros(700, dtype=torch.float64)
    first, second = 20, 20 + round(separation / dt)
    width = round(delta / dt)
    g[first : first + width] = amplitude
    g[second : second + width] = amplitude
    rate = 2 * math.pi * GAMMA
    expected = (rate * amplitude * delta) ** 2 * (separation - delta / 3)
    middle = 0.5 * (first + width + second) * dt
    b = mr.design.b_value(g, dt, inversions=(middle,))
    assert float(b) == pytest.approx(expected, rel=1e-12)
    # Without the pulse the second lobe adds to the first and F never returns.
    assert float(mr.design.b_value(g, dt)) > 2 * expected
    # Time is the last dimension; other nuclei have their own ratio.
    both = torch.stack([g, 2 * g])
    assert mr.design.b_value(both, dt, inversions=(middle,)).tolist() == pytest.approx(
        [expected, 4 * expected], rel=1e-12
    )
    sodium = mr.design.b_value(g, dt, inversions=(middle,), gamma=11.262e6)
    assert float(sodium) == pytest.approx(expected * (11.262 / 42.576) ** 2, rel=1e-12)
    # Differentiable: the slope along the waveform itself is twice the value.
    leaf = g.clone().requires_grad_()
    (slope,) = torch.autograd.grad(
        mr.design.b_value(leaf, dt, inversions=(middle,)), leaf
    )
    assert float((slope * g).sum()) == pytest.approx(2 * expected, rel=1e-12)
    with pytest.raises(ValueError, match="at least one sample"):
        mr.design.b_value(torch.zeros(0), dt)


def encoding_facts(found, dt, nulled):
    """The largest amplitude and slew of an encoding, the largest sample
    inside the refocusing pulse, its moments counted with the inversion, each
    relative to what the absolute waveform would give, and its b-value."""
    g = found.gradient.double()
    padded = torch.cat([g.new_zeros(1), g, g.new_zeros(1)])
    slew = float(torch.diff(padded).abs().max()) / dt
    start = found.start + torch.arange(len(g), dtype=torch.float64) * dt
    inside = (start + dt > found.refocus[0] + 1e-9) & (start < found.refocus[1] - 1e-9)
    silent = float(g[inside].abs().max())
    middle = start + 0.5 * dt
    sign = torch.where(middle > 0.5 * found.echo_time, -1.0, 1.0).double()
    moments = [
        float((sign * g * middle**k).sum() / (g.abs() * middle**k).sum())
        for k in range(nulled + 1)
    ]
    inversion = 0.5 * found.echo_time - found.start
    b = float(mr.design.b_value(g, dt, inversions=(inversion,)))
    return float(g.abs().max()), slew, silent, moments, b


def stejskal_tanner_echo(
    b, *, max_grad, max_slew, start, refocus_duration, time_to_echo
):
    """The shortest echo time of two equal trapezoids, the first as early and
    the second as late as the sequence lets them be."""
    dt = 10e-6
    echo = 2 * (time_to_echo + refocus_duration / 2)
    while True:
        echo += 0.1e-3
        # Whichever side of the refocusing pulse has less room sizes the pair.
        length = echo / 2 - refocus_duration / 2 - max(time_to_echo, start)
        if round(length / dt) < 2:
            continue
        t = (torch.arange(round(length / dt), dtype=torch.float64) + 0.5) * dt
        lobe = torch.clamp(torch.minimum(t, length - t) * max_slew, max=max_grad)
        g = torch.zeros(round((echo - time_to_echo - start) / dt), dtype=torch.float64)
        g[: len(lobe)] = lobe
        g[len(g) - len(lobe) :] = lobe
        if float(mr.design.b_value(g, dt, inversions=(echo / 2 - start,))) >= b:
            return echo


@pytest.mark.parametrize("nulled", [0, 1, 2])
def test_diffusion_encoding_meets_what_it_is_asked(nulled):
    dt, b = 100e-6, 1000e6
    limits = dict(max_grad=74e-3, max_slew=50.0)
    found = mr.design.diffusion_encoding(b, nulled=nulled, dt=dt, **limits, **NEURO)
    peak, slew, silent, moments, read = encoding_facts(found, dt, nulled)
    assert peak <= 74e-3 and slew <= 50.0
    assert silent == 0.0
    assert max(abs(m) for m in moments) < 1e-10
    assert read == pytest.approx(b, rel=1e-9)
    assert found.b_value == pytest.approx(b, rel=1e-9)
    length = len(found.gradient) * dt
    assert found.echo_time == pytest.approx(5.8e-3 + length + 27.1e-3, rel=1e-12)
    centre = 0.5 * (found.refocus[0] + found.refocus[1])
    assert centre == pytest.approx(found.echo_time / 2, rel=1e-12)
    assert found.refocus[1] - found.refocus[0] == pytest.approx(4.3e-3, rel=1e-9)
    # A free shape is shorter than two equal trapezoids, and each moment
    # nulled costs echo time (measured: 70.9, 86.7 and 103.7 ms).
    plain = stejskal_tanner_echo(b, **limits, **NEURO)
    expected = {0: 70.9e-3, 1: 86.7e-3, 2: 103.7e-3}[nulled]
    assert found.echo_time == pytest.approx(expected, abs=0.35e-3)
    if nulled == 0:
        assert plain == pytest.approx(79.1e-3, abs=0.15e-3)
        assert found.echo_time < 0.91 * plain


@pytest.mark.parametrize("nulled", [0, 1, 2])
def test_diffusion_encoding_is_near_the_shortest_there_is(nulled):
    # The largest b-value of an echo time is not a convex problem, so there
    # is no certificate; the reference is SciPy's SLSQP from several random
    # waveforms and from ours, three raster steps shorter: it must not reach
    # the b-value there.
    optimize = pytest.importorskip("scipy.optimize")
    numpy = pytest.importorskip("numpy")
    dt, b = 400e-6, 500e6
    timing = dict(start=5.6e-3, refocus_duration=4.4e-3, time_to_echo=26.4e-3)
    limits = dict(max_grad=74e-3, max_slew=50.0)
    found = mr.design.diffusion_encoding(b, nulled=nulled, dt=dt, **limits, **timing)
    assert encoding_facts(found, dt, nulled)[4] == pytest.approx(b, rel=1e-9)

    n = len(found.gradient) - 3
    echo = timing["start"] + n * dt + timing["time_to_echo"]
    start = timing["start"] + numpy.arange(n) * dt
    low, high = echo / 2 - 2.2e-3, echo / 2 + 2.2e-3
    free = ~((start + dt > low + 1e-9) & (start < high - 1e-9))
    middle = start + dt / 2
    sign = numpy.where(middle > echo / 2, -1.0, 1.0)
    steps = (numpy.eye(n + 1, n) - numpy.eye(n + 1, n, -1))[:, free] * 74e-3
    rows = numpy.array([sign[free] * middle[free] ** k for k in range(nulled + 1)])
    rows /= numpy.linalg.norm(rows, axis=1, keepdims=True)

    def value(x):
        g = torch.zeros(n, dtype=torch.float64)
        g[torch.as_tensor(free)] = torch.as_tensor(x) * 74e-3
        g.requires_grad_()
        read = mr.design.b_value(g, dt, inversions=(echo / 2 - timing["start"],))
        (slope,) = torch.autograd.grad(read, g)
        return -float(read.detach()) / b, -slope.numpy()[free] * 74e-3 / b

    generator = numpy.random.default_rng(0)
    ours = found.gradient.numpy()[: n + 3][numpy.r_[free, [False] * 3]] / 74e-3
    best = 0.0
    for trial in range(5):
        first = (
            ours[: free.sum()] if trial == 0 else generator.uniform(-1, 1, free.sum())
        )
        result = optimize.minimize(
            value,
            first,
            jac=True,
            method="SLSQP",
            bounds=[(-1, 1)] * int(free.sum()),
            constraints=[
                optimize.LinearConstraint(steps, -50.0 * dt, 50.0 * dt),
                optimize.LinearConstraint(rows, 0.0, 0.0),
            ],
            options={"maxiter": 400, "ftol": 1e-10},
        )
        best = max(best, -result.fun)
    assert 0.7 < best < 1.0


def test_diffusion_encoding_under_a_nerve_model():
    dt = 100e-6
    asked = dict(max_grad=74e-3, max_slew=200.0, dt=dt, **NEURO)
    fast = mr.design.diffusion_encoding(1000e6, **asked)
    held = mr.design.diffusion_encoding(
        1000e6, pns_model=EXAMPLE, pns_limit=0.8, **asked
    )

    def response(found):
        waveform = torch.zeros(len(found.gradient), 3, dtype=torch.float64)
        peaks = []
        for axis in range(3):
            waveform.zero_()
            waveform[:, axis] = found.gradient
            peaks.append(float(mr.design.pns(waveform, EXAMPLE, dt).max()))
        return peaks

    # Without the model the slew limit alone lets the response over one.
    assert max(response(fast)) > 1.0
    # ... and with it the response is held to a hundredth over the limit,
    # as for a lobe.
    assert max(response(held)) <= 0.8 * 1.01
    assert fast.echo_time < held.echo_time < fast.echo_time + 4e-3
    assert encoding_facts(held, dt, 0)[4] == pytest.approx(1000e6, rel=1e-9)
    # Cuts hold the model itself, the slew rule only approaches it.
    assert max(response(held)) <= 0.8
    slowed = mr.design.diffusion_encoding(
        1000e6, pns_model=EXAMPLE, pns_limit=0.8, pns_hold="slew", **asked
    )
    assert max(response(slowed)) <= 0.8 * 1.01
    assert held.echo_time < slowed.echo_time
    # On one axis only that axis is held.
    x_only = mr.design.diffusion_encoding(
        1000e6, pns_model=EXAMPLE, pns_limit=0.8, axis=0, **asked
    )
    assert response(x_only)[0] <= 0.8 * 1.01
    assert x_only.echo_time <= held.echo_time


def test_diffusion_encoding_follows_its_settings():
    asked = dict(max_grad=40e-3, max_slew=100.0, **NEURO)
    low = mr.design.diffusion_encoding(300e6, **asked)
    high = mr.design.diffusion_encoding(1500e6, **asked)
    assert low.echo_time < high.echo_time
    # A longer readout before the echo pushes the echo out by about twice
    # the difference, since the pulse stays half way.
    longer = mr.design.diffusion_encoding(300e6, **{**asked, "time_to_echo": 37.1e-3})
    assert longer.echo_time > low.echo_time + 10e-3
    # A stronger gradient shortens it; single precision is a choice.
    strong = mr.design.diffusion_encoding(
        300e6, **{**asked, "max_grad": 80e-3}, dtype=torch.float32
    )
    assert strong.echo_time < low.echo_time
    assert strong.gradient.dtype == torch.float32
    # A nucleus of lower ratio needs longer for the same b-value.
    sodium = mr.design.diffusion_encoding(300e6, gamma=11.262e6, **asked)
    assert sodium.echo_time > low.echo_time
    read = mr.design.b_value(
        sodium.gradient,
        100e-6,
        inversions=(sodium.echo_time / 2 - sodium.start,),
        gamma=11.262e6,
    )
    assert float(read) == pytest.approx(300e6, rel=1e-9)

    with pytest.raises(ValueError, match="0, 1 or 2"):
        mr.design.diffusion_encoding(300e6, nulled=3, **asked)
    with pytest.raises(ValueError, match="b-value and the gyromagnetic"):
        mr.design.diffusion_encoding(0.0, **asked)
    with pytest.raises(ValueError, match="cannot be negative"):
        mr.design.diffusion_encoding(300e6, **{**asked, "start": -1e-3})
    with pytest.raises(ValueError, match="up to the longest allowed"):
        mr.design.diffusion_encoding(1e14, longest=0.05, **asked)


def test_diffusion_encoding_that_leaves_no_eddy_currents():
    dt = 100e-6
    asked = dict(max_grad=74e-3, max_slew=50.0, dt=dt, **NEURO)
    plain = mr.design.diffusion_encoding(1000e6, **asked)
    nulled = mr.design.diffusion_encoding(1000e6, eddy_nulled=(80e-3,), **asked)
    before = float(mr.design.eddy_residual(plain.gradient, dt, (80e-3,)))
    after = float(mr.design.eddy_residual(nulled.gradient, dt, (80e-3,)))
    # 6.2 mT/m left by the plain encoding, none by the nulled one, which
    # pays 8 ms of echo time for it (78.9 against 70.9 ms).
    assert abs(before) > 5e-3 and abs(after) < 1e-12
    assert nulled.echo_time == pytest.approx(78.9e-3, abs=0.35e-3)
    peak, slew, silent, moments, b = encoding_facts(nulled, dt, 0)
    assert peak <= 74e-3 and slew <= 50.0 and silent == 0.0
    assert abs(moments[0]) < 1e-10 and b == pytest.approx(1000e6, rel=1e-9)
    # Two constants, with velocity nulled as well.
    both = mr.design.diffusion_encoding(
        1000e6, nulled=1, eddy_nulled=(20e-3, 80e-3), **asked
    )
    left = mr.design.eddy_residual(both.gradient, dt, (20e-3, 80e-3))
    assert float(left.abs().max()) < 1e-12
    assert both.echo_time > nulled.echo_time
    assert max(abs(m) for m in encoding_facts(both, dt, 1)[3]) < 1e-10
    with pytest.raises(ValueError, match="up to three"):
        mr.design.diffusion_encoding(1000e6, eddy_nulled=(1e-3,) * 4, **asked)


def test_diffusion_encoding_over_many_settings():
    # A sweep of 150 such settings found every encoding within its limits and
    # none longer than two trapezoids; these are twenty of them.
    import random

    pick = random.Random(1)
    for _ in range(20):
        b = pick.choice([100e6, 350e6, 800e6, 1500e6, 3000e6])
        dt = pick.choice([50e-6, 100e-6, 200e-6])
        nulled = pick.choice([0, 1, 2])
        limits = dict(
            max_grad=pick.choice([30e-3, 40e-3, 80e-3, 200e-3]),
            max_slew=pick.choice([50.0, 120.0, 200.0]),
        )
        timing = dict(
            start=pick.uniform(1e-3, 8e-3),
            refocus_duration=pick.uniform(2e-3, 8e-3),
            time_to_echo=pick.uniform(2e-3, 40e-3),
        )
        constants = pick.choice([(), (), (50e-3,)])
        asked = dict(nulled=nulled, dt=dt, eddy_nulled=constants, **limits, **timing)
        found = mr.design.diffusion_encoding(b, **asked)
        peak, slew, silent, moments, read = encoding_facts(found, dt, nulled)
        assert peak <= limits["max_grad"] and slew <= limits["max_slew"]
        assert silent == 0.0 and max(abs(m) for m in moments) < 1e-9
        assert read == pytest.approx(b, rel=1e-9)
        if constants:
            left = mr.design.eddy_residual(found.gradient, dt, constants)
            assert abs(float(left)) < 1e-10 * limits["max_grad"]
        more = mr.design.diffusion_encoding(1.3 * b, **asked)
        assert more.echo_time >= found.echo_time - 2 * dt
        if nulled == 0 and not constants:
            plain = stejskal_tanner_echo(b, **limits, **timing)
            assert found.echo_time <= plain + 0.2e-3
