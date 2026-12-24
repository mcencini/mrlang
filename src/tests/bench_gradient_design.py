# ruff: noqa: B023, E402, E501, F821, UP038
"""Gradient design: what the sweep returns for a spiral, a single-shot spiral
and a rosette, with and without a nerve model and forbidden bands, how long it
takes, and what pypulseqpp returns where it is installed; then how much
shorter `mr.design.refine` makes those waveforms, and how long that takes;
then the shortest lobes with given moments (`mr.design.lobe`).

    PYTHONPATH=src python src/tests/bench_gradient_design.py

The nerve model is PyPulseq's example hardware and the bands are example
values: neither is a scanner's.
"""

import math
import time

import mrlang as mr
import torch

DT, GAMMA = 10e-6, mr.design.GAMMA
MODEL = mr.design.SafeModel(
    x=(0.4, 0.1, 0.5, 0.2, 0.03, 3.0, 30.0, 0.35),
    y=(0.55, 0.15, 0.3, 1.5, 2.5, 0.15, 15.0, 0.31),
    z=(0.42, 0.4, 0.18, 2.0, 0.12, 1.0, 25.0, 0.25),
)
BANDS = [mr.design.Band(540.0, 640.0), mr.design.Band(1030.0, 1250.0)]


def spiral(interleaves, matrix=220, fov=0.22, points=20000):
    kmax = matrix / fov / 2
    r = torch.linspace(0, kmax, points, dtype=torch.float64)
    angle = 2 * math.pi * (matrix / 2 / interleaves) * r / kmax
    return torch.stack([r * torch.cos(angle), r * torch.sin(angle)], -1)


def rosette(points=20000, kmax=500.0):
    t = torch.linspace(0, 2 * math.pi, points, dtype=torch.float64)[1:]
    return kmax * torch.stack(
        [torch.sin(5 * t) * torch.cos(3 * t), torch.sin(5 * t) * torch.sin(3 * t)], -1
    )


def timed(fn, repeats=5):
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start)
    return out, best * 1e3


def pypulseqpp_time(k, slew, model, bands):
    try:
        import pypulseqpp as pp
    except ImportError:
        return None
    from types import SimpleNamespace as NS

    extra = {}
    if model:
        fields = ("a1", "a2", "a3", "tau1", "tau2", "tau3", "stim_limit", "g_scale")
        extra["pns_model"] = NS(
            **{
                a: NS(**dict(zip(fields, v, strict=False)))
                for a, v in zip("xyz", MODEL, strict=False)
            }
        )
    if bands:
        extra["forbidden_bands"] = [
            pp.safety.ForbiddenBand(None, b.f_min, b.f_max, 0.0) for b in BANDS
        ]
    system = pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=slew, slew_unit="T/m/s",
        grad_raster_time=DT, gamma=GAMMA, **extra,
    )  # fmt: skip
    g, ms = timed(lambda: pp.traj_to_grad(k.T.numpy(), system=system).g)
    return g.shape[1], ms


def peak_pns(g):
    return 100 * max(
        float(mr.design.pns(g.roll(s, -1), MODEL, DT).norm(dim=-1).max())
        for s in range(3)
    )


print(
    f"CPU level {mr.cpu_level()}, {torch.get_num_threads()} threads; raster 10 us, 40 mT/m"
)
print(
    f"{'path':16s} {'slew':>5s} {'held under':22s} {'duration':>9s} {'sweeps':>6s} "
    f"{'PNS peak':>9s} {'failing':>8s} {'mrlang':>9s} {'pypulseqpp':>11s}"
)
for name, k in (
    ("spiral, 16 arms", spiral(16)),
    ("spiral, 1 shot", spiral(1, matrix=110)),
    ("rosette", rosette()),
):
    for slew in (100.0, 150.0, 200.0):
        for label, model, bands in (
            ("limits", None, []),
            ("limits, nerves", MODEL, []),
            ("limits, nerves, bands", MODEL, BANDS),
        ):
            (g, sweeps), ms = timed(
                lambda: mr.design.traj_to_grad(
                    k,
                    max_grad=40e-3,
                    max_slew=slew,
                    dt=DT,
                    pns_model=model,
                    forbidden_bands=bands,
                    return_sweeps=True,
                )  # fmt: skip
            )
            failing = int(mr.design.read_bands(g, DT, BANDS).failing.sum())
            theirs = pypulseqpp_time(k, slew, model, bands)
            same = (
                ""
                if theirs is None
                else f"{theirs[1]:8.1f} ms"
                + ("" if theirs[0] == len(g) else " (differs)")
            )
            print(
                f"{name:16s} {slew:5.0f} {label:22s} {len(g) * DT * 1e3:6.2f} ms {sweeps:6d} "
                f"{peak_pns(g):7.1f} % {failing:8d} {ms:6.1f} ms {same:>11s}"
            )

# The measures, and the gradient of the nerve response.
g = mr.design.traj_to_grad(spiral(16), max_grad=40e-3, max_slew=150.0, dt=DT)
many = g.repeat(64, 1, 1).requires_grad_()
_, value = timed(lambda: mr.design.pns(many, MODEL, DT), 20)


def with_gradient():
    many.grad = None
    mr.design.pns(many, MODEL, DT).norm(dim=-1).amax(dim=-1).sum().backward()


_, both = timed(with_gradient, 20)
print(
    f"\nnerve response of 64 waveforms of {len(g)} samples: {value:.2f} ms; "
    f"with its gradient {both:.2f} ms"
)


# Refining the timing by gradients, from the waveform the rules return.
STEPS = 1000
print(
    f"\nmr.design.refine, {STEPS} steps\n"
    f"{'path':16s} {'slew':>5s} {'held under':22s} {'rules':>9s} {'refined':>9s} {'gain':>6s} "
    f"{'slew peak':>10s} {'PNS peak':>9s} {'failing':>8s} {'time':>7s}"
)
for name, k in (
    ("spiral, 16 arms", spiral(16)),
    ("spiral, 1 shot", spiral(1, matrix=110)),
    ("rosette", rosette()),
):
    for slew in (100.0, 150.0, 200.0):
        for label, bands in (("limits, nerves", []), ("limits, nerves, bands", BANDS)):
            limits = dict(
                max_grad=40e-3,
                max_slew=slew,
                dt=DT,
                pns_model=MODEL,
                forbidden_bands=bands,
            )
            g = mr.design.traj_to_grad(k, **limits)
            start = time.perf_counter()
            r = mr.design.refine(k, g, **limits, steps=STEPS)
            seconds = time.perf_counter() - start
            failing = (
                int(mr.design.read_bands(r, DT, BANDS).failing.sum()) if bands else 0
            )
            print(
                f"{name:16s} {slew:5.0f} {label:22s} {len(g) * DT * 1e3:6.2f} ms {len(r) * DT * 1e3:6.2f} ms "
                f"{100 * (1 - len(r) / len(g)):4.1f} % {float(mr.design.slew(r, DT).norm(dim=-1).max()):10.1f} "
                f"{peak_pns(r):7.1f} % {failing:8d} {seconds:5.1f} s"
            )


# The shortest lobe with given moments, without and with the nerve model, and
# what lowering the slew limit of the whole lobe would give instead.
def lobe_peak(g):
    w = torch.zeros(len(g), 3, dtype=torch.float64)
    peak = 0.0
    for axis in range(3):
        w.zero_()
        w[:, axis] = g
        peak = max(peak, float(mr.design.pns(w, MODEL, DT)[:, axis].max()))
    return 100 * peak


print(
    f"\nmr.design.lobe, 40 mT/m, 200 T/m/s\n"
    f"{'moments (M0, M1, M2)':28s} {'limits':>9s} {'PNS peak':>9s} {'time':>8s} "
    f"{'nerves':>9s} {'PNS peak':>9s} {'time':>8s} {'slew rule':>9s} {'time':>8s} "
    f"{'whole slew lowered':>19s}"
)
for label, wanted in (
    ("area 1e-5 T/m s", (1e-5,)),
    ("area 4e-5", (4e-5,)),
    ("area 1e-5, M1 = 0", (1e-5, 0.0)),
    ("area 1e-5, M1 = M2 = 0", (1e-5, 0.0, 0.0)),
    ("M0 = 0, M1 = 11.74e-9", (0.0, 11.74e-9)),
    ("M0 = 0, M1 = 11.74e-9, M2 = 0", (0.0, 11.74e-9, 0.0)),
):
    limits = dict(max_grad=40e-3, max_slew=200.0, dt=DT)
    free, free_ms = timed(lambda: mr.design.lobe(wanted, **limits))
    held, held_ms = timed(lambda: mr.design.lobe(wanted, **limits, pns_model=MODEL))
    rule, rule_ms = timed(
        lambda: mr.design.lobe(wanted, **limits, pns_model=MODEL, pns_hold="slew")
    )
    slew, lowered = 200.0, free
    while lobe_peak(lowered) > 90.0 * 1.01:
        slew *= 0.98
        lowered = mr.design.lobe(wanted, max_grad=40e-3, max_slew=slew, dt=DT)
    print(
        f"{label:28s} {len(free) * DT * 1e3:6.2f} ms {lobe_peak(free):7.1f} % {free_ms:5.1f} ms "
        f"{len(held) * DT * 1e3:6.2f} ms {lobe_peak(held):7.1f} % {held_ms:5.1f} ms "
        f"{len(rule) * DT * 1e3:6.2f} ms {rule_ms:5.1f} ms "
        f"{len(lowered) * DT * 1e3:6.2f} ms at {slew:3.0f} T/m/s"
    )
