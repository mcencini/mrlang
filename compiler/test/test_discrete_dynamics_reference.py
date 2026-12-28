"""Small #291 reference for the selected discrete method and event schedule.

This toy is deliberately nonlinear and not a production MRI model or
integrator. Its scalar FP64 values, analytic step JVP/VJP and independent
parameter displacements exercise the finite discrete program. A second
test invokes the existing sampled-pulse forward/backward primitive itself.
"""

import math
import os
import pathlib
import random
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
THETA, K, LEFT, RIGHT, TIME, GAIN = range(2, 8)
T_END = 1.0


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def add(x, y, scale=1.0):
    return tuple(a + scale * b for a, b in zip(x, y, strict=True))


def rhs(x, t, p, control):
    a, b = x
    return (
        -p[THETA] * a + p[K] * b + p[control] * (1 + 0.2 * t),
        a * a - p[K] * b,
    )


def rhs_jvp(x, t, p, control, dx, dt, dp):
    a, b = x
    da, db = dx
    return (
        -p[THETA] * da
        - dp[THETA] * a
        + p[K] * db
        + dp[K] * b
        + dp[control] * (1 + 0.2 * t)
        + 0.2 * p[control] * dt,
        2 * a * da - p[K] * db - dp[K] * b,
    )


def rhs_vjp(x, t, p, control, g, by):
    a, b = x
    u, v = g
    by[THETA] -= u * a
    by[K] += (u - v) * b
    by[control] += u * (1 + 0.2 * t)
    return (-p[THETA] * u + 2 * a * v, p[K] * (u - v)), 0.2 * p[control] * u


def jump(x, p):
    a, b = x
    gain = p[GAIN]
    return a + gain * b * b, (0.8 - gain * a) * b


def jump_jvp(x, p, dx, dp):
    a, b = x
    da, db = dx
    g, dg = p[GAIN], dp[GAIN]
    return (
        da + 2 * g * b * db + dg * b * b,
        (0.8 - g * a) * db - b * (g * da + dg * a),
    )


def jump_vjp(x, p, g, by):
    a, b = x
    u, v = g
    gain = p[GAIN]
    by[GAIN] += u * b * b - v * a * b
    return u - v * gain * b, 2 * u * gain * b + v * (0.8 - gain * a)


def observe(x, t, p):
    return x[0] + 0.3 * x[1] ** 2 + 0.1 * t * p[THETA]


def observations(p, counts):
    """Fixed numbers of steps in each declared segment, not a moving event grid.

    Time and step sizes depend smoothly on p[TIME] when 0 < tau < T_END.
    Each sample position is prescribed relative to its segment boundary.
    The two observations at tau mean before and after the jump, distinctly.
    """
    if not 0 < p[TIME] < T_END:
        raise ValueError("the event must be strictly inside the window")
    if min(counts) < 1:
        raise ValueError("each segment needs at least one step")
    # Each record carries kind, t, h, dt/dtau, dh/dtau, control side.
    yield "observe", 0.0, 0.0, 0.0, 0.0, LEFT
    for side, n in zip((LEFT, RIGHT), counts, strict=True):
        if side == LEFT:
            begin, duration, db, dd = 0.0, p[TIME], 0.0, 1.0
        else:
            begin, duration, db, dd = p[TIME], T_END - p[TIME], 1.0, -1.0
        for i in range(n):
            t, h = begin + duration * i / n, duration / n
            dt, dh = db + dd * i / n, dd / n
            yield "step", t, h, dt, dh, side
            if i in (n // 2, n - 1):
                yield "observe", t + h, 0.0, dt + dh, 0.0, side
        if side == LEFT:
            yield "jump", p[TIME], 0.0, 1.0, 0.0, RIGHT
            yield "observe", p[TIME], 0.0, 1.0, 0.0, RIGHT


def advance(method, x, t, h, p, control):
    f = rhs(x, t, p, control)
    if method == "euler":
        return add(x, f, h)
    if method == "midpoint":
        mid = add(x, f, h / 2)
        return add(x, rhs(mid, t + h / 2, p, control), h)
    raise ValueError("unsupported chosen integrator")


def step_jvp(method, x, t, h, p, control, dx, dt, dh, dp):
    f = rhs(x, t, p, control)
    df = rhs_jvp(x, t, p, control, dx, dt, dp)
    if method == "midpoint":
        mid = add(x, f, h / 2)
        dmid = add(add(dx, df, h / 2), f, dh / 2)
        f = rhs(mid, t + h / 2, p, control)
        df = rhs_jvp(mid, t + h / 2, p, control, dmid, dt + dh / 2, dp)
    elif method != "euler":
        raise ValueError("unsupported chosen integrator")
    return add(add(dx, f, dh), df, h)


def step_vjp(method, x, t, h, p, control, g, by):
    f = rhs(x, t, p, control)
    hg = tuple(h * v for v in g)
    if method == "euler":
        gx, gt = rhs_vjp(x, t, p, control, hg, by)
        return add(g, gx), gt, dot(g, f)
    if method != "midpoint":
        raise ValueError("unsupported chosen integrator")
    mid = add(x, f, h / 2)
    mid_f = rhs(mid, t + h / 2, p, control)
    gm, tm = rhs_vjp(mid, t + h / 2, p, control, hg, by)
    gx, gt = rhs_vjp(x, t, p, control, tuple(h * v / 2 for v in gm), by)
    return add(add(g, gm), gx), tm + gt, dot(g, mid_f) + (dot(gm, f) + tm) / 2


def values(method, p, counts):
    x = p[:2]
    result = []
    tape = []
    for op in observations(p, counts):
        kind, t, h, _, _, side = op
        tape.append((op, x))
        if kind == "step":
            x = advance(method, x, t, h, p, side)
        elif kind == "jump":
            x = jump(x, p)
        else:
            result.append(observe(x, t, p))
    return result, tape


def tangent(method, p, counts, dp):
    x, dx = p[:2], dp[:2]
    result = []
    for kind, t, h, dtau, htau, side in observations(p, counts):
        dt, dh = dp[TIME] * dtau, dp[TIME] * htau
        if kind == "step":
            dx = step_jvp(method, x, t, h, p, side, dx, dt, dh, dp)
            x = advance(method, x, t, h, p, side)
        elif kind == "jump":
            dx = jump_jvp(x, p, dx, dp)
            x = jump(x, p)
        else:
            result.append(
                dx[0] + 0.6 * x[1] * dx[1] + 0.1 * (dt * p[THETA] + t * dp[THETA])
            )
    return result


def adjoint(method, p, tape, output_cotangent):
    g = (0.0, 0.0)
    by = [0.0] * len(p)
    sample = iter(reversed(output_cotangent))
    for op, x in reversed(tape):
        kind, t, h, dtau, htau, side = op
        if kind == "step":
            g, gt, gh = step_vjp(method, x, t, h, p, side, g, by)
            by[TIME] += dtau * gt + htau * gh
        elif kind == "jump":
            g = jump_vjp(x, p, g, by)
        else:
            w = next(sample)
            g = add(g, (w, 0.6 * x[1] * w))
            by[THETA] += 0.1 * t * w
            by[TIME] += 0.1 * dtau * p[THETA] * w
    assert next(sample, None) is None
    by[:2] = g
    return by


def close(got, wanted, tolerance):
    assert abs(got - wanted) <= tolerance * max(1.0, abs(wanted)), (got, wanted)


def check_derivatives(seed):
    rng = random.Random(seed)
    checks = 0
    worst = 0.0
    for trial in range(64):
        p = (
            rng.uniform(-0.4, 0.4),
            rng.uniform(-0.2, 0.5),
            rng.uniform(0.1, 0.8),
            rng.uniform(0.1, 0.6),
            rng.uniform(-0.5, 0.5),
            rng.uniform(-0.5, 0.5),
            rng.uniform(0.15, 0.85),
            rng.uniform(-0.4, 0.5),
        )
        counts = (1 + trial % 7, 1 + trial % 5)
        for method in ("euler", "midpoint"):
            output, tape = values(method, p, counts)
            weights = [rng.uniform(-1, 1) for _ in output]
            reverse = adjoint(method, p, tape, weights)
            for direction in range(len(p)):
                dp = tuple(float(i == direction) for i in range(len(p)))
                jvp = tangent(method, p, counts, dp)
                lo, hi = (
                    values(method, add(p, dp, sign * 2e-6), counts)[0]
                    for sign in (-1, 1)
                )
                fd = [(v - u) / 4e-6 for u, v in zip(lo, hi, strict=True)]
                for got, want in zip(jvp, fd, strict=True):
                    close(got, want, 5e-9)
                    worst = max(worst, abs(got - want))
                    checks += 1
                close(reverse[direction], dot(weights, jvp), 2e-12)
                close(reverse[direction], dot(weights, fd), 1e-8)
                checks += 2
    return checks, worst


def test_discrete_derivatives():
    check_derivatives(int(os.environ.get("MRLANG_DYNAMICS_SEED", "291")))


def test_discrete_contract_counterexamples():
    # A finite Euler step of x'=-theta*x, x(0)=1, theta=1, h=1.
    # Differentiating the numerical map yields -1, not -exp(-1).
    discrete = 1 - 1.0
    continuous = math.exp(-1)
    assert discrete == 0 and abs(discrete - continuous) > 0.3
    assert abs(-1 - (-continuous)) > 0.6

    # An additive prescribed event between two Euler half-steps of x'=x.
    # Moving it before the first or after the second step changes the map.
    at_mid = (1.0 * 1.5 + 1.0) * 1.5
    at_start = (1.0 + 1.0) * 1.5 * 1.5
    at_end = 1.0 * 1.5 * 1.5 + 1.0
    assert (at_mid, at_start, at_end) == (3.75, 4.5, 3.25)

    p = (0.3, 0.2, 0.4, 0.5, 0.3, -0.5, 0.4, 0.25)
    euler, _ = values("euler", p, (1, 1))
    midpoint, _ = values("midpoint", p, (1, 1))
    assert abs(euler[-1] - midpoint[-1]) > 1e-3
    # For one step per segment observations: initial, pre-jump, post-jump, final.
    assert abs(euler[1] - euler[2]) > 1e-3
    for method, params, counts in (
        ("unrequested", p, (1, 1)),
        ("euler", (*p[:TIME], 0.0, p[GAIN]), (1, 1)),
        ("euler", p, (0, 1)),
    ):
        try:
            values(method, params, counts)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid or unrequested schedule accepted")

    # A fixed absolute observation on a jump boundary: convention says after
    # the event for equality, but this function has no event-time derivative.
    def fixed_observation(tau):
        return float(tau <= 0.5)

    assert fixed_observation(0.5 - 1e-8) == 1
    assert fixed_observation(0.5) == 1
    assert fixed_observation(0.5 + 1e-8) == 0
    slopes = [
        (fixed_observation(0.5 + h) - fixed_observation(0.5 - h)) / (2 * h)
        for h in (1e-3, 1e-6)
    ]
    assert abs(slopes[1]) > 100 * abs(slopes[0])


def test_method_refinement():
    """The first component is x'=-x here (manufactured scalar reference)."""
    p = (1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0)
    dp = tuple(float(i == THETA) for i in range(len(p)))
    exact = math.exp(-1)
    for method, ratio in (("euler", 1.9), ("midpoint", 3.8)):
        errors = []
        for n in (10, 20, 40):
            x, dx = p[:2], dp[:2]
            for i in range(n):
                t, h = i / n, 1 / n
                dx = step_jvp(method, x, t, h, p, LEFT, dx, 0.0, 0.0, dp)
                x = advance(method, x, t, h, p, LEFT)
            errors.append((abs(x[0] - exact), abs(dx[0] + exact)))
        for coarse, fine in zip(errors[:-1], errors[1:], strict=True):
            assert all(a > ratio * b for a, b in zip(coarse, fine, strict=True))


# Actual sampled-pulse forward/backward, not a generic time integrator.
# The Env only reads/writes already supplied scalar storage. Its native
# relaxation coefficients are constant half-step factors, in agreement with
# _pulse.py's one-dwell restriction when relaxation is present.
PROBE = r"""
#include "runtime/pulse.h"
#include <iostream>
#include <iomanip>
#include <vector>

using namespace mrlang_pulse;
struct Scalar {
  std::vector<double> &totals;
  double read(const double *p) const { return *p; }
  Complex<double> pair(const double *p) const { return {p[0], p[1]}; }
  void write(double *p, double x) const { *p = x; }
  void keep(double *p, int64_t i, double x) const { p[i] = x; }
  double kept(double *p, int64_t i) const { return p[i]; }
  void total(int64_t i, double x) { totals[i] += x; }
  void addPair(double *p, Complex<double> x) { p[0] += x.re; p[1] += x.im; }
};
int main() {
  int trials;
  std::cin >> trials;
  std::cout << std::setprecision(17);
  for (int i = 0; i < trials; ++i) {
    Problem<double> p{};
    int relax;
    double start[3], keep[2], offset, g[3], out[3], bs[3], bk[2]{}, bo = 0;
    std::cin >> p.samples >> relax >> offset >> keep[0] >> keep[1];
    for (double &x : start) std::cin >> x;
    for (double &x : g) std::cin >> x;
    std::vector<double> drive(2*p.samples), dwell(p.samples), totals(6*p.samples),
      held(3*((p.samples + SEGMENT - 1)/SEGMENT));
    for (int j = 0; j < p.samples; ++j)
      std::cin >> drive[2*j] >> drive[2*j+1] >> dwell[j];
    p.points = 1; p.channels = 1; p.count = 1;
    p.drive = drive.data(); p.dwell = relax ? nullptr : dwell.data();
    p.keep = relax ? keep : nullptr; p.offset = &offset;
    p.start = start; p.out = out; p.by_out = g; p.kept = held.data();
    p.by_start = bs; p.by_keep = relax ? bk : nullptr; p.by_offset = &bo;
    Scalar env{totals};
    forward<Magnetization<double>, double>(p, env);
    backward<Magnetization<double>, double>(p, env);
    for (double x : out) std::cout << x << ' ';
    for (double x : bs) std::cout << x << ' ';
    for (double x : bk) std::cout << x << ' ';
    std::cout << bo;
    for (int j = 0; j < p.samples; ++j)
      std::cout << ' ' << totals[6*j] << ' ' << totals[6*j+1] << ' ' << totals[6*j+5];
    std::cout << '\n';
  }
}
"""


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def pulse_reference(p, relax, *, reversed_split=False):
    """Independent Rodrigues formula for an already discretized field."""
    m = p[:3]
    e1, e2, offset = p[3:6]

    def decay(m):
        return e2 * m[0], e2 * m[1], 1 + e1 * (m[2] - 1)

    for x, y, dt in zip(p[6::3], p[7::3], p[8::3], strict=True):
        if relax and not reversed_split:
            m = decay(m)
        axis = (x, y, offset if relax else offset * dt)
        angle = math.sqrt(dot(axis, axis))
        if angle:
            u = tuple(v / angle for v in axis)
            c, s = math.cos(angle), math.sin(angle)
            rotated = add(tuple(c * v for v in m), cross(u, m), s)
            m = add(rotated, u, (1 - c) * dot(u, m))
        if relax:
            m = decay(m)
            if reversed_split:
                m = decay(m)
    return m


def check_pulse_native(tmp_path, seed):
    source, binary = tmp_path / "pulse_probe.cpp", tmp_path / "pulse_probe"
    source.write_text(PROBE)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            str(ROOT),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    rng = random.Random(seed)
    cases = []
    inputs = ["64"]
    for i in range(64):
        # Exercise checkpoint boundaries: 31, 32, 33 and over two segments.
        n = (0, 1, 7, 31, 32, 33, 65)[i % 7]
        relax = i % 2
        start = tuple(rng.uniform(-0.5, 0.5) for _ in range(3))
        e1, e2 = rng.uniform(0.8, 1.0), rng.uniform(0.7, 1.0)
        offset = rng.uniform(-0.3, 0.3)
        field = tuple(
            v
            for _ in range(n)
            for v in (
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(0.5, 1.5),
            )
        )
        params = (*start, e1, e2, offset, *field)
        g = tuple(rng.uniform(-1, 1) for _ in range(3))
        dp = tuple(rng.uniform(-0.5, 0.5) for _ in params)
        cases.append((params, relax, g, dp))
        header = (n, relax, offset, e1, e2, *start, *g, *field)
        inputs.append(" ".join(map(str, header)))
    result = subprocess.run(
        [str(binary)],
        input="\n".join(inputs),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(cases)
    checks = 0
    worst = 0.0
    for (params, relax, g, dp), line in zip(cases, lines, strict=True):
        actual = list(map(float, line.split()))
        reference = pulse_reference(params, relax)
        for got, want in zip(actual[:3], reference, strict=True):
            close(got, want, 2e-8)
            worst = max(worst, abs(got - want))
            checks += 1
        # Directional check of *all* native gradient entries against direct
        # value-only displacements; absent inputs have zero native gradient.
        lo = pulse_reference(add(params, dp, -1e-6), relax)
        hi = pulse_reference(add(params, dp, 1e-6), relax)
        expected = dot(g, tuple((b - a) / 2e-6 for a, b in zip(lo, hi, strict=True)))
        assert len(actual[3:]) == len(params)
        got = dot(actual[3:], dp)
        close(got, expected, 3e-7)
        worst = max(worst, abs(got - expected))
        checks += 1
    # Moving the first half-relaxation to after the same sample changes output
    # even with the same coefficients, duration and rotation.
    p = (0.1, 0.2, 0.4, 0.8, 0.6, 0.0, 0.8, 0.0, 1.0)
    a = pulse_reference(p, True)
    b = pulse_reference(p, True, reversed_split=True)
    assert max(abs(x - y) for x, y in zip(a, b, strict=True)) > 1e-3
    return checks, worst


def test_native_sampled_pulse(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs g++ and UBSan")
    check_pulse_native(tmp_path, int(os.environ.get("MRLANG_DYNAMICS_SEED", "291")))


if __name__ == "__main__":
    seed = int(os.environ.get("MRLANG_DYNAMICS_SEED", "291"))
    count, error = check_derivatives(seed)
    test_discrete_contract_counterexamples()
    test_method_refinement()
    print(f"{count} discrete method/event derivative checks; max JVP error {error:.3g}")
    with tempfile.TemporaryDirectory() as work:
        count, error = check_pulse_native(pathlib.Path(work), seed)
        print(f"{count} native sampled pulse checks; max absolute error {error:.3g}")
