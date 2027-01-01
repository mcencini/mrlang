"""Echo reconstruction under fixed coil storage, in a fresh CPU or CUDA process."""

import argparse
import json
import math
import statistics
import time
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _cg_steps, _native, _runtime

KINDS = ("cartesian", "noncartesian", "subspace", "off_resonance")
SHIFT = 0.06


class Scan:
    def __init__(self, n, kind, snr, seed=294254, *, device="cpu"):
        self.n, self.kind = n, kind
        g = torch.Generator().manual_seed(seed)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij"
        )
        roi = (x - 0.18) ** 2 + (y + 0.1) ** 2 < 0.33
        self.rate = 22 + 6 * x + 11 * roi
        self.field = 2 * y + 2 * roi
        self.water = torch.polar(0.9 + 0.1 * y + 0.12 * roi, 0.28 * x - 0.21 * y)
        self.times = torch.tensor([0.005, 0.014, 0.025])
        angles = torch.arange(4)[:, None, None] * math.pi / 2
        a, b = angles.cos(), angles.sin()
        maps = torch.polar(1 + 0.38 * (a * x + b * y), a * y - b * x)
        self.maps = maps / maps.norm(dim=0)
        f = 5 if kind in ("subspace", "off_resonance") else 3
        self.basis = (
            torch.fft.fft(torch.eye(f), norm="ortho")[:3]
            if f == 5
            else torch.eye(3, dtype=torch.complex64)
        )
        self.phase = (
            torch.exp(2j * torch.pi * 18 * (x - y) * self.times[:, None, None])
            if kind == "off_resonance"
            else None
        )
        axis = torch.arange(n) - n // 2
        grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).flip(-1)
        self.k = grid.float().repeat(f, 1, 1, 1)
        self.direct = kind in ("cartesian", "subspace")
        if not self.direct:
            self.k += 0.3 * (torch.rand(self.k.shape, generator=g) - 0.5)
        self.weights = 0.65 + 0.35 * torch.rand(f, n, n, generator=g)
        noise = torch.randn(4, f, n, n, dtype=torch.complex64, generator=g)
        self.noise = noise / noise.norm() / snr
        # Identical seeded inputs on both backends, including acquisition
        # noise. Do not initialize a device RNG or change the CPU fixtures.
        for key, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, key, value.to(device))

    def calibrate(self, acquire):
        self.noise = self.noise * acquire(self.signal(self.rate.new_zeros(2))).norm()

    def signal(self, z):
        rate = self.rate + 4 * z[0]
        field = self.field + z[1]
        return mr.MultiEcho(self.times, self.rate.shape)(
            torch.stack((rate, field, self.water))
        )

    def op(self, compact):
        kw = (
            dict(mask=self.weights)
            if self.direct
            else dict(
                traj=self.k,
                weights=self.weights,
                tolerance=1e-6,
                upsampling=2,
                toeplitz=False,
            )
        )
        op = mr.Sense(
            self.maps,
            basis=self.basis,
            storage=torch.bfloat16 if compact else torch.complex64,
            **kw,
        )
        return op if self.phase is None else op @ mr.Diagonal(self.phase)

    def outputs(self, x):
        t = self.times.to(x.real)
        cross = x[-1] * x[0].conj()
        # Positive echo magnitudes and a fixed principal phase branch.
        if (
            not bool(torch.isfinite(x).all())
            or float(x.detach().abs().min()) < 0.05
            or float(cross.detach().angle().abs().max()) >= math.pi - 0.1
        ):
            raise ValueError("outside magnitude or phase domain")
        slope = t - t.mean()
        rate = -torch.einsum("i,ijk->jk", slope, x.abs().log()) / slope.square().sum()
        field = torch.angle(x[-1] * x[0].conj()) / (2 * torch.pi * (t[-1] - t[0]))
        return rate, field, ((rate / 25) ** 2 + (field / 8) ** 2).mean()

    def solve(self, z, acquire, op, mode, checkpoint_every=None):
        y = acquire(self.signal(z)) + self.noise
        b = op.H(y)
        if mode == "implicit":
            if checkpoint_every is not None:
                raise ValueError("only finite solves have checkpoint segments")
            x = mr.cg(op.N, b, lam=SHIFT, iters=80, tol=1e-7, check=1)
        else:
            x = mr.cg_steps(
                op.N, b, lam=SHIFT, iters=mode, checkpoint_every=checkpoint_every
            )
        return x, b, self.outputs(x)

    def products(self, acquire, op, mode, checkpoint_every=None):
        z = self.rate.new_zeros(2, requires_grad=True)
        x, b, (r, h, loss) = self.solve(z, acquire, op, mode, checkpoint_every)
        (grad,) = torch.autograd.grad(loss, z, create_graph=True)
        hess = torch.stack(
            [
                torch.autograd.grad(a, z, retain_graph=i == 0)[0]
                for i, a in enumerate(grad)
            ]
        )
        return [v.detach() for v in (x, b, r, h, loss, grad, hess)]


def rms(x):
    return float(x.abs().square().mean().sqrt())


def rel(x, y):
    return float((x - y).norm() / y.norm())


def differences(result, ref):
    x, _, r, h, _, g, H = result
    u, _, s, f, _, v, V = ref
    return dict(
        image_rel=rel(x, u),
        phase_rad=rms((x * u.conj()).angle()),
        rate=rms(r - s),
        field_hz=rms(h - f),
        gradient_rel=rel(g, v),
        hessian_rel=rel(H, V),
    )


LIMITS = dict(
    image_rel=0.005,
    phase_rad=0.005,
    rate=0.08,
    field_hz=0.05,
    gradient_rel=0.02,
    hessian_rel=0.02,
)


def validate(result, ref):
    drift = differences(result, ref)
    for k, delta in drift.items():
        if not 0 <= delta <= LIMITS[k]:
            raise ArithmeticError(f"{k} drift {delta} exceeds {LIMITS[k]}")
    return drift


def iterations(scan, acquire, op, result):
    """Count normal applications in a separate on-device callback replay."""
    steps = []
    program = _native._program

    def counted(normal, pool):
        i = len(steps)
        steps.append(0)

        def apply(x):
            steps[i] += 1
            return normal(x)

        return program(apply, pool)

    with patch.object(_native, "_program", counted):
        replay = scan.products(acquire, op, "implicit")
    validate(replay, result)
    if len(steps) != 6 or not 0 < min(steps) <= max(steps) <= 80:
        raise AssertionError(
            f"expected six implicit solves of 1..80 steps, got {steps}"
        )
    return steps


def finite_calls(scan, acquire, op, result, interval):
    """Count primal and rematerialized normal evaluations outside timed calls."""
    applications = 0
    original = _cg_steps._cg_solver

    def counted(apply, *args):
        def run(x):
            nonlocal applications
            applications += 1
            return apply(x)

        return original(run, *args)

    with patch.object(_cg_steps, "_cg_solver", counted):
        replay = scan.products(acquire, op, 14, interval)
    for got, want in zip(replay, result, strict=True):
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-4)
    if interval is None and applications != 14:
        raise AssertionError(f"expected 14 finite normal calls, got {applications}")
    if interval is not None and applications <= 14:
        raise AssertionError("missing checkpoint replay")
    return applications


def _implicit(scan, acquire, op, rounds, elapsed):
    """Time one live result at a time, retaining only the last for comparison."""
    times = []
    for i in range(rounds + 1):
        start = time.perf_counter_ns()
        result = scan.products(acquire, op, "implicit")
        times.append(elapsed(start))
        if scan.rate.is_cuda:
            _check_device(result)
        if i < rounds:
            del result
    return result, times


def _check_device(products):
    if any(not t.is_cuda for t in products):
        raise RuntimeError("expected CUDA reconstruction and derivative outputs")
    count = _runtime.jit_compile_count()
    if count:
        raise RuntimeError(
            f"expected compiler-free CUDA replay, got {count} JIT compilations"
        )
    return count


def measure(n, kind, snr, compact, rounds, budget, device="cpu"):
    import resource

    if n < 3 or snr <= 0 or rounds < 1:
        raise ValueError("use a grid of at least three, positive SNR and repeats")
    torch.set_num_threads(1)

    def peak():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    cuda = torch.device(device).type == "cuda"
    extra = {}
    if cuda:
        extra.update(
            device=torch.cuda.get_device_name(device),
            capability=torch.cuda.get_device_capability(device),
            torch=torch.__version__,
            cuda=torch.version.cuda,
        )
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def elapsed(start):
        if cuda:
            torch.cuda.synchronize(device)
        return (time.perf_counter_ns() - start) / 1e6

    pre = peak()
    with mr.memory(budget):
        start = time.perf_counter_ns()
        scan = Scan(n, kind, snr, device=device)
        acquire = scan.op(False)
        op = scan.op(compact)
        scan.calibrate(acquire)
        setup = elapsed(start)
        result, times = _implicit(scan, acquire, op, rounds, elapsed)
        measured = peak()
        jit = _runtime.jit_compile_count()
        if cuda:
            extra.update(
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device),
            )
        # Replay counts represent requests, not native launches.
        counts = iterations(scan, acquire, op, result)
        x, b, r, h, loss, g, H = result
        residual = rel(op.N(x) + SHIFT * x, b)
        if not residual < 3e-6 or not rel(H, H.T) < 1e-4:
            raise ArithmeticError("residual or Hessian symmetry")
        with torch.no_grad():
            truth = scan.signal(scan.rate.new_zeros(2))
            y = acquire(truth) + scan.noise
            original = rel(acquire.N(x) + SHIFT * x, acquire.H(y))
        full = scan.products(acquire, acquire, "implicit")
        drift = validate(result, full)
        early = scan.products(acquire, op, 2)
        late = scan.products(acquire, op, 14)
        late_drift = validate(late, result)
        if cuda:
            # Measure the same finite solve with and without recomputation.
            # Report incremental PyTorch allocations, excluding live outputs.
            for label, interval in (("finite", None), ("checkpoint", 4)):
                samples, peaks = [], []
                for _ in range(rounds + 1):
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    base = torch.cuda.memory_allocated(device)
                    start = time.perf_counter_ns()
                    replay = scan.products(acquire, op, 14, interval)
                    samples.append(elapsed(start))
                    peaks.append(torch.cuda.max_memory_allocated(device) - base)
                    _check_device(replay)
                    for got, want in zip(replay, late, strict=True):
                        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-4)
                    del got, replay
                extra[label] = dict(
                    warm_ms=samples[1:],
                    peak_bytes=max(peaks[1:]),
                    median_ms=statistics.median(samples[1:]),
                    normal_calls=finite_calls(scan, acquire, op, late, interval),
                )
            extra["total_jit"] = _check_device((*full, *early, *late))
    return dict(
        size=n,
        kind=kind,
        snr=snr,
        storage="bf16" if compact else "fp32",
        budget=budget,
        setup_ms=setup,
        first_ms=times[0],
        median_ms=statistics.median(times[1:]),
        warm_ms=times[1:],
        pre_kib=pre,
        peak_kib=measured,
        jit=jit,
        steps=counts,
        rate_rmse=rms(r - scan.rate),
        rate_bias=float((r - scan.rate).mean()),
        field_rmse=rms(h - scan.field),
        field_bias=float((h - scan.field).mean()),
        phase_rmse=rms((x * truth.conj()).angle()),
        image_rel=rel(x, truth),
        loss=float(loss),
        gradient=g.tolist(),
        hessian=H.tolist(),
        residual=residual,
        original_residual=original,
        drift=drift,
        early=differences(early, result),
        late=late_drift,
        **extra,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--snr", type=int, required=True)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--rounds", type=int, default=5)
    opts = parser.parse_args()
    print(
        json.dumps(
            measure(
                opts.size,
                opts.kind,
                opts.snr,
                opts.compact,
                opts.rounds,
                opts.budget,
                opts.device,
            ),
            allow_nan=False,
        )
    )
