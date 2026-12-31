"""CPU Cartesian reconstruction with a masked two-pass spatial prior."""

import itertools
import json
import math
import os
import random
import resource
import statistics
import tempfile
import time
from pathlib import Path

import mrlang as mr
import torch
import torch.nn.functional as F
from bench_stencil_plan import StoragePeak
from mrlang import _runtime

CASES = [(129, 128, 1, 3), (256, 256, 2, 4), (257, 193, 3, 5)]
METHODS = ["direct", "separable", "fft", "auto", "tight", "conv", "roll"]


def scene(case):
    h, w, r, stride = case
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
    )
    body = x.square() + 1.3 * y.square() < 0.66
    truth = (
        body.float() + 0.3 * ((x - 0.18).square() + y.square() < 0.07)
    ) * torch.exp(1j * (x + y.square()))
    maps = torch.stack(
        [
            (1 + 0.3 * (i * x + j * y)) * torch.exp(1j * (j * x + i * y))
            for i, j in [(1, 0), (0, 1), (-1, 0), (0, -1)]
        ]
    )
    maps = maps / maps.norm(dim=0)
    mask = torch.arange(h)[:, None]
    mask = ((mask % stride == 0) | (torch.minimum(mask, h - mask) < 6)).float()
    data = mask * torch.fft.fft2(maps * truth, norm="ortho")
    g = torch.Generator().manual_seed(287978 + h)
    data += mask * 0.003 * torch.randn(data.shape, dtype=data.dtype, generator=g)
    v = (
        torch.tensor(
            [math.comb(2 * r, k) for k in range(2 * r + 1)], dtype=torch.float32
        )
        / 4**r
    )
    taps = torch.outer(v, v).flatten()
    offsets = list(itertools.product(range(-r, r + 1), repeat=2))
    return truth, maps, mask, data, body, taps, offsets


def make(case, scene_data, method):
    truth, maps, mask, data, body, taps, offsets = scene_data
    r = case[2]
    if method == "roll":

        def step(z):
            return sum(
                a * z.roll((-i, -j), (0, 1))
                for a, (i, j) in zip(taps, offsets, strict=True)
            )

    elif method == "conv":

        def step(z):
            u = torch.view_as_real(z).movedim(-1, 0)[:, None]
            k = taps.view(1, 1, 2 * r + 1, 2 * r + 1)
            y = F.conv2d(F.pad(u, (r,) * 4, mode="circular"), k)
            return torch.complex(y[0, 0], y[1, 0])

    else:
        p = mr.plan_stencil_steps(
            truth,
            taps,
            offsets,
            boundary=("periodic",) * 2,
            steps=2,
            representation="auto" if method == "tight" else method,
        )
        return p, p.chosen
    return lambda x: step(step(x)), None


def reconstruct(inputs, prior):
    truth, maps, mask, data, body, _, _ = inputs
    x = torch.zeros_like(truth)
    for _ in range(6):
        res = data - mask * torch.fft.fft2(maps * x, norm="ortho")
        z = x + 0.85 * (maps.conj() * torch.fft.ifft2(res, norm="ortho")).sum(0)
        x = z + 0.08 * body * (prior(z) - z)
    return x


def reference(case, inputs):
    args = tuple(
        t.cdouble() if isinstance(t, torch.Tensor) and t.is_complex() else t
        for t in inputs
    )
    return reconstruct(args, make(case, args, "roll")[0])


def measure(case, method, bundle):
    inputs = scene(case)
    x = inputs[0]
    cap = x.nbytes * 7 // 4 if method == "tight" else None
    t = time.perf_counter()
    with mr.use_stencils(bundle), mr.memory(budget=cap):
        fn, c = make(case, inputs, method)
        setup = time.perf_counter() - t
        times = []
        for _ in range(8):
            start = time.perf_counter()
            out = reconstruct(inputs, fn)
            times.append(1000 * (time.perf_counter() - start))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with StoragePeak(*inputs[:-1]) as visible:
            reconstruct(inputs, fn)
        with StoragePeak(x, inputs[5]) as local:
            fn(x)
    expected = reference(case, inputs)
    error = float((out - expected).norm() / expected.norm())
    assert error < 3e-6 and not _runtime.jit_compile_count()
    return dict(
        case=case,
        method=method,
        setup_ms=1000 * setup,
        ms=times,
        warm_ms=statistics.median(times[1:]),
        rss_kib=rss,
        visible=visible.peak,
        local=local.peak,
        cap=cap,
        halo=c.halo_bytes if c else None,
        peak=c.peak_bytes if c else None,
        parts=c.parts if c else None,
        route=c.representation if c else method,
        error=error,
        nrmse=float((out - x).norm() / x.norm()),
    )


def child(fn):
    pid = os.fork()
    if not pid:
        try:
            torch.set_num_threads(1)
            print(json.dumps(fn()), flush=True)
        except Exception:
            import traceback

            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    if os.waitpid(pid, 0)[1]:
        raise RuntimeError("child process failed")


def main():
    with tempfile.TemporaryDirectory() as root:
        bundle = Path(root) / "stencils"

        def build():
            start = time.perf_counter()
            with mr.build_stencils(bundle):
                for case in CASES:
                    inputs = scene(case)
                    for method in METHODS[:5]:
                        with mr.memory(
                            budget=(
                                inputs[0].nbytes * 7 // 4 if method == "tight" else None
                            )
                        ):
                            make(case, inputs, method)[0](inputs[0])
            return dict(
                build_s=time.perf_counter() - start,
                bytes=sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()),
            )

        child(build)
        os.environ["MRLANG_JIT"] = "0"
        tasks = list(itertools.product(CASES, METHODS))
        random.Random(287978).shuffle(tasks)
        for case, method in tasks:
            child(lambda case=case, method=method: measure(case, method, bundle))


if __name__ == "__main__":
    main()
