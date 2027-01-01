"""Check CPU and CUDA solver list permutations. Time each arm separately."""

import argparse
import os
import resource
import statistics
import time
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _loops, _native, _solvers


def problem(seed, shape, axis, device):
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    maps /= torch.linalg.vector_norm(maps, dim=0)
    dims = list(shape)
    dims[axis] = 1
    mask = (torch.rand(dims, generator=g) < 0.6).float()
    b = torch.randn(shape, dtype=torch.complex64, generator=g)
    return mr.Sense(maps.to(device), mask=mask.to(device)).N, b.to(device), maps, mask


def solve(kind, normal, b, count):
    if kind == "admm":
        return mr.admm(
            normal,
            b,
            mr.priors.L2(0.1),
            rho=1.0,
            iters=count,
            cg_iters=15,
            cg_tol=1e-7,
            precond=None,
        )
    if kind == "cg":
        return mr.cg(normal, b, lam=0.5, iters=24, check=2, tol=1e-5)
    pqr = "optimized" if kind == "pogm" else (1.0, 1.0, 4.0)
    return mr.fista(normal, b, mr.priors.L2(0.1), step=0.7, iters=count, pqr=pqr)


def error(kind, x, b, maps, mask, count):
    axes = (-3, -2, -1)
    w = maps.cdouble()

    def centered(fn, z):
        z = torch.fft.ifftshift(z, dim=axes)
        return torch.fft.fftshift(fn(z, dim=axes, norm="ortho"), dim=axes)

    def normal(z):
        k = centered(torch.fft.fftn, w * z)
        return (w.conj() * centered(torch.fft.ifftn, k * mask)).sum(0)

    x, b = x.cpu().cdouble(), b.cpu().cdouble()
    if kind == "cg":
        return float((normal(x) + 0.5 * x - b).norm() / b.norm())
    if kind == "admm":
        z = u = ref = torch.zeros_like(b)
        for _ in range(count):
            rhs = b + z - u
            # 0 <= N <= I with normalized maps and a binary mask. Richardson
            # contracts by at most 1/3 on N + I, independent of the native CG.
            for _ in range(24):
                ref = ref + (2 / 3) * (rhs - normal(ref) - ref)
            relaxed = 1.6 * ref - 0.6 * z + u
            z = relaxed / 1.1
            u = relaxed - z
        return float((x - ref).norm() / ref.norm())
    # Reference Python recurrence, independent of the C++ step list, layout and FFT.
    pqr = "optimized" if kind == "pogm" else (1.0, 1.0, 4.0)
    ref = _solvers._fista(
        normal,
        b,
        lambda z, s: z / (1 + 0.1 * s),
        torch.zeros_like(b),
        [(0.7, 0.7)] * count,
        None,
        1,
        pqr,
        None,
    )
    return float((x - ref).norm() / ref.norm())


KINDS = ("cg", "fista", "pogm")


def _verified(kind, normal, b, count, native):
    pack = _native.parts_of
    seen = []

    def observe(parts, *args):
        seen.append(getattr(parts, "placed", None) is not None)
        return pack(parts, *args)

    with patch.object(_native, "parts_of", observe):
        x = solve(kind, normal, b, count)
    if seen != [native]:
        raise RuntimeError(f"{kind} expected native={native}, observed {seen}")
    return x


def check(cases, admm, device):
    worst = dict.fromkeys(("admm",) if admm else KINDS, 0.0)
    for i in range(cases):
        kind = "admm" if admm else KINDS[i % 3]
        count = 4 + i % 8
        shape = (7 + i % 4, 9 + i % 5, 11 + i % 6)
        os.environ["MRLANG_PLACES"] = str(2 + i % 4)
        inputs = problem((6000 if admm else 5000) + i, shape, (i // 3) % 3, device)
        x = _verified(kind, *inputs[:2], count, True)
        e = error(kind, x, *inputs[1:], count)
        assert e < (1.1e-5 if kind == "cg" else 4e-6), (kind, i, e)
        worst[kind] = max(e, worst[kind])
    print("solves", cases, "max relative errors", worst)


def paired(admm, device, pairs=16):
    """Warm same-process runs in alternating order. Release images between runs."""
    os.environ["MRLANG_PLACES"] = "5"
    can_place = _loops._can_place
    clock = time.process_time if device == "cpu" else time.perf_counter
    normal, b, _, _ = problem(190, (48, 64, 32), 2, device)
    if pairs < 2 or pairs % 2:
        raise ValueError("use a positive even pair count to balance both orders")
    for kind in ("admm",) if admm else KINDS:
        times = {key: [] for key in ("legacy", "native")}
        for i in range(pairs + 1):
            for name in list(times)[:: (-1) ** i]:
                policy = can_place if name == "native" else lambda _: False
                with patch.object(_loops, "_can_place", policy):
                    if not i:
                        # Fail if the build bypassed placement in both arms.
                        _verified(kind, normal, b, 12, name == "native")
                        continue
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = clock()
                    solve(kind, normal, b, 12)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    times[name].append(1000 * (clock() - start))
        diffs = [
            new - old for old, new in zip(times["legacy"], times["native"], strict=True)
        ]
        print(
            kind,
            device + "_ms",
            {k: statistics.median(v) for k, v in times.items()},
            "paired_delta_ms",
            "quartiles",
            statistics.quantiles(diffs, method="inclusive"),
        )


def time_arm(kind, legacy, device):
    policy = (lambda _: False) if legacy else _loops._can_place
    os.environ["MRLANG_PLACES"] = "5"
    normal, b, maps, mask = problem(190, (48, 64, 32), 2, device)
    times = []
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    with patch.object(_loops, "_can_place", policy):
        for i in range(8):
            start = time.perf_counter()
            x = solve(kind, normal, b, 12)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
            if i < 7:
                del x
    if device == "cuda":
        print(
            "peak_allocated_bytes",
            torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes",
            torch.cuda.max_memory_reserved(),
        )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        kind,
        "legacy" if legacy else "native",
        "cold_ms",
        times[0],
        "warm_ms",
        statistics.median(times[1:]),
        "peak_kib",
        peak,
        "error",
        error(kind, x, b, maps, mask, 12),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cases", default=300, type=int)
    parser.add_argument("--time", choices=(*KINDS, "admm"))
    parser.add_argument("--admm", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ["MRLANG_HALVES"] = "0"
    if args.paired:
        paired(args.admm, args.device, args.pairs)
    elif args.time:
        time_arm(args.time, args.legacy, args.device)
    else:
        check(args.cases, args.admm, args.device)
