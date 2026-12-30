"""First experiment producer: separate eager factors and compiled A/H/N.

One process per case/backend/operator. CPU or CUDA. This is a development
diagnostic, not the held-out #412 schedule evaluator. It never generates or
draws held-out cases. Run explicitly chosen cases on an available device.
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch


def build(args):
    """Create reproducible weights on the CPU, then move them to the target."""
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    shape = tuple(args.shape)
    c, k, t = args.coils, args.rank, args.frames
    dev = torch.device(args.device)
    dtype = torch.complex64
    maps = torch.randn(c, *shape, dtype=dtype, generator=g)
    maps /= maps.abs().square().sum(0).sqrt().clamp_min(1e-10)
    basis = None
    if k:
        basis = torch.linalg.qr(torch.randn(t, k, dtype=dtype, generator=g)).Q
    mask = (
        torch.rand(*((t,) + shape if k else shape), generator=g) < args.keep
    ).float()
    x = torch.randn(*((k,) + shape if k else shape), dtype=dtype, generator=g)
    y = torch.randn(c, *((t,) + shape if k else shape), dtype=dtype, generator=g)
    return maps, mask, basis, x, y, dev


def eager(maps, mask, basis, ndim):
    """Independent orthonormal centred Fourier encoding, materializing frames."""
    axes = tuple(range(-ndim, 0))

    def fft(x, inverse=False):
        fn = torch.fft.ifftn if inverse else torch.fft.fftn
        return torch.fft.fftshift(
            fn(torch.fft.ifftshift(x, dim=axes), dim=axes, norm="ortho"), dim=axes
        )

    def forward(x):
        z = fft((maps[:, None] if basis is not None else maps) * x)
        if basis is not None:
            z = torch.einsum("tk,ck...->ct...", basis, z)
        return z * mask

    def adjoint(y):
        z = y * mask
        if basis is not None:
            z = torch.einsum("tk,ct...->ck...", basis.conj(), z)
        z = fft(z, inverse=True)
        return ((maps[:, None] if basis is not None else maps).conj() * z).sum(0)

    return forward, adjoint, lambda x: adjoint(forward(x))


def native(maps, mask, basis, x, composed):
    import mrlang as mr

    C = mr.Coils(maps[:, None] if basis is not None else maps, tuple(x.shape))
    nd = maps.ndim - 1
    F = mr.FFT(C.oshape, axes=tuple(range(-nd, 0)), centred=True)
    ops = [C, F]
    if basis is not None:
        ops.append(mr.Mix(basis, F.oshape, axis=1))
    ops.append(mr.Sampling(mask, ops[-1].oshape))
    A = ops[0]
    for op in ops[1:]:
        A = op @ A

    def by_factors(v, adjoint=False):
        for op in reversed(ops) if adjoint else ops:
            v = (op.H if adjoint else op)(v)
        return v

    if composed:
        return (A, A.H, A.N), A
    return (
        by_factors,
        lambda y: by_factors(y, True),
        lambda x: by_factors(by_factors(x), True),
    ), A


def peak_rss():
    """Process lifetime high-water RSS (Linux/macOS); not allocator peak."""
    try:
        import resource

        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(raw if platform.system() == "Darwin" else raw * 1024)
    except ImportError:
        return None


def measure(args):
    row = {
        "schemaVersion": 1,
        "case": args.case,
        "revision": args.revision,
        "scope": "development",
        "configuration": {
            "shape": args.shape,
            "coils": args.coils,
            "rank": args.rank,
            "frames": args.frames,
            "keep": args.keep,
            "seed": args.seed,
            "precision": "complex64",
            "operator": args.operator,
            "device": args.device,
            "torch": torch.__version__,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "rtol": args.rtol,
        },
        "backend": args.backend,
    }
    try:
        maps, mask, basis, x, y, dev = build(args)
        row["configuration"]["device_name"] = (
            torch.cuda.get_device_name(dev)
            if dev.type == "cuda"
            else platform.processor()
        )
        row["configuration"]["platform"] = platform.platform()
        # All backends use the same samples. Hash on the host before transfer.
        hasher = hashlib.sha256()
        for v in (maps, mask, basis, x, y):
            if v is not None:
                hasher.update(v.contiguous().numpy().tobytes())
        row["input_sha256"] = hasher.hexdigest()
        sync = (
            (lambda: torch.cuda.synchronize(dev))
            if dev.type == "cuda"
            else lambda: None
        )
        start = time.perf_counter()
        wm = maps.to(dev)
        sm = mask.to(dev)
        bm = None if basis is None else basis.to(dev)
        xm, ym = x.to(dev), y.to(dev)
        if args.backend == "torch":
            functions = eager(wm, sm, bm, len(args.shape))
            A = None
        else:
            functions, A = native(wm, sm, bm, xm, args.backend == "mr-composed")
        i = ["forward", "adjoint", "normal"].index(args.operator)
        fn, inp = functions[i], ym if i == 1 else xm
        sync()
        row["setup_ms"] = (time.perf_counter() - start) * 1000
        with torch.no_grad():  # mutable weights must retain tensor version counters
            for _ in range(args.warmup):
                fn(inp)
            sync()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
                row["device_baseline_bytes"] = int(torch.cuda.memory_allocated(dev))
            times = []
            for _ in range(args.repeats):
                sync()
                before = time.perf_counter_ns()
                out = fn(inp)
                sync()
                times.append((time.perf_counter_ns() - before) / 1e6)
                del out  # avoid retaining previous output during next measured call
            row["evaluation_ms"] = times
            row["median_ms"] = statistics.median(times)
            row["host_rss_peak_bytes"] = peak_rss()
            row["host_rss_scope"] = (
                "process lifetime with host setup, before double reference"
            )
            if dev.type == "cuda":
                row["device_peak_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(dev)
                )
                row["device_peak_reserved_bytes"] = int(
                    torch.cuda.max_memory_reserved(dev)
                )
                row["device_memory_scope"] = (
                    "PyTorch allocator peak incl. resident data; not driver peak"
                )
            # Numerical validation is not part of the measured calls.
            actual = fn(inp).detach().cpu().to(torch.complex128)
        reference_elements = y.numel()
        if reference_elements > args.max_reference_elements:
            row.update(
                status="missing", reason="double reference exceeds explicit element cap"
            )
            return row
        ref_input = (y if i == 1 else x).to(torch.complex128)
        reference = eager(
            maps.to(torch.complex128),
            mask,
            None if basis is None else basis.to(torch.complex128),
            len(args.shape),
        )[i](ref_input)
        denom = reference.norm().item()
        if denom == 0:
            row.update(status="failed", reason="zero reference norm")
            return row
        error = float((actual - reference).norm().item() / denom)
        if not math.isfinite(error):
            row.update(status="incorrect", reason="nonfinite relative L2 error")
            return row
        row["relative_l2"] = error
        if A is not None:
            try:
                row["plan"] = str((A, A.H, A.N)[i].plan(args.device))
                row["plan_scope"] = (
                    "composed operator; not actual factor-by-factor execution"
                    if args.backend == "mr-factors"
                    else "composed operator"
                )
            except Exception as exc:
                row["plan_unavailable_reason"] = str(exc)
        row["status"] = "ok" if error <= args.rtol else "incorrect"
        if row["status"] != "ok":
            row["reason"] = "relative L2 error exceeds declared tolerance"
    except torch.cuda.OutOfMemoryError as exc:
        row.update(status="oom", reason=str(exc))
    except Exception as exc:
        # Absence of a compiled kernel is not an accuracy pass. Do not silently
        # substitute another operator. Exceptions remain failed and inspectable.
        row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument("--revision", required=True, help="exact source/build revision")
    ap.add_argument(
        "--backend", choices=["torch", "mr-factors", "mr-composed"], required=True
    )
    ap.add_argument(
        "--operator", choices=["forward", "adjoint", "normal"], default="normal"
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shape", nargs="+", type=int, required=True)
    ap.add_argument("--coils", type=int, required=True)
    ap.add_argument("--rank", type=int, default=0, help="0=no temporal subspace")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--keep", type=float, required=True)
    ap.add_argument(
        "--seed",
        type=int,
        required=True,
        help="explicit development seed; never #412 held-out",
    )
    ap.add_argument("--rtol", type=float, required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--max-reference-elements", type=int, default=2**24)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (
        len(args.shape) not in (2, 3)
        or min(args.shape) < 2
        or args.coils < 1
        or args.rank < 0
        or args.frames < args.rank
        or (args.rank == 0 and args.frames != 0)
        or not 0 < args.keep <= 1
        or args.warmup < 1
        or args.repeats < 3
        or args.rtol <= 0
        or args.max_reference_elements < 1
    ):
        ap.error("invalid shape/coil/rank/sampling/timing/tolerance")
    row = measure(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(row["status"], args.out)
    return int(row["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
