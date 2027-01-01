"""Reproduce #186 with #1010's existing gridding forms, without extending the catalog.

Run each GPU route in a fresh process against the same CUDA installation.
The separate route suppresses only the map fusion at a gridded boundary.
Use --check on a small grid to verify A, its adjoint and the normal by
direct complex128 Fourier sums including the actual BF16 rounding.
"""

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

import mrlang as mr
from mrlang import _apply, _composed, _gridded, _runtime

_TESTS = str(pathlib.Path(__file__).parents[1] / "src" / "tests")
sys.path.insert(0, _TESTS)
try:
    from card_memory import Taken, peak
finally:
    sys.path.remove(_TESTS)


def spokes(count: int, samples: int) -> torch.Tensor:
    """Directions of a golden-angle volume, in cycles per field of view."""
    i = torch.arange(count) + 0.5
    z, turn = 1 - 2 * i / count, i * 2.399963
    ring = (1 - z**2).sqrt()
    way = torch.stack([z, ring * turn.sin(), ring * turn.cos()], -1)
    return way[:, None] * torch.linspace(-0.5, 0.5, samples)[:, None]


@contextmanager
def _route(route):
    # General off-grid passes can take this product too. Keep them enabled
    # for the public diagnostic, and isolate the gridding comparison in
    # separate processes without changing any production setting.
    with ExitStack() as stack:
        if route != "public":
            stack.enter_context(
                patch.object(_composed, "_off_grid", lambda *args, **kwargs: None)
            )
        if route == "separate":
            stack.enter_context(_separate())
        yield


def _separate():
    around = _gridded._around

    def stop_at_maps(order):
        found = []
        for f in around(order):
            if isinstance(getattr(f, "op", f), mr.Coils):
                break
            found.append(f)
        return found

    return patch.object(_gridded, "_around", stop_at_maps)


def _matrix(shape, traj):
    if math.prod(shape) * traj.numel() // 3 > 4_000_000:
        raise ValueError("--check needs a small shape and sample count")
    axes = [(torch.arange(n, dtype=torch.float64) - n // 2) / n for n in shape]
    places = torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1]).flatten(1)
    args = traj.cpu().double().reshape(-1, 3) @ places
    return torch.exp((-2j * math.pi) * args) / math.sqrt(math.prod(shape))


def _reference(matrix, rows, maps, phase, x, way):
    maps = maps.cdouble().flatten(2)
    if phase is not None:
        maps = maps * phase.cdouble().flatten(1)
    rows = rows.cdouble().repeat_interleave(len(matrix) // rows.shape[1], dim=1)
    a = x.cpu().cdouble()
    if way != "A.H":
        z = a.reshape(-1, matrix.shape[1])
        a = ((maps * z) @ matrix.T * rows).sum(1)
    if way != "A":
        z = (a.reshape(len(maps), 1, -1) * rows.conj()) @ matrix.conj()
        a = (maps.conj() * z).sum((0, 1) if phase is not None else 0)
    return a


def _check_route(ops, route):
    steps = [type(op).__name__ for op in ops]
    if route != "public":
        gridded = [op for op in ops if isinstance(op, _gridded.Gridded)]
        bank = any(
            isinstance(getattr(f, "op", f), mr.Coils) for g in gridded for f in g.parts
        )
        fused = route == "fused"
        if not gridded or bank != fused or (len(steps) == 1) != fused:
            raise RuntimeError(f"unexpected {route} CUDA plan {steps}")
    return steps


def _measure(op, x, repeats, expected, route):
    device = x.device
    card = device.type == "cuda"
    y = op(x)
    plan = _apply._plan(op, device)
    steps = _check_route([step.op for step in plan.steps], route)
    error = None
    if expected is not None:
        want = expected.reshape(y.shape)
        error = float((y.cpu() - want).norm() / want.norm())
        if not error < 8e-4:
            raise ValueError(f"{route} relative L2 error {error}")
    del y
    if card:
        torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        y = op(x)
        if card:
            torch.cuda.synchronize(device)
        times.append(1000 * (time.perf_counter() - start))
        del y
    counted, taken = peak(lambda: op(x)) if card else (None, None)
    return dict(
        steps=steps,
        relative_l2=error,
        best_ms=min(times),
        median_ms=statistics.median(times),
        allocator_mib=counted,
        device_mib=taken,
    )


def run(args):
    with _route(args.route):
        return _run(args)


@torch.no_grad()
def _run(args):
    device = torch.device(args.device)
    card = device.type == "cuda"
    if _runtime.jit_enabled():
        raise ValueError("use MRLANG_JIT=0 with the installed gridding catalog")
    if not card and (args.route != "public" or args.free_mib):
        raise ValueError("map fusion and --free-mib require CUDA")
    if (
        card
        and device.index is not None
        and device.index != torch.cuda.current_device()
    ):
        raise ValueError("select the card with CUDA_VISIBLE_DEVICES")
    shape = tuple(args.shape or (args.size,) * 3)
    if (
        min(*shape, args.coils, args.rank, args.frames, args.spokes, args.repeat) < 1
        or args.rank > args.frames
    ):
        raise ValueError("positive counts and rank <= frames required")
    if args.free_mib is not None:
        if args.free_mib <= 0:
            raise ValueError("--free-mib must be positive")
        torch.zeros(1, device=device)
        free = torch.cuda.mem_get_info()[0]
        if free < args.free_mib * 2**20:
            raise RuntimeError("insufficient free device memory to reproduce the cap")
        ballast = Taken(free - args.free_mib * 2**20)  # noqa: F841
    g = torch.Generator().manual_seed(0)

    def cplx(*size):
        return torch.randn(*size, dtype=torch.complex64, generator=g).to(device)

    traj = spokes(args.frames * args.spokes, 2 * shape[-1]) * torch.tensor(shape[::-1])
    traj = traj.reshape(args.frames, -1, 3).to(device)
    basis = torch.linalg.qr(torch.randn(args.frames, args.rank, generator=g))[0]
    rows = basis.T.contiguous().to(device)
    if args.layout == "transposed":
        bank = cplx(args.rank, args.coils, *shape).transpose(0, 1)
    else:
        bank = cplx(args.coils, 1 if args.layout == "shared" else args.rank, *shape)
    matrix = _matrix(shape, traj) if args.check else None
    samples = []
    for storage in (None, torch.bfloat16):
        maps = mr.Coils(bank, (args.rank, *shape), storage)
        F = mr.NUFFT(
            traj,
            maps.oshape,
            basis=rows,
            toeplitz=False,
            upsampling=args.upsampling,
            tolerance=args.tolerance,
        )
        phase = cplx(args.rank, *shape)
        for p in (None, phase):
            A = F @ maps
            if p is not None:
                A = A @ mr.Multiply(p, shape)
            for way, op in (("A", A), ("A.H", A.H), ("A.H A", A.H @ A)):
                x = cplx(*op.ishape)
                want = None
                if matrix is not None:
                    raw = bank.cpu()
                    if storage:
                        raw = torch.view_as_complex(
                            torch.view_as_real(raw).to(storage).float()
                        )
                    want = _reference(
                        matrix, rows.cpu(), raw, None if p is None else p.cpu(), x, way
                    )
                result = _measure(op, x, args.repeat, want, args.route)
                samples.append(
                    dict(
                        operation=way,
                        phase=p is not None,
                        storage="bf16" if storage else "complex64",
                        map_stride=maps.weights.stride(),
                        **result,
                    )
                )
    return dict(
        shape=shape,
        rank=args.rank,
        coils=args.coils,
        frames=args.frames,
        spokes=args.spokes,
        layout=args.layout,
        input_stride=bank.stride(),
        route=args.route,
        repeat=args.repeat,
        upsampling=args.upsampling,
        tolerance=args.tolerance,
        hardware=torch.cuda.get_device_name(device) if card else None,
        device=str(device),
        free_mib=args.free_mib,
        libraries=_runtime.identity(device.type),
        rows=samples,
    )


def regressions(baseline, trial):
    def config(data):
        return {k: v for k, v in data.items() if k not in ("rows", "route")}

    if (baseline["route"], trial["route"]) != ("separate", "fused") or config(
        baseline
    ) != config(trial):
        raise ValueError("need matching separate and fused reports")
    if len(baseline["rows"]) != 12:
        raise ValueError("need all twelve measurements")
    failed = []
    for old, new in zip(baseline["rows"], trial["rows"], strict=True):
        row = {k: new[k] for k in ("operation", "storage", "phase", "map_stride")}
        if any(old[k] != value for k, value in row.items()):
            raise ValueError("mismatched measurement")
        for field in ("best_ms", "device_mib"):
            if new[field] > old[field]:
                failed.append(
                    dict(**row, metric=field, separate=old[field], fused=new[field])
                )
    return failed


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--shape", nargs=3, type=int, metavar=("Z", "Y", "X"))
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--spokes", type=int, default=48, help="per frame")
    p.add_argument("--tolerance", type=float, default=1e-3)
    p.add_argument("--upsampling", type=float, choices=(1.25, 2.0), default=1.25)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument(
        "--layout", choices=("varying", "shared", "transposed"), default="varying"
    )
    p.add_argument("--route", choices=("public", "fused", "separate"), default="public")
    p.add_argument("--check", action="store_true")
    p.add_argument("--free-mib", type=int)
    p.add_argument(
        "--compare",
        type=pathlib.Path,
        help="separate report to check against a fused run",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    args = arguments()
    report = json.dumps(run(args), indent=2, allow_nan=False)
    print(report)
    if args.compare:
        failures = regressions(json.loads(args.compare.read_text()), json.loads(report))
        if failures:
            sys.exit(json.dumps(failures, indent=2))
