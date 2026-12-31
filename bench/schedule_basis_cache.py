"""CPU development probe for independent matrix read and prefetch controls."""

import argparse
import ctypes
import json
import random
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "runtime/cuda/lines"


def instrument(text):
    """Same binary and plan. Change only the two independent count guards."""
    weigh = "weigh(op.before, j, a, b, c, from + j * F, v + j * *S, n);"
    ask = "ask(from + j * op.in.image + R, sizeof(cplx) * R);"
    edits = {
        "#define MRLANG_LINES_WAYS 8": """#define MRLANG_LINES_WAYS 8
static unsigned direct_limit = 8, prefetch_limit = 8, seen = 0;
static bool audit_cache = false;
extern "C" __attribute__((visibility("default"))) unsigned
mrlang_probe_cache(unsigned direct, unsigned prefetch, int audit) {
    unsigned previous = seen;
    seen = 0;
    direct_limit = direct;
    prefetch_limit = prefetch;
    audit_cache = audit;
    return previous;
}
static void mark_cache(unsigned bit) {
    if (audit_cache) __atomic_fetch_or(&seen, bit, __ATOMIC_RELAXED);
}""",
        "op.count < MRLANG_LINES_WAYS": "op.count < direct_limit",
        "op.op.count >= MRLANG_LINES_WAYS": "op.op.count >= prefetch_limit",
        "*S = F;\n\t\treturn from;": "mark_cache(1); *S = F;\n\t\treturn from;",
        weigh: weigh + "\n    mark_cache(2);",
        ask: "{ mark_cache(4); " + ask + " }",
    }
    for old, new in edits.items():
        if text.count(old) != 1:
            raise ValueError(f"source mismatch at {old}")
        text = text.replace(old, new)
    return text


def build(path):
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "any.cu"
        src.write_text(instrument((LINES / "any.cu").read_text()))
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-DMRLANG_LINES_LIBRARY",
                "-ffp-contract=fast",
                "-fno-math-errno",
                "-Wno-psabi",
                "-fopenmp-simd",
                "-I",
                str(LINES),
                "-march=native",
                "-fPIC",
                "-x",
                "c++",
                str(src),
                str(LINES / "support.cu"),
                "-shared",
                "-static-libstdc++",
                "-static-libgcc",
                "-Wl,--exclude-libs,ALL",
                "-Wl,-z,undefs",
                f"-Wl,--version-script={ROOT/'tools/own.map'}",
                "-lm",
                "-o",
                path,
            ],
            check=True,
        )


def problem(shape, frames, weighted, ncoils):
    import mrlang as mr
    import torch

    gen = torch.Generator().manual_seed(123)

    def draw(*size):
        return torch.randn(*size, dtype=torch.complex64, generator=gen)

    maps = draw(ncoils, *shape)
    basis = draw(5, frames)
    mask = (
        (torch.rand(frames, *shape, generator=gen) < 0.4).float() if weighted else None
    )
    back = mr.Sense(maps, basis=basis, mask=mask).H
    y = draw(*back.ishape)
    data = y.cdouble()
    if mask is not None:
        data *= mask
    axes = (-2, -1)
    images = torch.fft.ifft2(torch.fft.ifftshift(data, axes), norm="ortho")
    summed = (torch.fft.fftshift(images, axes) * maps.conj()[:, None]).sum(0)
    want = torch.einsum("cf,f...->c...", basis.cdouble().conj(), summed)
    return back, y, draw(*back.oshape), want


def coils(back, device):
    from mrlang import _composed

    ways = _composed.ways(back, device, lacking=False)
    plans = [
        p
        for name, p in ways.items()
        if not isinstance(p, str) and name.endswith(" / coils")
    ]
    if len(plans) != 1:
        raise AssertionError(list(ways))
    return plans[0]


MODES = {
    "copy": (1, 64),
    "copy_prefetch": (1, 1),
    "direct": (64, 64),
    "direct_prefetch": (64, 1),
    "default": (8, 8),
}


def expected_flags(frames, weighted):
    return {
        "stock": 0,
        **{
            name: (1 if frames < direct and not weighted else 2)
            | (4 if frames >= prefetch else 0)
            for name, (direct, prefetch) in MODES.items()
        },
    }


def ratio(times, a, b):
    pairs = sorted(x / y for x, y in zip(times[a], times[b], strict=True))
    return [pairs[len(pairs) // 4], median(pairs), pairs[3 * len(pairs) // 4]]


def measure(shape, frames, weighted, path, rounds, seed, ncoils):
    import torch

    from bench.schedule_named import library, metadata

    back, y, before, want = problem(shape, frames, weighted, ncoils)
    original = y.clone()
    plain = coils(back, y.device)
    with library(path) as case:
        probe = coils(back, y.device)
        if probe.way != plain.way or metadata(plain) != metadata(probe):
            raise AssertionError("different plan")
        set_mode = probe._lib.mrlang_probe_cache
        set_mode.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
        set_mode.restype = ctypes.c_uint
        flags = {}
        errors = {}
        out = torch.empty_like(before)
        times = {k: [] for k in [*MODES, "stock"]}
        for k in times:
            plan = plain if k == "stock" else probe
            mode = MODES.get(k, (8, 8))
            set_mode(*mode, 1)
            for add in (True, False):
                got = plan._apply_native(y, out.copy_(before), add=add)
                target = want + before if add else want
                err = float((got - target).norm() / target.norm())
                if not err < 2e-6 or not torch.equal(y, original):
                    raise AssertionError((k, add, err))
                errors[k] = max(errors.get(k, 0), err)
            flags[k] = set_mode(*mode, 0)
        if flags != expected_flags(frames, weighted):
            raise AssertionError((frames, weighted, flags))
        if not weighted:
            rng = random.Random(seed)
            for i in range(rounds + 2):
                for k in rng.sample(list(times), len(times)):
                    plan = plain if k == "stock" else probe
                    set_mode(*MODES.get(k, (8, 8)), 0)
                    start = perf_counter_ns()
                    plan._apply_native(y, out)
                    elapsed = perf_counter_ns() - start
                    if i >= 2:
                        times[k].append(elapsed / 1e6)
        return dict(
            case=case,
            coils=ncoils,
            seed=seed,
            shape=shape,
            frames=frames,
            weighted=weighted,
            way=probe.way,
            metadata=metadata(probe),
            frame_bytes=y.stride(1) * y.element_size(),
            flags=flags,
            error=errors,
            ms=times,
            ratios=(
                {}
                if weighted
                else {
                    a + "/" + b: ratio(times, a, b)
                    for a, b in (
                        ("direct", "copy"),
                        ("direct_prefetch", "copy_prefetch"),
                        ("copy_prefetch", "copy"),
                        ("direct_prefetch", "direct"),
                        ("default", "copy_prefetch" if frames >= 8 else "direct"),
                    )
                }
            ),
        )


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("probe", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=497)
    parser.add_argument("--multi", action="store_true")
    args = parser.parse_args()
    if args.build:
        build(args.probe)
    if args.multi:
        torch.set_num_threads(4)
        for shape in ((192, 192), (192, 194)):
            row = measure(shape, 20, False, args.probe, args.rounds, args.seed, 8)
            print(json.dumps(row, allow_nan=False), flush=True)
        return
    torch.set_num_threads(1)
    for shape in ((192, 192), (192, 194)):
        for f in (7, 8, 20):
            row = measure(shape, f, False, args.probe, args.rounds, args.seed, 4)
            print(json.dumps(row, allow_nan=False), flush=True)
    for f in (7, 8):
        print(
            json.dumps(
                measure((32, 34), f, True, args.probe, 0, args.seed, 4), allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
