"""Opt-in observations of one chosen or forced plan (#412 S1).

Keep the profiler out of selection. Match full launch names to the selected
library. For a PTX-only build, a local compilation describes the offline
compiler, not necessarily what the driver loaded.
"""

import json
import math
import mmap
import os
import re
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path


def _run(tool, *args, data=None):
    sibling = Path(os.environ.get("NVCC", "nvcc")).with_name(tool)
    return subprocess.run(
        [sibling if sibling.exists() else tool, *args],
        input=data,
        capture_output=True,
        check=True,
        text=True,
        timeout=90,
    ).stdout


def _names(symbols):
    """Match either the complete mangled name or its full demangling."""
    symbols = sorted(symbols)
    try:
        aliases = _run("c++filt", data="".join(s + "\n" for s in symbols)).splitlines()
    except (OSError, subprocess.SubprocessError):
        aliases = []
    result = {s: {s} for s in symbols}
    if len(symbols) == len(aliases):
        for s, alias in zip(symbols, aliases, strict=True):
            result.setdefault(alias, set()).add(s)
    return result


def _functions(dump, arch):
    """Resource records of embedded cubins of exactly this architecture."""
    for image in dump.split("Fatbin elf code:")[1:]:
        if not re.search(rf"(?m)^arch\s*=\s*{re.escape(arch)}\s*$", image):
            continue
        yield from _usage(image)


def _usage(image):
    for name, line in re.findall(r"(?m)^\s*Function (\S+):\s*\n([^\n]*)", image):
        yield name, {
            k: int(v) for k, v in re.findall(r"\b(REG|STACK|SHARED):(\d+)\b", line)
        }


def _images(library):
    """The same compressed PTX records as mgpuModuleLoadJIT, without loading."""
    with library.open("rb") as f:
        if not library.stat().st_size:
            return
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            pos = 0
            while (at := data.find(b"MRZ1", pos)) >= 0:
                pos = at + 12
                if pos > len(data):
                    raise ValueError("truncated MRZ1 header")
                raw, packed = struct.unpack_from("<II", data, at + 4)
                if pos + packed > len(data) or not 0 < raw <= 128 << 20:
                    raise ValueError("invalid MRZ1 lengths")
                decoder = zlib.decompressobj(-15)
                text = decoder.decompress(data[pos : pos + packed], raw + 1)
                if len(text) != raw or not decoder.eof or decoder.unused_data:
                    raise ValueError("invalid MRZ1 payload")
                yield text.rstrip(b"\0").decode()
                pos += packed


def _offline(library, arch, wanted, work, images=None):
    from tools.machine_code import texts

    if images is None:
        files = texts(library, work / "ptx")
    else:
        files = {}
        for i, text in enumerate(images):
            files[i] = work / f"{i}.ptx"
            files[i].write_text(text)
    units = {
        p: set(re.findall(r"\.entry\s+([\w$]+)", p.read_text())) for p in files.values()
    }
    names = _names(set().union(*units.values()))
    needed = set().union(*(names.get(n, set()) for n in wanted))
    for path, symbols in units.items():
        if symbols & needed:
            obj = work / "unit.cubin"
            _run("ptxas", "-arch=" + arch, path, "-o", obj)
            yield from _usage(_run("cuobjdump", "-res-usage", obj))


def _join(rows, records, source):
    records = list(records)
    names = _names({name for name, _ in records})
    for row in rows:
        possible = names.get(row["kernel"], set())
        matches = [(s, r) for s, r in records if s in possible]
        if len(matches) != 1:
            row["stack_unknown"] = (
                "ambiguous symbol" if matches else "no matching symbol"
            )
            continue
        symbol, counts = matches[0]
        reg = counts.get("REG")
        row["compiled"] = dict(
            source,
            symbol=symbol,
            registers_per_thread=reg,
            static_shared_bytes=counts.get("SHARED"),
        )
        if (
            row.get("registers_per_thread") is not None
            and reg != row["registers_per_thread"]
        ):
            row["stack_unknown"] = "register counts disagree or are incomplete"
        elif "STACK" not in counts:
            row["stack_unknown"] = "stack unreported"
        else:
            row["stack_bytes"] = counts["STACK"]


def _source(library, arch, wanted):
    """Match native images first, even for libraries containing both ELF and PTX."""
    from mrlang import _packed

    from tools import cuda_provenance

    library = Path(library).resolve()
    source = dict(
        architecture=arch,
        library_sha256=_packed.content(library),
        library=library.name,
        build=cuda_provenance.read(library),
    )
    # Native fatbins may contain the four tag bytes incidentally.
    built = source["build"]
    images = list(_images(library)) if not built or built["variant"] == "mlir" else []
    if images:
        source["format"] = "MRZ1"
    dump = "" if images else _run("cuobjdump", "-res-usage", "-all", library)
    native = list(_functions(dump, arch))
    names = _names({name for name, _ in native})
    missing = wanted.difference(names)
    yield dict(source, origin="embedded cubin"), native
    if missing and (
        "Fatbin elf code:" not in dump or ".ptx" in _run("cuobjdump", "-lptx", library)
    ):
        compiler = _run("ptxas", "--version").strip().splitlines()
        with tempfile.TemporaryDirectory() as work:
            records = list(_offline(library, arch, missing, Path(work), images or None))
        yield dict(
            source,
            origin="offline PTX compilation",
            ptxas=compiler[-1] if compiler else None,
        ), [(sym, info) for sym, info in records if sym not in names]


def annotated(launches, library, arch):
    """Attach compiled facts to fresh profiler rows, even without a card."""
    rows = []
    for launch in launches:
        row = dict(launch, stack_bytes=None)
        for key in ("compiled", "stack_unknown"):
            row.pop(key, None)
        rows.append(row)
    if not rows:
        return rows
    if library is None:
        return [dict(row, stack_unknown="no passes library") for row in rows]
    if not re.fullmatch(r"sm_[0-9]+[af]?", arch):
        raise ValueError("expected an sm architecture")
    files = [library] if isinstance(library, str | Path) else library
    wanted = {r["kernel"] for r in rows}
    matches = [[] for _ in rows]
    errors = []
    for file in sorted({Path(f).resolve() for f in files}):
        try:
            for source, records in _source(file, arch, wanted):
                if not records:
                    continue
                copies = [dict(row) for row in rows]
                _join(copies, records, source)
                for found, row in zip(matches, copies, strict=True):
                    if row.get("stack_unknown") != "no matching symbol":
                        found.append(row)
        except (OSError, ValueError, zlib.error, subprocess.SubprocessError) as error:
            errors.append(str(error))
    for row, found in zip(rows, matches, strict=True):
        if len(found) > 1:
            row["stack_unknown"] = "ambiguous symbol across libraries"
        elif errors:
            row["stack_unknown"] = "incomplete library coverage: " + "; ".join(errors)
        elif not found:
            row["stack_unknown"] = "no matching symbol"
        else:
            row.update(found[0])
    return rows


def _launches(events, index):
    kernels = [
        e
        for e in events
        if e.get("cat") == "kernel" and e.get("args", {}).get("device") == index
    ]
    for event in sorted(kernels, key=lambda e: e["ts"]):
        args = event["args"]
        grid, block = args.get("grid"), args.get("block")
        yield dict(
            kernel=event["name"],
            device=index,
            source="torch.profiler",
            stream=args.get("stream"),
            correlation=args.get("correlation"),
            grid=grid,
            block=block,
            blocks=grid and math.prod(grid),
            threads=block and math.prod(block),
            shared_bytes=args.get("shared memory"),
            registers_per_thread=args.get("registers per thread"),
        )


def observe(x):
    """Pass to _composed.told on an idle process. One extra execution on CUDA."""
    import torch
    from mrlang import _apply, _composed, _cuda_target, _runtime

    @torch.no_grad()
    def record(device, way):
        if (
            x.device.type != device.type
            or device.index not in (None, x.device.index)
            or x.dtype != torch.complex64
            or tuple(x.shape) != tuple(way.ishape)
            or x.layout != torch.strided
        ):
            raise ValueError(
                "expected complex64 plan input of the same shape and device"
            )
        if device.type != "cuda" or torch.version.hip:
            return None
        if device.index is None and x.device.index != torch.cuda.current_device():
            raise ValueError("input must be on the current device")
        passes = isinstance(way, _composed.Composed)
        with torch.cuda.device(x.device):
            given = x.clone(memory_format=torch.contiguous_format)
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as seen:
                if passes:
                    way._apply_native(given)
                else:
                    _apply._run(way, given)
                torch.cuda.synchronize()
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "trace.json"
                seen.export_chrome_trace(str(path))
                events = json.loads(path.read_text())["traceEvents"]
            major, minor = torch.cuda.get_device_capability(x.device)
        launches = list(_launches(events, x.device.index))
        from copy import deepcopy

        for launch in launches:
            launch["libraries"] = _runtime.identity(device.type)
            launch["target"] = deepcopy(_cuda_target.facts(x.device.index))
            launch["deployment"] = _cuda_target.identity(x.device.index)
        library = (
            way._lib._name
            if passes
            else [
                lib._name
                for lib in [
                    *_runtime.line_libraries(),
                    *_runtime._CATALOGS.get(("cuda", False), ()),
                    *(
                        lib
                        for lib in _runtime._JIT.values()
                        if str(lib._name).endswith("_cuda.so")
                    ),
                ]
            ]
        )
        return annotated(launches, library, f"sm_{major}{minor}") or None

    return record


def _fixture(device):
    """Fixed asymmetric SENSE normal independent of any scheduling corpus."""
    import mrlang as mr
    import torch

    shape = (16, 24, 32)
    i = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
    maps = torch.stack(
        [torch.complex((i / n).sin(), (i / (n + 1)).cos()) for n in (13, 17, 19, 23)]
    ).cfloat()
    x = torch.complex((i / 29).cos(), (i / 37).sin()).cfloat()
    mask = (0.25 + 0.125 * (i % 7)).float()

    def centered(fn, z):
        return torch.fft.fftshift(fn(torch.fft.ifftshift(z), norm="ortho"))

    expected = sum(
        coil.conj()
        * centered(
            torch.fft.ifftn,
            mask.double().square() * centered(torch.fft.fftn, coil * x.cdouble()),
        )
        for coil in maps.cdouble()
    )
    return mr.Sense(maps.to(device), mask=mask.to(device)).N, x.to(device), expected


def audit(device, *, calibrate=False):
    """Profile only after checking a complete public application."""
    import dataclasses
    import statistics

    import torch
    from mrlang import _choices, _composed, _cuda_target, _runtime, _wisdom

    from bench.schedule_trace import decision

    if device.type != "cuda" or torch.version.hip:
        raise ValueError("the launch audit needs CUDA")
    if _runtime.jit_enabled():
        raise ValueError("run with MRLANG_JIT=0 to test the installed artifacts")
    with torch.no_grad(), torch.cuda.device(device):
        fresh = _choices.calibrate(device) if calibrate else None
        op, x, expected = _fixture(device)
        y = op(x).cpu().cdouble()
        error = float((y - expected).norm() / expected.norm())
        if not math.isfinite(error) or error > 2e-5:
            raise ValueError(f"SENSE normal relative error {error}")
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(7):
            start.record()
            for _ in range(32):
                op(x)
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) / 32)
        peak = torch.cuda.max_memory_allocated(device) - before
        row = decision(_composed.told(op, device, observe=observe(x)))
        kernels = [k for c in row["candidates"] for k in c.get("kernels") or []]
        if not row["selected"] or not kernels:
            raise ValueError("missing selected plan or CUDA profiler launches")
        profile = _choices.raw(device)
        name = _choices.name(device)
        measured = _wisdom.get("machines", name)
        if fresh is not None and (measured is None or profile != fresh):
            raise RuntimeError("fresh CUDA rates unavailable to the planner")
        return dict(
            plan=row,
            relative_l2=error,
            median_ms=statistics.median(times),
            batches_ms_per_call=times,
            torch_peak_extra_bytes=peak,
            machine=name,
            rates=dataclasses.asdict(profile),
            calibration=_cuda_target.calibration(measured),
            arithmetic=_cuda_target.arithmetic(),
            missing_stack=sum(k["stack_bytes"] is None for k in kernels),
            launches=len(kernels),
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="visible CUDA ordinal")
    parser.add_argument(
        "--library", type=Path, action="append", help="offline library (repeatable)"
    )
    parser.add_argument("--arch", help="offline target, e.g. sm_86")
    parser.add_argument(
        "--kernel", action="append", help="offline full kernel name (repeatable)"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="refresh local CUDA rates before planning",
    )
    args = parser.parse_args()
    if args.arch or args.kernel or args.library:
        if args.calibrate:
            parser.error("--calibrate needs a CUDA device, not offline inputs")
        if not (args.arch and args.kernel and args.library):
            parser.error("offline inspection needs --library, --arch and --kernel")
        report = annotated(
            [dict(kernel=k) for k in args.kernel], args.library, args.arch
        )
    else:
        import torch

        report = audit(torch.device("cuda", args.device), calibrate=args.calibrate)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
