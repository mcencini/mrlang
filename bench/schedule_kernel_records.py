"""Opt-in observations of one chosen or forced plan (#412 S1).

Keep the profiler out of selection. Match full launch names to the selected
library. For a PTX-only build, a local compilation describes the offline
compiler, not necessarily what the driver loaded.
"""

import json
import math
import os
import re
import subprocess
import tempfile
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


def _offline(library, arch, wanted, work):
    from tools.machine_code import texts

    files = texts(library, work / "ptx")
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
            row["registers_per_thread"] is not None
            and reg != row["registers_per_thread"]
        ):
            row["stack_unknown"] = "register counts disagree or are incomplete"
        elif "STACK" not in counts:
            row["stack_unknown"] = "stack unreported"
        else:
            row["stack_bytes"] = counts["STACK"]


def annotated(launches, library, arch):
    """Attach compiled facts to fresh profiler rows, even without a card."""
    from mrlang import _packed

    rows = [dict(row, stack_bytes=None) for row in launches]
    if not rows:
        return rows
    if library is None:
        return [dict(row, stack_unknown="no single passes library") for row in rows]
    try:
        library = Path(library).resolve()
        source = dict(architecture=arch, library_sha256=_packed.content(library))
        dump = _run("cuobjdump", "-res-usage", "-all", library)
        if "Fatbin elf code:" in dump:
            source["origin"] = "embedded cubin"
            records = list(_functions(dump, arch))
        else:
            source["origin"] = "offline PTX compilation"
            source["ptxas"] = _run("ptxas", "--version").strip().splitlines()[-1]
            with tempfile.TemporaryDirectory() as work:
                records = list(
                    _offline(library, arch, {r["kernel"] for r in rows}, Path(work))
                )
    except (OSError, subprocess.SubprocessError) as error:
        return [dict(row, stack_unknown=str(error)) for row in rows]
    _join(rows, records, source)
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
            blocks=grid and math.prod(grid),
            threads=block and math.prod(block),
            shared_bytes=args.get("shared memory"),
            registers_per_thread=args.get("registers per thread"),
        )


def observe(x):
    """Pass to _composed.told on an idle process. One extra execution on CUDA."""
    import torch
    from mrlang import _apply, _composed, _runtime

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
        for launch in launches:
            launch["libraries"] = _runtime.identity(device.type)
        library = way._lib._name if passes else None
        return annotated(launches, library, f"sm_{major}{minor}") or None

    return record
