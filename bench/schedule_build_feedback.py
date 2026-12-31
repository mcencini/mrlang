"""Compile one development unit and compare static resource diagnostics.

No linking, launches, device access or inference about runtime traffic. The
assembler log, resource table and ELF must come from the same invocation.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from bench.schedule_launch_limits import requirements
from tools.machine_code import SAID


def stack_usage(table):
    """Read GCC and Clang -fstack-usage. Keep the compiler's function identity."""
    out = {}
    for line in table.splitlines():
        # clang uses file:line:symbol, GCC file:line:column:signature.
        location, size, mode = line.split("\t")
        match = re.fullmatch(r".+?:[0-9]+:(?:[0-9]+:)?(.+)", location)
        if not match or match[1] in out or not size.isdecimal():
            raise ValueError(f"ambiguous stack diagnostic: {line}")
        if mode not in ("static", "dynamic", "dynamic,bounded"):
            raise ValueError(f"unknown stack qualifier: {mode}")
        out[match[1]] = {
            "stack_bound": None if mode == "dynamic" else int(size),
            "qualifier": mode,
        }
    return out


def _counter(pattern, row):
    matches = re.findall(pattern, row)
    if len(matches) > 1:
        raise ValueError(f"ambiguous counter: {pattern}")
    return int(matches[0]) if matches else None


def _sections(pattern, text):
    pieces = re.split(pattern, text, flags=re.M)
    rows = {}
    for name, row in zip(pieces[1::2], pieces[2::2], strict=True):
        if name in rows:
            raise ValueError(f"duplicate diagnostics for {name}")
        rows[name] = row
    return rows


def cuda_usage(arch, elf, usage, log):
    """Attach diagnostics by exact name. Keep frame size separate from STACK."""
    limits = requirements(elf, arch)
    if any(sm != arch for sm in re.findall(r"entry function '\S+' for '(\S+)'", log)):
        raise ValueError("assembler target mismatch")
    if usage.count("Resource usage:") > 1:
        raise ValueError("multiple resource images")
    resources = _sections(r"^[ \t]*Function (\S+):[ \t]*$", usage)
    properties = _sections(r"^ptxas info\s*: Function properties for (\S+)[ \t]*$", log)
    result = {}
    for name, bounds in limits.items():
        table = resources.get(name, "")
        # Don't attribute another function's 'Used' line or a helper's
        # spill counts to this entry. The properties line owns one row.
        lines = properties.get(name, "").strip().splitlines()
        row = lines[0] if lines else ""
        result[name] = {
            **bounds,
            "registers": _counter(r"\bREG:(\d+)\b", table),
            "stack": _counter(r"\bSTACK:(\d+)\b", table),
            "local": _counter(r"\bLOCAL:(\d+)\b", table),
            "static_shared": _counter(r"\bSHARED:(\d+)\b", table),
            "frame": _counter(SAID["frame"], row),
            "spill_stores": _counter(SAID["spill"], row),
            "spill_loads": _counter(r"\b(\d+) bytes spill loads", row),
        }
    return result


def _read(*cmd):
    return subprocess.check_output(cmd, text=True)


def compile_ptx(source, tools, arch, cap):
    ptxas, dump = tools / "ptxas", tools / "cuobjdump"
    versions = [_read(tool, "--version").splitlines()[-2] for tool in (ptxas, dump)]
    if not all("release 12.6," in version for version in versions):
        raise ValueError("expected CUDA 12.6 tools")
    flags = ["-v", f"-arch={arch}"]
    if cap is not None:
        flags.append(f"--maxrregcount={cap}")
    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / "unit.cubin"
        log = subprocess.run(
            [ptxas, *flags, source, "-o", image],
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        ).stderr
        facts = cuda_usage(
            arch, _read(dump, "-elf", image), _read(dump, "-res-usage", image), log
        )
    return dict(versions=versions, flags=flags, functions=facts)


def compile_host(source, compiler):
    flags = ["-O3", "-mno-red-zone", "-fstack-usage", "-c"]
    with tempfile.TemporaryDirectory() as work:
        obj = Path(work) / "unit.o"
        _read(compiler, *flags, source, "-o", obj)
        facts = stack_usage(obj.with_suffix(".su").read_text())
    return dict(
        version=_read(compiler, "--version").splitlines()[0],
        target=_read(compiler, "-dumpmachine").strip(),
        flags=flags,
        functions=facts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    target = parser.add_subparsers(dest="target", required=True)
    cuda = target.add_parser("cuda")
    cuda.add_argument("tools", type=Path)
    cuda.add_argument("--arch", nargs="+", required=True)
    cuda.add_argument("--caps", type=int, nargs="+", default=[])
    host = target.add_parser("x86")
    host.add_argument("compilers", nargs="+")
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if args.target == "cuda":
        builds = [
            compile_ptx(args.source, args.tools, arch, cap)
            for arch in args.arch
            for cap in [None, *args.caps]
        ]
    else:
        builds = [compile_host(args.source, c) for c in args.compilers]
    print(json.dumps(dict(source_sha256=digest, builds=builds), indent=2))


if __name__ == "__main__":
    main()
