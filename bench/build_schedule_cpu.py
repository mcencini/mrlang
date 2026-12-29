"""Reproduce the focused Linux CPU builds from a saved experiment manifest.

Run in a clean worktree at the manifest revision after building the compiler
and installing rewrite_cpu.so. The compiler and source must match. These
libraries are only for the recorded direct routes, not general use.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    manifest = json.loads(parser.parse_args().manifest.read_text())
    root = Path.cwd()
    out = root / "src/mrlang/_kernels"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != manifest["source"]:
        parser.error(f"wrong source revision {head}")
    if not (out / "rewrite_cpu.so").is_file():
        parser.error("build the compiler and install rewrite_cpu.so first")
    if any(p.name != "rewrite_cpu.so" for p in out.glob("*.so*")):
        parser.error("use a fresh checkout without other compiled libraries")

    os.environ.pop("NVCC", None)
    os.environ.update(MRLANG_JIT="0", OMP_NUM_THREADS="1")
    sys.path[:0] = [str(root / name) for name in ("src", "tools")]
    import build_kernels
    import build_lines
    import build_modules
    from mrlang import _compile, _runtime

    host = _compile.host_target()
    if host.name != "linux-x86_64" or _runtime.cpu_level() != manifest["cpu"]:
        parser.error("this experiment requires the recorded Linux CPU level")
    # Restrict the build scripts' platform table in this process only.
    target = replace(host, levels=(manifest["cpu"],))
    _compile.TARGETS[host.name] = target
    sys.argv = ["build_modules.py", "--only", "call", "rules"]
    build_modules.main()
    _compile.build_runtime("cpu", out / "runtime_cpu.so", target)

    build_kernels.every_form_is_there()
    forms = {}
    for text, even in build_kernels.both_parities(build_kernels.catalog()):
        name = _compile.symbol(text, even)
        if even and name in manifest["plain"]:
            forms[name] = (text, even)
    if sorted(forms) != sorted(manifest["plain"]):
        parser.error("the recorded forms are missing from the even catalog")
    ordered = [forms[name] for name in sorted(forms)]
    build_kernels.build("kernels", "cpu", ordered, out, target)

    # Submit every recorded input, including those expected to be declined.
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for unit in build_lines.emitted(folder, names=set(forms)):
            if not build_lines.for_processors(unit):
                unit.unlink()
        submitted = sorted(p.stem for p in folder.glob("*.mlir"))
        accepted = sorted(p.stem for p in folder.glob("*.cu"))
        if submitted != sorted(forms) or accepted != sorted(manifest["lines"]):
            parser.error(f"unexpected line coverage {submitted=}, {accepted=}")
        build_lines.host(out, folder)

    print(f"{head} built {len(forms)} plain and {len(accepted)} host line forms")


if __name__ == "__main__":
    main()
