"""Inspect installed mrlang-cuda precision modules without a driver or compiler.

Run python -I tools/check_precision_cuda.py for the bounded artifact check.
Add --device with the matching CPU and CUDA line wheels for live execution.
"""

import argparse
import base64
import ctypes
import hashlib
import json
import lzma
import os
import shutil
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

MODULES = {
    "formula": ("mrlang_cuda_formula", "mrlang_cuda_formula_most"),
    "sampled": ("mrlang_cuda_sampled", "mrlang_cuda_sampled_gram"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h


def recorded(dist, module):
    """Only wheel RECORD entries, including packed libraries, may be loaded."""
    name = f"mrlang_cuda/_kernels/{module}_cuda.so"
    entries = [f for f in dist.files or () if str(f) in (name, name + ".xz")]
    if len(entries) != 1:
        raise ValueError(f"expected exactly one wheel entry for {name}")
    (entry,) = entries
    if entry.hash is None or entry.hash.mode != "sha256":
        raise ValueError(f"no SHA256 in RECORD for {entry}")
    path = Path(dist.locate_file(entry))
    h = sha256(path)
    if base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode() != entry.hash.value:
        raise ValueError(f"RECORD mismatch for {entry}")
    return path, h.hexdigest()


def inspect(dist, temporary):
    evidence = {}
    for module, symbols in MODULES.items():
        path, digest = recorded(dist, module)
        if path.suffix == ".xz":
            dst = temporary / path.stem
            with lzma.open(path) as source, dst.open("xb") as target:
                shutil.copyfileobj(source, target)
            path = dst
        lib = ctypes.CDLL(str(path))
        for symbol in symbols:
            getattr(lib, symbol)
        if module == "formula":
            capacity = lib.mrlang_cuda_formula_most
            capacity.argtypes, capacity.restype = [ctypes.c_int64], ctypes.c_int64
            if min(capacity(0), capacity(1)) <= 0:
                raise ValueError("empty CUDA formula program")
        evidence[module] = dict(
            record_sha256=digest,
            unpacked_bytes=path.stat().st_size,
            unpacked_sha256=sha256(path).hexdigest(),
        )
    return evidence


def exercise(device):
    import torch

    import mrlang as mr

    g = torch.Generator().manual_seed(151254)
    atoms = torch.randn(513, 32, generator=g, dtype=torch.complex64)
    atoms[-1] = atoms[0]
    x = atoms[[0, 77, 102, 512]].T * (0.25 - 0.3j)
    x[:, -1] = 0
    ref = atoms.cdouble() / atoms.cdouble().norm(dim=1, keepdim=True)
    ids = (ref.conj() @ x.cdouble()).abs().argmax(0)
    result = mr.Dictionary(atoms).match(x.to(device))
    torch.testing.assert_close(result.index.long().cpu(), ids)
    selected = atoms[ids].T.cdouble()
    scale = (selected.conj() * x).sum(0) / selected.abs().square().sum(0)
    torch.testing.assert_close(result.scale.cpu(), scale.cfloat(), rtol=2e-5, atol=2e-6)

    maps = torch.randn(5, 16, 24, generator=g, dtype=torch.complex64)
    v = torch.randn(16, 24, generator=g, dtype=torch.complex64)
    for storage in (None, torch.bfloat16):
        op = mr.Coils(maps.to(device), v.shape, storage=storage)
        rows = (
            maps
            if storage is None
            else torch.view_as_complex(torch.view_as_real(maps).bfloat16().float())
        )
        expected = rows.cdouble() * v
        got = op(v.to(device))
        torch.testing.assert_close(got.cpu(), expected.cfloat(), rtol=2e-5, atol=2e-6)
        back = (rows.cdouble().conj() * expected).sum(0)
        torch.testing.assert_close(op.H(got).cpu(), back.cfloat(), rtol=2e-5, atol=2e-6)


def live(dist, artifacts):
    import torch

    import mrlang
    from mrlang import _runtime

    cpu = distribution("mrlang")
    lines = distribution("mrlang-cuda-lines")
    if len({d.version for d in (dist, cpu, lines)}) != 1:
        raise RuntimeError("install matching wheels")
    if (
        Path(mrlang.__file__).resolve()
        != Path(cpu.locate_file("mrlang/__init__.py")).resolve()
    ):
        raise RuntimeError("expected installed mrlang")
    if not torch.cuda.is_available():
        raise RuntimeError("device execution requested but no card is available")
    if _runtime.lines() is None:
        raise RuntimeError("missing installed CUDA lines")
    for name in MODULES:
        lib = getattr(_runtime, f"{name}_library")("cuda")
        if (
            lib is None
            or sha256(Path(lib._name)).hexdigest() != artifacts[name]["unpacked_sha256"]
        ):
            raise RuntimeError(f"expected installed CUDA {name} library")
    exercise("cpu")
    exercise("cuda")
    if _runtime.jit_enabled() or _runtime.jit_compile_count():
        raise RuntimeError("unexpected kernel compilation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("run with python -I to exclude source checkouts")
    for key in list(os.environ):
        if key.startswith("MRLANG_"):
            del os.environ[key]
    with tempfile.TemporaryDirectory() as work:
        os.environ.update(
            PATH=work,
            MRLANG_JIT="0",
            MRLANG_WISDOM="0",
            MRLANG_OPT=str(Path(work) / "missing"),
            XDG_CACHE_HOME=work,
        )
        dist = distribution("mrlang-cuda")
        artifacts = inspect(dist, Path(work))
        if args.device:
            live(dist, artifacts)
        print(
            json.dumps(
                dict(version=dist.version, device=args.device, artifacts=artifacts)
            )
        )


if __name__ == "__main__":
    main()
