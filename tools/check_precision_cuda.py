"""Inspect installed mrlang-cuda precision modules without a driver or compiler.

Run python -I tools/check_precision_cuda.py for the bounded artifact check.
With matching CPU and CUDA line wheels, add --catalog for the generated
precision forms or --distribution for the other shipped module ABIs too.
--device adds real device execution to the distribution check.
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


def recorded(dist, module, package="mrlang_cuda"):
    """Only wheel RECORD entries, including packed libraries, may be loaded."""
    name = f"{package}/_kernels/{module}_cuda.so"
    entries = [f for f in dist.files or () if str(f) in (name, name + ".xz")]
    if len(entries) != 1:
        raise ValueError(f"expected exactly one wheel entry for {name}")
    (entry,) = entries
    if entry.hash is None or entry.hash.mode != "sha256":
        raise ValueError(f"no SHA256 in RECORD for {entry}")
    path = Path(dist.locate_file(entry))
    if entry.size != path.stat().st_size:
        raise ValueError(f"RECORD size mismatch for {entry}")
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
    import mrlang as mr
    import torch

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


def forms():
    """Recreate existing catalog signatures using host descriptors, no device."""
    import mrlang as mr
    import torch
    from mrlang._linop import form
    from mrlang._runtime import symbol

    def name(op):
        return symbol(form(op, even=True, device="cuda", defer_phases=True)[0], True)

    kernels = []
    for shape in ((2, 3, 5), (2, 3, 5, 7)):
        maps = torch.zeros(shape, dtype=torch.complex64)
        for storage in (None, torch.bfloat16):
            coil = mr.Coils(maps, shape[1:], storage=storage)
            kernels.extend((name(coil), name(coil.H)))
            if len(shape) == 3 and storage is not None:
                mask = mr.Sampling(torch.zeros(shape[1:]), shape)
                normal = (mask @ mr.FFT(shape, axes=(1, 2)) @ coil).N
    if len(set(kernels)) != 8:
        raise ValueError("precision, rank or direction collapsed onto the same ABI")
    return kernels, name(normal), name(mr.RealPart((2, 3), 1))


def verify_loaded(path, loaded):
    """Compare actual bytes, including when the loader reuses an unpacked copy."""
    if path.suffix == ".xz":
        expected = hashlib.sha256()
        with lzma.open(path) as source:
            while chunk := source.read(1 << 20):
                expected.update(chunk)
    else:
        expected = sha256(path)
    if sha256(loaded).digest() != expected.digest():
        raise ValueError(f"loader selected unrecorded bytes for {path.name}")
    return expected.hexdigest()


def installed(dist, artifacts, full, device):
    import mrlang
    import torch
    from mrlang import _runtime as rt

    cpu = distribution("mrlang")
    lines = distribution("mrlang-cuda-lines")
    if len({d.version for d in (dist, cpu, lines)}) != 1:
        raise RuntimeError("install matching wheels")
    if (
        "mrlang/__init__.py" not in {str(f) for f in cpu.files or ()}
        or Path(mrlang.__file__).resolve()
        != Path(cpu.locate_file("mrlang/__init__.py")).resolve()
    ):
        raise RuntimeError("expected installed mrlang")

    def checked(stem, library, symbols=()):
        pair = lines, "mrlang_cuda_lines"
        if stem not in ("kernels", "lines", "lines_fast", "callbacks"):
            pair = dist, "mrlang_cuda"
        source, digest = recorded(pair[0], stem, pair[1])
        if library is None:
            raise ValueError(f"missing CUDA {stem} module")
        loaded = Path(library._name)
        actual = verify_loaded(source, loaded)
        for symbol in symbols:
            getattr(library, symbol)
        artifacts[stem] = dict(
            record_sha256=digest,
            unpacked_sha256=actual,
            unpacked_bytes=loaded.stat().st_size,
            symbols=list(symbols),
        )

    checked("runtime", rt.runtime("cuda"), ["mrlang_cuda_block"])
    for stem, symbols in MODULES.items():
        checked(stem, getattr(rt, f"{stem}_library")("cuda"), symbols)
    operators, normal, model = forms()
    kernels, models = rt._libraries("cuda", False)
    checked("kernels", kernels, operators)
    checked("models", models, [model])
    checked("lines", rt.lines(), [normal, "mrlang_lines_samples"])
    # The public callback loader probes the driver. Bind the same ABI here
    # without asking cuFFT whether callback linking works on this machine.
    callbacks = ctypes.CDLL(str(rt.kernel_path("callbacks_cuda.so")))
    checked(
        "callbacks", rt._lines_entries(callbacks), [normal, "mrlang_callbacks_ready"]
    )

    if full:
        fast = rt._fast_lines()
        checked("lines_fast", fast, ["mrlang_lines_archs"])
        if not rt.compiled_for(fast).strip():
            raise ValueError("no cuFFTDx architectures")
        for stem in (
            "block_transform",
            "low_rank",
            "wavelet",
            "pools",
            "pulse",
            "igrog",
            "inr",
            "series",
            "repeats",
            "similar",
            "moments",
            "real_filter",
        ):
            checked(stem, getattr(rt, f"{stem}_library")("cuda"))
        checked("networks", rt.network_library("cuda"))
        checked("solvers", rt.solver_library("cuda"))
        checked("solvers64", rt.solver_library("cuda", wide=True))
        checked("epg_adjoint", rt.adjoint_library("cuda"))
        # cuFFT is supplied by device PyTorch. Resolve its external calls only
        # on a card, but require the exported planning and execution entries.
        nufft = (
            rt.nufft_library("cuda")
            if device
            else ctypes.CDLL(str(rt.kernel_path("nufft_cuda.so")), mode=os.RTLD_LAZY)
        )
        checked(
            "nufft",
            nufft,
            [
                f"mrlang_cuda_nufft_{entry}"
                for entry in ("create", "plan", "samples", "apply", "take", "release")
            ],
        )
    exercise("cpu")
    if device:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        exercise("cuda")
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    else:
        peak = None
    if rt.jit_enabled() or rt.jit_compile_count():
        raise RuntimeError("unexpected kernel compilation")
    if not device and torch.cuda.is_initialized():
        raise RuntimeError("offline inspection initialized CUDA")
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--distribution", action="store_true")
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
        peak = None
        if args.catalog or args.distribution or args.device:
            if args.device:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "device execution requested but no card is available"
                    )
            peak = installed(
                dist, artifacts, args.distribution or args.device, args.device
            )
        print(
            json.dumps(
                dict(
                    version=dist.version,
                    device=args.device,
                    torch_peak_bytes=peak,
                    artifacts=artifacts,
                )
            )
        )


if __name__ == "__main__":
    main()
