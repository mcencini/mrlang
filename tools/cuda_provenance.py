"""Reproducible compiler provenance in an AOT line library, without loading it."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import subprocess
from pathlib import Path

_TAG = b"MRLANG_CUDA_BUILD_V1:"
_MLIR = b"MRLANG_MLIR_BUILD_V1:"


def _version(binary):
    return (
        subprocess.check_output([binary, "--version"], text=True)
        .strip()
        .splitlines()[-1]
    )


def description(nvcc, cxx, cudart, flags, variant):
    """Fingerprint flags without publishing builder paths or environment values."""
    options = [
        (
            "<include>"
            if i and flags[i - 1] == "-I"
            else "<host>" if i and flags[i - 1] == "-ccbin" else f
        )
        for i, f in enumerate(flags)
    ]
    inject = [os.getenv(key) for key in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")]
    return dict(
        nvcc=_version(nvcc),
        host_compiler=subprocess.check_output(
            [cxx, "--version"], text=True
        ).splitlines()[0],
        cudart_sha256=hashlib.sha256(cudart.read_bytes()).hexdigest(),
        flags_sha256=hashlib.sha256(json.dumps([options, inject]).encode()).hexdigest(),
        variant=variant,
    )


def stamp(work: Path, cxx, info):
    """A retained, stripped-build-safe note. No CUDA runtime or new launch."""
    obj = work / "cuda_build.o"
    data = _TAG.decode() + json.dumps(info, sort_keys=True)
    source = (
        'extern "C" __attribute__((visibility("default"))) '
        "const char mrlang_cuda_build[] = " + json.dumps(data) + ";\n"
    )
    subprocess.run(
        [cxx, "-x", "c++", "-fPIC", "-c", "-", "-o", obj],
        input=source,
        text=True,
        check=True,
    )
    return obj


def read(library: Path):
    """Return no claim for old, malformed or ambiguous notes."""
    with library.open("rb") as f:
        if not os.fstat(f.fileno()).st_size:
            return None
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            start = data.find(_TAG)
            mlir = data.find(_MLIR)
            if mlir >= 0:
                if start >= 0 or data.find(_MLIR, mlir + 1) >= 0:
                    return None
                begin = mlir + len(_MLIR)
                digest = data[begin : begin + 64]
                if (
                    len(digest) == 64
                    and not digest.strip(b"0123456789abcdef")
                    and data[begin + 64 : begin + 65] == b"\x00"
                ):
                    return {"variant": "mlir", "pipeline_sha256": digest.decode()}
                return None
            if start < 0 or data.find(_TAG, start + 1) >= 0:
                return None
            start += len(_TAG)
            end = data.find(b"\x00", start, start + 4096)
            if end < 0:
                return None
            try:
                value = json.loads(data[start:end])
            except (ValueError, UnicodeError):
                return None
            fields = (
                "nvcc",
                "host_compiler",
                "cudart_sha256",
                "flags_sha256",
                "variant",
            )
            if isinstance(value, dict) and all(
                isinstance(value.get(k), str) and value[k] for k in fields
            ):
                return {k: value[k] for k in fields}
    return None
