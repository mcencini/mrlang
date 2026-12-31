"""CPU development comparison of temporal subspace contractions at fixed rank."""

import ctypes as ct
import json
import shutil
import subprocess
import tempfile
import weakref
from ctypes.util import find_library
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch


def library(folder):
    soname = find_library("dnnl")
    include = Path(torch.__file__).parent / "include"
    if (
        not soname
        or not shutil.which("g++")
        or not (include / "oneapi/dnnl/dnnl.hpp").exists()
    ):
        raise RuntimeError("needs oneDNN 3, g++ and oneDNN headers")
    path = Path(folder) / "product.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{include}",
            str(Path(__file__).with_suffix(".cpp")),
            f"-l:{soname}",
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = ct.CDLL(str(path))
    lib.prepare.argtypes = [ct.c_int] * 4 + [
        ct.POINTER(ct.c_char_p),
        ct.POINTER(ct.c_size_t),
    ]
    lib.prepare.restype = ct.c_void_p
    lib.contract.argtypes = [ct.c_void_p] * 4
    lib.contract.restype = ct.c_int
    lib.release_product.argtypes = [ct.c_void_p]
    lib.release_product.restype = None
    return lib


def channels(x):
    return torch.view_as_real(x).flatten(1)


def complex_image(x):
    return torch.view_as_complex(x.view(len(x), -1, 2))


def tracked(x):
    return (
        x.requires_grad or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
    )


class Native:
    """One fixed real basis and one contiguous complex image shape. Serial use."""

    def __init__(self, lib, w, sites, *, bf16=True):
        if (
            w.ndim != 2
            or w.dtype != torch.float32
            or w.device.type != "cpu"
            or tracked(w)
            or not torch.isfinite(w).all()
            or not 0 < sites < 2**30
            or not 0 < min(w.shape) <= max(w.shape) < 2**31
        ):
            raise ValueError(
                "need a fixed finite real CPU basis and positive site count"
            )
        self.shape = w.size(1), sites
        self._w = w.to(
            torch.bfloat16 if bf16 else torch.float32,
            copy=True,
            memory_format=torch.contiguous_format,
        )
        if not self._w.isfinite().all():
            raise ArithmeticError("basis out of range")
        name = ct.c_char_p()
        scratch = ct.c_size_t()
        self._handle = lib.prepare(
            *w.shape, 2 * sites, int(bf16), ct.byref(name), ct.byref(scratch)
        )
        if not self._handle:
            raise RuntimeError("oneDNN refused matmul")
        weakref.finalize(self, lib.release_product, self._handle)
        self._execute = lib.contract
        self.implementation = name.value.decode()
        self.scratch = scratch.value
        if bf16 and not ("bf16" in self.implementation or "amx" in self.implementation):
            raise RuntimeError(f"unverified BF16 execution: {self.implementation}")

    def pack(self, x):
        if (
            x.shape != self.shape
            or x.device.type != "cpu"
            or x.dtype != torch.complex64
            or tracked(x)
            or not x.is_contiguous()
            or x.is_conj()
            or x.is_neg()
        ):
            raise ValueError("need a fixed contiguous complex64 CPU frame matrix")
        return channels(x).to(self._w.dtype)

    def __call__(self, x):
        return self.product(self.pack(x))

    def product(self, packed):
        k, sites = self.shape
        if (
            packed.shape != (k, sites * 2)
            or packed.dtype != self._w.dtype
            or packed.device.type != "cpu"
            or not packed.is_contiguous()
            or packed.is_neg()
            or tracked(packed)
        ):
            raise ValueError("invalid packed operand")
        out = torch.empty((len(self._w), sites), dtype=torch.complex64, device="cpu")
        if self._execute(
            self._handle, self._w.data_ptr(), packed.data_ptr(), out.data_ptr()
        ):
            raise RuntimeError("oneDNN execution failed")
        return out


def phantom(frames, rank, sites):
    t = torch.linspace(0.01, 0.8, frames, dtype=torch.float64)
    r = torch.linspace(0.3, 4, sites, dtype=torch.float64)
    # SVD and generation stay wide. A real basis can process both channels.
    grid = torch.linspace(0.25, 4.25, 256, dtype=torch.float64)
    u = torch.linalg.svd(torch.exp(-t[:, None] * grid), full_matrices=False).U
    w = u[:, :rank].mT.float().contiguous()
    signal = torch.exp(-t[:, None] * r + 0.4j * r)
    noise = torch.randn(
        signal.shape, dtype=signal.dtype, generator=torch.Generator().manual_seed(254)
    )
    return w, (signal + 0.001 * noise).cfloat(), t, r


def rate(w, y, t):
    # Fixed high-SNR development phantom, log-linear least squares.
    d = t - t.mean()
    log_signal = (w.mT.cdouble() @ y.cdouble()).abs().log()
    return -(d @ log_signal) / d.square().sum()


def errors(w, t, r, y, ref, reference_rate):
    if not torch.isfinite(y).all():
        raise ArithmeticError("nonfinite subspace product")
    estimated = rate(w, y, t)
    if not torch.isfinite(estimated).all():
        raise ArithmeticError("invalid log-linear fit")
    return dict(
        relative=float((y - ref).norm() / ref.norm()),
        rate_drift=float((estimated - reference_rate).square().mean().sqrt()),
        rate_error=float((estimated - r).square().mean().sqrt()),
    )


def decision(stats, coeff_limit, rate_limit):
    # Empirical feasibility on this acquisition only.
    valid = [
        k
        for k, s in stats.items()
        if s["relative"] <= coeff_limit and s["rate_drift"] <= rate_limit
    ]
    return dict(
        relative_limit=coeff_limit,
        rate_limit=rate_limit,
        accepted=valid,
        fastest=min(valid, key=lambda k: stats[k]["median_ms"], default=None),
    )


def compare(lib, frames, rank, sites, rounds=10):
    import mrlang as mr

    if torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled(
        "cpu"
    ):
        raise ValueError("need full FP32 controls")
    w, x, t, r = phantom(frames, rank, sites)
    ref = w.cdouble() @ x.cdouble()
    rr = rate(w, ref, t)
    modes = {
        "mix": lambda: mr.Mix(w, x.shape),
        "storage": lambda: mr.Mix(w, x.shape, storage=torch.bfloat16),
        "mm": lambda: lambda z: complex_image(w @ channels(z)),
        "dnnl32": lambda: Native(lib, w, sites, bf16=False),
        "native": lambda: Native(lib, w, sites),
    }
    methods = {}
    stats = {}
    for mode, make in modes.items():
        start = perf_counter_ns()
        op = methods[mode] = make()
        setup = perf_counter_ns()
        y = op(x)
        end = perf_counter_ns()
        stats[mode] = dict(
            setup_ms=(setup - start) / 1e6,
            first_ms=(end - setup) / 1e6,
            **errors(w, t, r, y, ref, rr),
        )
        if isinstance(op, Native):
            stats[mode].update(
                implementation=op.implementation, scratch_bytes=op.scratch
            )
    native = methods["native"]
    packed = native.pack(x)
    torch.testing.assert_close(native.product(packed), y, atol=0, rtol=0)
    times = {key: [] for key in modes}
    packs = []
    products = []
    for i in range(rounds):
        order = list(modes)
        offset = i % len(order)
        for key in order[offset:] + order[:offset]:
            start = perf_counter_ns()
            answer = methods[key](x)
            times[key].append((perf_counter_ns() - start) / 1e6)
            del answer
        start = perf_counter_ns()
        packed = native.pack(x)
        mid = perf_counter_ns()
        output = native.product(packed)
        end = perf_counter_ns()
        packs.append((mid - start) / 1e6)
        products.append((end - mid) / 1e6)
        del output
    for key in modes:
        stats[key].update(median_ms=median(times[key]), warm_ms=times[key])
    return dict(
        frames=frames,
        rank=rank,
        sites=sites,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        pack_bytes=packed.nbytes,
        pack_ms=median(packs),
        prepacked_ms=median(products),
        strict=decision(stats, 1e-4, 1e-4),
        relaxed=decision(stats, 0.002, 0.002),
        results=stats,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        lib = library(folder)
        for args in [(32, 4, 4096), (64, 8, 16384), (128, 16, 32768)]:
            print(json.dumps(compare(lib, *args), allow_nan=False), flush=True)
