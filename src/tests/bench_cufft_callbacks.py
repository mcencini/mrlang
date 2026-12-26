"""The Cartesian SENSE normal with our work linked into cuFFT's own kernels
(LTO callbacks), against mrlang's kernels.

    python tests/bench_cufft_callbacks.py --shape 192 192 192 --coils 8
    python tests/bench_cufft_callbacks.py --shape 192 192 192 --mrlang

cuFFT reads its input and writes its output through functions of ours: the
coil map in the load of the forward transform, the mask in its store, the
conjugate map and the coil sum in the store of the transform back.  Two
transforms a coil and nothing else, but the last pass of one and the first of
the other stay two kernels: cuFFT is closed inside.

An experiment for the plain Cartesian case, where cuFFT is ahead of the
generated kernels; not part of the package.  Needs CUDA 12.6 Update 2 or
later (cufftXtSetJITCallback), with nvJitLink and NVRTC of the same major
version: all three come with PyTorch.  The callbacks are compiled here by
NVRTC, or were ahead of time (``--ltoir``: nvcc -dc -fatbin
-gencode=arch=compute_60,code=lto_60, or NVRTC 13.0 for compute_75); cuFFT
links them when the plan is made, so no toolkit is needed either way.
"""

import argparse
import ctypes
import glob
import json
import os
import pathlib
import statistics
import time

import torch

SOURCE = r"""
struct Info {
	const float2* maps;
	const float* mask;
	float2* dst;
	unsigned long long V, coil;
};

__device__ float2 coil_load(void* in, unsigned long long at, void* info, void*)
{
	const Info* r = (const Info*)info;
	const float2 a = ((const float2*)in)[at], b = r->maps[r->coil * r->V + at];
	float2 v;
	v.x = a.x * b.x - a.y * b.y;
	v.y = a.x * b.y + a.y * b.x;
	return v;
}

__device__ void
mask_store(void* out, unsigned long long at, float2 v, void* info, void*)
{
	const float m = ((const Info*)info)->mask[at];
	v.x *= m;
	v.y *= m;
	((float2*)out)[at] = v;
}

__device__ void coil_store(void*, unsigned long long at, float2 v, void* info, void*)
{
	const Info* r = (const Info*)info;
	const float2 b = r->maps[r->coil * r->V + at];
	r->dst[at].x += v.x * b.x + v.y * b.y;
	r->dst[at].y += v.y * b.x - v.x * b.y;
}
"""

LOAD, STORE, C2C = 0x0, 0x4, 0x29


def library(name: str) -> ctypes.CDLL:
    """``name`` as PyTorch ships it."""
    home = pathlib.Path(torch.__file__).resolve().parent
    seen = []
    for root in (home / "lib", *home.parent.glob("nvidia/**/lib")):
        seen += sorted(glob.glob(str(root / f"lib{name}.so*")))
    seen += [f"lib{name}.so"]
    for path in seen:
        try:
            lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
        lib.where = path
        return lib
    raise SystemExit(f"no lib{name} beside PyTorch")


def callbacks(rtc: ctypes.CDLL) -> bytes:
    """The three functions as LTO-IR for this card."""
    major, minor = torch.cuda.get_device_capability()
    program = ctypes.c_void_p()

    def ok(status):
        if status:
            size = ctypes.c_size_t()
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise SystemExit(f"NVRTC: error {status}\n{log.value.decode()}")

    ok(
        rtc.nvrtcCreateProgram(
            ctypes.byref(program), SOURCE.encode(), b"callbacks.cu", 0, None, None
        )
    )
    options = [f"--gpu-architecture=compute_{major}{minor}", "-dlto", "-rdc=true"]
    words = (ctypes.c_char_p * len(options))(*(o.encode() for o in options))
    ok(rtc.nvrtcCompileProgram(program, len(options), words))
    size = ctypes.c_size_t()
    ok(rtc.nvrtcGetLTOIRSize(program, ctypes.byref(size)))
    image = ctypes.create_string_buffer(size.value)
    ok(rtc.nvrtcGetLTOIR(program, image))
    return image.raw


class Info(ctypes.Structure):
    _fields_ = [
        ("maps", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("dst", ctypes.c_void_p),
        ("V", ctypes.c_ulonglong),
        ("coil", ctypes.c_ulonglong),
    ]


class Fused:
    """``sum_c conj(S_c) F^H M F S_c`` with everything but the transforms in
    cuFFT's callbacks.  ``mask`` in the transform's own order, scaled."""

    def __init__(self, maps, mask, ready=None):
        self.maps, self.mask = maps, mask
        shape = tuple(mask.shape)
        self.fft = library("cufft")
        library("nvJitLink")
        library("nvrtc")
        image = (
            pathlib.Path(ready).read_bytes() if ready else callbacks(library("nvrtc"))
        )
        words = ctypes.sizeof(Info) // 8
        self.info = torch.zeros(words, dtype=torch.int64, device="cuda")
        self.V = mask.numel()
        where = (ctypes.c_void_p * 1)(self.info.data_ptr())
        f = self.fft

        def ok(status, what):
            if status:
                raise SystemExit(f"{what}: cuFFT error {status}")

        self.plans, needed = [], 0
        for uses in ([(b"coil_load", LOAD), (b"mask_store", STORE)],
                     [(b"coil_store", STORE)]):  # fmt: skip
            plan, size = ctypes.c_int(), ctypes.c_size_t()
            ok(f.cufftCreate(ctypes.byref(plan)), "create")
            ok(f.cufftSetAutoAllocation(plan, 0), "allocation")
            for name, kind in uses:
                ok(
                    f.cufftXtSetJITCallback(
                        plan, name, image, ctypes.c_size_t(len(image)), kind, where
                    ),
                    "callback",
                )
            n = (ctypes.c_int * len(shape))(*shape)
            ok(
                f.cufftMakePlanMany(
                    plan, len(shape), n, None, 1, 0, None, 1, 0, C2C, 1,
                    ctypes.byref(size),
                ),
                "plan",
            )  # fmt: skip
            self.plans.append(plan)
            needed = max(needed, size.value)
        self.work = torch.empty(shape, dtype=torch.complex64, device="cuda")
        self.area = torch.empty(needed, dtype=torch.uint8, device="cuda")
        for plan in self.plans:
            ok(
                f.cufftSetWorkArea(plan, ctypes.c_void_p(self.area.data_ptr())),
                "work area",
            )

    def __call__(self, x):
        y = torch.zeros_like(x)
        # The same words but the coil for all of them.
        words = [self.maps.data_ptr(), self.mask.data_ptr(), y.data_ptr(), self.V, 0]
        self.info.copy_(torch.tensor(words, dtype=torch.int64))
        work = ctypes.c_void_p(self.work.data_ptr())
        for c in range(self.maps.shape[0]):
            if c:
                self.info[4] = c
            for plan, given, sign in (
                (self.plans[0], ctypes.c_void_p(x.data_ptr()), -1),
                (self.plans[1], work, 1),
            ):
                status = self.fft.cufftExecC2C(plan, given, work, sign)
                if status:
                    raise SystemExit(f"exec: cuFFT error {status}")
        return y


def card() -> float:
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs="+", default=[192, 192, 192])
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--mrlang", action="store_true", help="mrlang's kernels")
    parser.add_argument(
        "--ltoir",
        default=None,
        help="callbacks compiled ahead of time (bench/callbacks) instead of here",
    )
    args = parser.parse_args()

    g = torch.Generator().manual_seed(2)
    shape = tuple(args.shape)
    maps = torch.randn(args.coils, *shape, dtype=torch.complex64, generator=g).cuda()
    mask = (torch.rand(shape, generator=g) < 0.3).float().cuda()
    x = torch.randn(shape, dtype=torch.complex64, generator=g).cuda()
    torch.fft.fftn(x[:2])  # PyTorch loads cuFFT at its first use
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = card()

    t0 = time.perf_counter()
    if args.mrlang:
        import mrlang as mr

        N = mr.Sense(maps, mask=mask).N
        what = "generated" if os.environ.get("MRLANG_LINES") == "1" else "cuFFT kernel"
    else:
        # Between a centred transform and its adjoint only the mask's order
        # is left of the centring (runtime/cuda/lines/lines.cuh, `place`).
        N = Fused(maps, torch.fft.ifftshift(mask) / mask.numel(), args.ltoir)
        what = "cuFFT with LTO callbacks"
    y = N(x)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0

    times, peak = [], card()
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        y = N(x)
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t0))
        peak = max(peak, card())

    # The answer against PyTorch's own transforms, after the timing.
    want = torch.zeros_like(x)
    centre = torch.fft.ifftshift(mask)
    for one in maps:
        want += one.conj() * torch.fft.ifftn(centre * torch.fft.fftn(one * x))
    print(
        json.dumps(
            {
                "what": what,
                "shape": shape,
                "coils": args.coils,
                "ready": args.ltoir,
                "ms": round(statistics.median(times), 2),
                "min": round(min(times), 2),
                "max": round(max(times), 2),
                "first_s": round(first, 3),
                "before_MiB": round(before),
                "card_MiB": round(peak),
                "error": float((y - want).norm() / want.norm()),
                "torch": torch.__version__,
                "cufft": getattr(getattr(N, "fft", None), "where", None),
            }
        )
    )


if __name__ == "__main__":
    main()
