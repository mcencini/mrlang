"""The card's runtime (runtime/cuda/driver.c, fft.c) against stand-ins for the
driver and for cuFFT, which count what is alive.  Needs a C compiler, no card."""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

DRIVER = r"""
#include <stddef.h>
#include <stdlib.h>
int waits, memory;
void *last;
int cuInit(unsigned f) { return 0; }
int cuCtxGetCurrent(void **c) { *c = &waits; return 0; }
int cuModuleLoadData(void **m, const void *i) { return 1; }
int cuModuleGetFunction(void **f, void *m, const char *n) { return 1; }
int cuLaunchKernel(void) { return 1; }
int cuMemAlloc_v2(void **p, size_t n) { last = *p = malloc(1); memory++; return 0; }
int cuMemFree_v2(void *p) { free(p); memory--; return 0; }
int cuCtxSynchronize(void) { waits++; return 0; }
int cuGetErrorString(int c, const char **s) { *s = "stand-in"; return 0; }
"""

CUFFT = r"""
#include <stddef.h>
int alive[4096], made, dead_used;
void *area[4096];
int cufftCreate(int *h) { *h = ++made; alive[made] = 1; return 0; }
int cufftSetAutoAllocation(int h, int on) { return on; }
int cufftSetWorkArea(int h, void *p) { area[h] = p; return 0; }
int cufftMakePlanMany(int h, int r, int *n, int *i, int is, int id, int *o, int os,
                      int od, int t, int b, size_t *s) { *s = 100 * n[0]; return 0; }
extern void *last;  /* what the driver gave out last: the area in use */
int cufftExecC2C(int h, void *a, void *b, int d) {
  dead_used += !alive[h] || !area[h] || area[h] != last; return 0; }
int cufftExecZ2Z(int h, void *a, void *b, int d) { dead_used += !alive[h]; return 0; }
int cufftDestroy(int h) { dead_used += !alive[h]; alive[h] = 0; return 0; }
int count(void) { int k = 0; for (int i = 0; i < 4096; i++) k += alive[i]; return k; }
"""

SCRIPT = r"""
import ctypes, sys
driver, cufft, rt = (
    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
    for p in ("libcuda.so.1", "libcufft.so.12", sys.argv[1])
)
rt.mrlang_cuda_last_error.restype = ctypes.c_char_p
rt.mrlang_cuda_fft_held_bytes.restype = ctypes.c_uint64
rt.mgpuMemAlloc.restype = ctypes.c_void_p
rt.mgpuMemAlloc.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
rt.mgpuMemFree.argtypes = [ctypes.c_void_p, ctypes.c_void_p]


def fft(n):
    header = (ctypes.c_int64 * 5)(0, 0, 0, n, 1)
    rt.mrlang_cuda_fft_c2c_f32(
        ctypes.c_int64(1), header, ctypes.c_int64(1), ctypes.c_int64(0)
    )
    assert rt.mrlang_cuda_last_error() == b""


def made():
    return ctypes.c_int.in_dll(cufft, "made").value


for n in range(8, 108):
    fft(n)
    fft(8)  # in use all along: never the one replaced
    assert cufft.count() <= 32, "plans pile up"
assert made() == 100
for _ in range(5):  # beyond the 32nd shape too a plan is made once
    fft(107)
assert made() == 100 and cufft.count() == 32
# One work area for them all, as large as the largest needs.
assert rt.mrlang_cuda_fft_held_bytes() == 10700
assert ctypes.c_int.in_dll(driver, "memory").value == 1

p = rt.mgpuMemAlloc(64, None, 0)
rt.mgpuMemFree(p, None)
rt.mrlang_cuda_fft_release()
rt.mrlang_cuda_release_cache()
assert rt.mrlang_cuda_fft_held_bytes() == 0
assert ctypes.c_int.in_dll(driver, "memory").value == 0
fft(8)  # the plan is still there and takes an area of its own size
assert made() == 100 and rt.mrlang_cuda_fft_held_bytes() == 800
assert ctypes.c_int.in_dll(cufft, "dead_used").value == 0
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or CC is None, reason="needs Linux and cc"
)
def test_transform_plans_are_replaced_not_piled_up(tmp_path):
    """Past 32 shapes the least recently used plan is destroyed for the new
    one; before, every later call made a plan that nobody freed."""

    def build(name, *args):
        out = tmp_path / name
        subprocess.run([CC, "-shared", "-fPIC", "-w", *args, "-o", out], check=True)
        return out

    for name, text in (("libcuda.so.1", DRIVER), ("libcufft.so.12", CUFFT)):
        source = tmp_path / f"{name}.c"
        source.write_text(text)
        build(name, source)
    puff = ROOT / "third_party" / "puff"
    runtime = build(
        "runtime.so",
        *(ROOT / "runtime" / "cuda").glob("*.c"),
        puff / "puff.c",
        f"-I{puff}",
        f"-I{ROOT / 'runtime'}",
        "-ldl",
        "-lpthread",
    )
    script = tmp_path / "run.py"
    script.write_text(SCRIPT)
    environment = {**os.environ, "LD_LIBRARY_PATH": str(tmp_path)}
    subprocess.run([sys.executable, script, runtime], check=True, env=environment)
