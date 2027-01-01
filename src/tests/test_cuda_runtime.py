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
int waits, memory, card;
int cards[2];  /* the contexts of two cards */
void *last;
int cuInit(unsigned f) { return 0; }
int cuCtxGetCurrent(void **c) { *c = &cards[card]; return 0; }
/* A module, and the kernels in it, belong to the context it was loaded in. */
struct module { int card; } modules[64];
int loaded;
int cuModuleLoadData(void **m, const void *i) {
  modules[loaded].card = card; *m = &modules[loaded++]; return 0; }
int cuModuleGetFunction(void **f, void *m, const char *n) { *f = m; return 0; }
int grid, block;  /* of the last launch */
int cuLaunchKernel(struct module *f, unsigned g, unsigned gy, unsigned gz, unsigned b) {
  grid = g; block = b; return f->card == card ? 0 : 400; }
int registers = 32, processors = 84;
int cuFuncGetAttribute(int *v, int what, void *f) {
  *v = what == 4 ? registers : 1024; return 0; }
int cuCtxGetDevice(int *d) { *d = card; return 0; }
int cuDeviceGetAttribute(int *v, int what, int d) {
  /* processors, and compute capability 8.6 */
  *v = what == 16 ? processors : what == 75 ? 8 : 6;
  return what != 16 && what != 75 && what != 76; }
int limit = 1000;  /* blocks the card has room for */
int cuMemAlloc_v2(void **p, size_t n) {
  if (memory >= limit) return 2;
  last = *p = malloc(1); memory++; return 0; }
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
                      int od, int t, int b, size_t *s) {
  /* long lines apart from each other: two steps, an area for all of the batch */
  *s = os > 1 && n[0] > 300 ? 8ull * n[0] * b : 100 * n[0]; return 0; }
extern void *last;  /* what the driver gave out last: the area in use */
int runs;
char *at;
int cufftExecC2C(int h, void *a, void *b, int d) {
  runs++; at = a;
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

# A full card: idle blocks and the transforms' work area go back first, then the
# host is asked for its own.
rt.mrlang_cuda_clear_error()
memory, limit = (ctypes.c_int.in_dll(driver, n) for n in ("memory", "limit"))
before, asked = memory.value, []
first = rt.mgpuMemAlloc(64, None, 0)
rt.mgpuMemFree(first, None)
limit.value = memory.value
second = rt.mgpuMemAlloc(128, None, 0)
assert second and memory.value == before and rt.mrlang_cuda_fft_held_bytes() == 0
limit.value = memory.value
assert rt.mgpuMemAlloc(256, None, 0) is None
assert b"cuMemAlloc" in rt.mrlang_cuda_last_error()
rt.mrlang_cuda_clear_error()


@ctypes.CFUNCTYPE(None)
def give_back():
    asked.append(1)
    limit.value += 1


rt.mrlang_cuda_on_shortage(give_back)
third = rt.mgpuMemAlloc(256, None, 0)
assert third and asked == [1] and rt.mrlang_cuda_last_error() == b""
rt.mgpuMemFree(second, None)
rt.mgpuMemFree(third, None)
rt.mrlang_cuda_release_cache()
assert memory.value == before - 1
limit.value = 1000


# Transforms along the first axis are one launch, or where they need a large work
# area as many as keep it small.
def along_the_first(*n):
    steps = [n[1] * n[2], n[2], 1]
    header = (ctypes.c_int64 * 9)(0, 0, 0, *n, *steps)
    runs = ctypes.c_int.in_dll(cufft, "runs")
    before = runs.value
    rt.mrlang_cuda_fft_c2c_f32(
        ctypes.c_int64(3), header, ctypes.c_int64(1), ctypes.c_int64(0)
    )
    assert rt.mrlang_cuda_last_error() == b""
    return runs.value - before, ctypes.c_void_p.in_dll(cufft, "at").value or 0


rt.mrlang_cuda_fft_release()
assert along_the_first(108, 384, 496) == (1, 0)
for _ in range(2):  # made, and found again
    assert along_the_first(432, 40, 496) == (40, 39 * 496 * 8)
assert rt.mrlang_cuda_fft_held_bytes() == 432 * 496 * 8

# Two cards in one process: each its own modules, blocks and plans.
rt.mgpuModuleLoadJIT.restype = rt.mgpuModuleGetFunction.restype = ctypes.c_void_p
rt.mgpuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
rt.mgpuLaunchKernel.argtypes = (
    [ctypes.c_void_p] + [ctypes.c_ssize_t] * 6 + [ctypes.c_int32]
    + [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
)
image, card = b"a kernel's text", ctypes.c_int.in_dll(driver, "card")
for card.value in (0, 1, 0, 1):
    module = rt.mgpuModuleLoadJIT(image, 0)
    kernel = rt.mgpuModuleGetFunction(module, b"k")
    rt.mgpuLaunchKernel(kernel, *[1] * 6, 0, None, None, None, 0)
    assert rt.mrlang_cuda_last_error() == b""
assert ctypes.c_int.in_dll(driver, "loaded").value == 2

# A generated kernel's blocks follow the registers it takes on this card, and
# together they hold every thread there was.
rt.mrlang_cuda_launch_tiled.argtypes = rt.mgpuLaunchKernel.argtypes
grid, block, registers = (
    ctypes.c_int.in_dll(driver, n) for n in ("grid", "block", "registers")
)
module = rt.mgpuModuleLoadJIT(image, 0)
rt.mrlang_cuda_launch_tiled(module, 9999, 1, 1, 256, 1, 1, 0, *[None] * 3, 0)
assert (grid.value, block.value) == (9999, 256)
registers.value = 88  # known for that kernel already: another one is asked
rt.mrlang_cuda_launch_tiled(module, 9999, 1, 1, 256, 1, 1, 0, *[None] * 3, 0)
assert (grid.value, block.value) == (9999, 256)
module = rt.mgpuModuleLoadJIT(b"another", 0)
rt.mrlang_cuda_launch_tiled(module, 9999, 1, 1, 256, 1, 1, 0, *[None] * 3, 0)
# Five warps fit each quarter of a processor: two blocks of 256 threads, five of 128.
assert (grid.value, block.value) == (2 * 9999, 128)
rt.mrlang_cuda_launch_tiled(module, 9999, 1, 1, 48, 1, 1, 0, *[None] * 3, 0)
assert (grid.value, block.value) == (9999, 48)  # not whole warps: left alone
rt.mgpuLaunchKernel(module, 9999, 1, 1, 128, 1, 1, 0, *[None] * 3, 0)
assert (grid.value, block.value) == (9999, 128)
rt.mrlang_cuda_force_block(32)
rt.mrlang_cuda_launch_tiled(module, 9999, 1, 1, 128, 1, 1, 0, *[None] * 3, 0)
assert (grid.value, block.value) == (4 * 9999, 32)
rt.mrlang_cuda_force_block(0)
assert rt.mrlang_cuda_last_error() == b""

rt.mrlang_cuda_block.restype = ctypes.c_int64
rt.mrlang_cuda_block.argtypes = [ctypes.c_int64] * 2 + [ctypes.c_int] * 5


CARDS = {  # warps and blocks a processor holds, from the CUDA programming guide
    (7, 5): (32, 16), (8, 0): (64, 32), (8, 6): (48, 16), (8, 9): (48, 24),
    (9, 0): (64, 32), (12, 0): (48, 24),
}


def held(registers, threads, most_warps, most_blocks):
    # Its registers lie in four parts, and those of a warp in one of them.
    warps = min(most_warps, 4 * (16384 // (32 * (-(-registers // 8) * 8))))
    return min(most_blocks, warps // (threads // 32)) * (threads // 32)


for card_of, limits in CARDS.items():
    for given in (128, 256):
        for count in range(1, 256):
            size = rt.mrlang_cuda_block(10**8, given, count, 1024, 84, *card_of)
            sizes = [t for t in (32, 64, 128, 256) if t <= given]
            assert size in sizes
            best = max(held(count, t, *limits) for t in sizes)
            assert 10 * held(count, size, *limits) >= 9 * best, (given, count, size)
            # and no larger block would have done as well
            assert all(
                10 * held(count, t, *limits) < 9 * best for t in sizes if t > size
            )
        # the most it can
        assert rt.mrlang_cuda_block(10**8, given, 16, 64, 84, *card_of) == 64
# A small image over many processors: at least two and a half blocks for each.
assert rt.mrlang_cuda_block(64 * 64 * 8, 256, 16, 1024, 84, 8, 6) == 128
assert rt.mrlang_cuda_block(64 * 64, 256, 16, 1024, 84, 8, 6) == 32
assert rt.mrlang_cuda_block(64 * 64 * 8, 256, 16, 1024, 10, 8, 6) == 256
blocks = []
for card.value in (0, 1):
    blocks.append(rt.mgpuMemAlloc(64, None, 0))
    rt.mgpuMemFree(blocks[-1], None)
assert blocks[0] != blocks[1]
for card.value in (0, 1):
    assert rt.mgpuMemAlloc(64, None, 0) == blocks[card.value]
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


HELD = r"""
#include "fitted.h"
static int query(int *out, int what, int device) {
  if (device != 2 || what == 106) return 1; /* partial support */
  *out = what == 39 || what == 111 ? 1024 :
         what == 81 ? 16384 : what == 97 ? 12288 : 32768;
  return 0;
}
int main() {
  const mrlang_limits l = mrlang_limits_of(8, 6);
  const mrlang_limits live = mrlang_queried_limits(8, 6, 2, query);
  if (live.warps != 32 || live.shared != 16384 || live.blocks != l.blocks ||
      live.file != 32768 || live.optin != 12288 || live.reserved != 1024 ||
      l.optin || l.reserved || mrlang_warps_fit(live, 80) != 12 ||
      mrlang_warps_held(live, 80, 128, 16384) != 0 ||
      mrlang_warps_held(live, 80, 128, 12288) != 4 ||
      mrlang_warps_held(live, 80, 128, 8192) != 4 ||
      mrlang_warps_held(live, 80, 128, 7168) != 8) return 5;
  /* Four parts of 16384 registers, and a warp's lie in one of them: with 80 of
     them 768 threads fit a processor, with 88 it is 640 and not 736. */
  if (mrlang_warps_fit(l, 80) != 24 || mrlang_warps_fit(l, 88) != 20) return 1;
  if (mrlang_warps_fit(l, 256) != 8 || mrlang_warps_fit(l, 1) != 256) return 2;
  if (mrlang_warps_held(l, 88, 64, 0) != 20) return 3;
  return mrlang_warps_held(l, 88, 256, 0) == 16 ? 0 : 4;
}
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_threads_a_processor_holds(tmp_path):
    cuda = ROOT / "runtime" / "cuda"
    if not cuda.is_dir():
        pytest.skip("no C++ sources")
    (tmp_path / "held.c").write_text(HELD)
    build = ["gcc", "-Wall", "-Werror", f"-I{cuda}", "held.c", "-o", "held"]
    subprocess.run(build, check=True, cwd=tmp_path)
    assert subprocess.run([tmp_path / "held"]).returncode == 0


CARDS = r"""
#include <functional>
#include <map>
#include <set>
#include <vector>
#include <cstdlib>
#include <cstring>
#pragma once
#undef __CUDACC__  /* the limits alone, without NVIDIA's header */
#include "fitted.h"
#define __CUDACC__
#define MRLANG_LOCAL
#define MRLANG_SHARED
namespace mrlang_lines {
struct cplx { float x, y; };
struct Tune { unsigned threads, strided, inner, bare, upto, slabs, keep, heard; };
enum { PASS_STRIDED, PASS_INNER, PASS_MIXED };
#define MRLANG_LINES_MOST 16
#define MRLANG_COLUMNS_MOST 8
#define MRLANG_LINES_SHARED 49152
Tune& tune(void);
inline size_t shared_of(unsigned P, unsigned T) { return 8 * P * (T + 2); }
struct Length { unsigned P; };
inline bool length_of(unsigned P, Length* l) { l->P = P; return true; }
inline unsigned tile_of(unsigned) { return 4; }
struct Strip { unsigned T; size_t shared; };
inline Strip series_strip(unsigned P, unsigned) { return {4, shared_of(P, 4)}; }
inline unsigned columned_places(unsigned, size_t) { return 4; }
struct Ends;
inline Ends*& asked() { static Ends* ends = nullptr; return ends; }
void* scratch(int, size_t); const cplx* twiddles(unsigned);
}
#include "climb.h"
using cudaStream_t = int*;  /* a stream or an event is the card it is of */
using cudaEvent_t = int*;
enum cudaError_t { cudaSuccess = 0, wrong = 1 };
enum { cudaMemcpyHostToDevice, cudaEventDisableTiming, cudaDevAttrMultiProcessorCount,
  cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor };
extern "C" { inline int device = 0; inline int strays = 0; }
inline std::map<void*, int> where;
inline cudaError_t cudaGetDevice(int* d) { *d = device; return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* n, int, int d) {
  *n = 10 * (d + 1); return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
  *p = malloc(n); where[*p] = device; return cudaSuccess; }
inline cudaError_t cudaFree(void* p) {
  if (p) { strays += where.at(p) != device; where.erase(p); free(p); }
  return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* a, const void* b, size_t n, int) {
  memcpy(a, b, n); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, int) {
  *e = new int(device); return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
  strays += *e != *s; return *e == *s ? cudaSuccess : wrong; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t e, int) {
  return e ? cudaSuccess : wrong; }
enum { cudaErrorNotReady = 600 };
inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
  return cudaEventCreateWithFlags(e, 0); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
  *ms = 1; return cudaSuccess; }
namespace mrlang_lines {
struct Asked { unsigned long long launch; int what[4]; cudaStream_t stream; };
bool found(const Asked&, Blocks*, const std::function<Climb(void)>&);
}
"""

DRIVE = r"""
#include "lines.cuh"
namespace mrlang_lines {
void after_middle(cudaStream_t);
void before_middle(cudaStream_t);
unsigned processors(void);
}
extern "C" int mrlang_lines_blocks(unsigned long long, int, int);
extern "C" void mrlang_lines_middle_marks(void);
extern "C" int mrlang_lines_marked_wait(void*);
extern "C" void mrlang_lines_release(void);
extern "C" unsigned long long mrlang_lines_held_bytes(void);
int main() {
  using namespace mrlang_lines;
  int streams[2] = {0, 1};
  void* volume[2]; const cplx* table[2];
  for (int round = 0; round < 2; ++round)
    for (device = 0; device < 2; ++device) {
      void* v = scratch(0, 100 + 100 * device);
      const cplx* t = twiddles(8);
      if (where.at(v) != device || where.at((void*)t) != device) return 1;
      if (round && (v != volume[device] || t != table[device])) return 2;
      volume[device] = v, table[device] = t;
      mrlang_lines_middle_marks();
      after_middle(&streams[device]);
      if (!mrlang_lines_marked_wait(&streams[device])) return 3;
      if (mrlang_lines_marked_wait(&streams[device])) return 4;  /* once */
      /* What suits one card is not taken for the other. */
      if (processors() != 10u * (device + 1)) return 8;
      Blocks b = {0, 0};
      found(Asked{7, {}, 0}, &b, nullptr);
      if (b.threads != (round ? 64u * (device + 1) : 0u)) return 9;
      mrlang_lines_blocks(7, 64 * (device + 1), 4);
    }
  if (mrlang_lines_held_bytes() != 300) return 5;
  device = 0;
  /* The other card keeps what it is using, and both their tables. */
  mrlang_lines_release();
  if (mrlang_lines_held_bytes() != 200 || where.size() != 3) return 6;
  if (!where.count((void*)table[0])) return 6;
  return strays ? 7 : 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_line_kernels_keep_their_volumes_by_card(tmp_path):
    """runtime/cuda/lines/support.cu with two cards in one process."""
    lines = ROOT / "runtime" / "cuda" / "lines"
    if not lines.is_dir():
        pytest.skip("no C++ sources")
    (tmp_path / "support.cpp").write_text((lines / "support.cu").read_text())
    (tmp_path / "twiddles.h").write_text((lines / "twiddles.h").read_text())
    (tmp_path / "climb.h").write_text((lines / "climb.h").read_text())
    (tmp_path / "fitted.h").write_text((lines.parent / "fitted.h").read_text())
    (tmp_path / "lines.cuh").write_text(CARDS)
    (tmp_path / "transform.h").write_text('#include "lines.cuh"')
    (tmp_path / "drive.cpp").write_text(DRIVE)
    built = tmp_path / "drive"
    how = ["-std=c++17", "-w", "-D__CUDACC__"]
    sources = [tmp_path / "support.cpp", tmp_path / "drive.cpp"]
    subprocess.run(["g++", *how, *sources, "-o", built], check=True)
    assert subprocess.run([built]).returncode == 0
