"""The loops a product becomes on a card against what it means (denotation.py).

The random products of test_lowering.py go through the passes of a card's kernels, and
the processor runs what comes out as test_card_matrix_on_host.py does: thread and block
numbers are variables, shared memory is an array, and the threads of a block take turns
at its barriers.  A thread here is only a stack of its own, so that a block of 256 costs
little.  All of it runs under AddressSanitizer, each array and buffer by itself.
``MRLANG_SEEDS=first:last`` takes other products than the fixed ones.
"""

import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

if not all(map(shutil.which, ("clang-18", "llvm-dis-18", "gcc"))):
    pytest.skip("needs clang-18 and gcc's sanitizer", allow_module_level=True)

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))
from mrlang import _compile  # noqa: E402
from test_card_matrix_on_host import IMAGE, on_host
from test_lowering import (
    BUFFERS,
    Form,
    check_noticed,
    check_repaired,
    differences,
    instrumented,
)

#: What the driver and runtime/cuda do for a kernel.  ``runs`` has the kernels.
CARD = r"""
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ucontext.h>
#include <vector>
using Run = void (*)(void **);
extern Run const runs[];
using Fresh = void (*)();
extern Fresh const shared[]; // fills the shared memory of a kernel
extern "C" {
void *mrlang_take(size_t);
void mrlang_give(void *);
// The sanitizer has to know which stack is in use.
void __sanitizer_start_switch_fiber(void **, const void *, size_t);
void __sanitizer_finish_switch_fiber(void *, const void **, size_t *);
}

// The threads of a block, one at a time: to the next at a barrier.
constexpr size_t STACK = 1 << 18;
struct Thread {
  ucontext_t at;
  int32_t id[12];
  bool done;
  void *fake;
};
static std::vector<Thread> block;
static std::vector<char> stacks;
static size_t now, barriers;
static ucontext_t home;
static void *home_fake;
static const void *home_stack;
static size_t home_size;
static Run running;
static void **given;

static void arrived(void *fake) {
  const void *from;
  size_t size;
  __sanitizer_finish_switch_fiber(fake, &from, &size);
  if (!home_stack) home_stack = from, home_size = size;
}
static void leave(bool last) {
  Thread &t = block[now];
  __sanitizer_start_switch_fiber(last ? nullptr : &t.fake, home_stack, home_size);
  swapcontext(&t.at, &home);
  arrived(t.fake);
}
static void thread() {
  arrived(nullptr);
  running(given);
  block[now].done = true;
  leave(true);
}

template <typename R>
static void transform(int64_t rank, void *at, int64_t axes, int64_t flags) {
  // A plain sum.  Flags: 1 inverse, 2 centered, 4 scaled.
  using C = std::complex<R>;
  C *x = *((C **)at + 1) + *((int64_t *)at + 2);
  const int64_t *n = (int64_t *)at + 3, *step = n + rank;
  int64_t all = 1;
  for (int64_t d = 0; d < rank; ++d) all *= n[d];
  for (int64_t a = 0; a < rank; ++a) {
    if (!(axes >> a & 1)) continue;
    const int64_t half = flags & 2 ? n[a] / 2 : 0;
    std::vector<std::complex<double>> line(n[a]);
    for (int64_t i = 0; i < all; ++i) {
      int64_t left = i, from = 0, first = 0;
      for (int64_t d = rank; d-- > 0; left /= n[d]) {
        from += left % n[d] * step[d];
        if (d == a) first = left % n[d];
      }
      if (first) continue;
      for (int64_t k = 0; k < n[a]; ++k) {
        line[k] = 0;
        for (int64_t j = 0; j < n[a]; ++j)
          line[k] += std::complex<double>(x[from + j * step[a]]) *
                     std::polar(1.0, (flags & 1 ? 2 : -2) * M_PI *
                                         double((j - half) * (k - half) % n[a]) / n[a]);
      }
      for (int64_t k = 0; k < n[a]; ++k)
        x[from + k * step[a]] = C(line[k] / (flags & 4 ? std::sqrt(n[a]) : 1.0));
    }
  }
}

extern "C" {
double __nv_cos(double x) { return std::cos(x); }
double __nv_sin(double x) { return std::sin(x); }
float __nv_cosf(float x) { return std::cos(x); }
float __nv_sinf(float x) { return std::sin(x); }
int32_t host_sreg(int i) { return block[now].id[i]; }
void host_barrier() { ++barriers; leave(false); }
void *mgpuStreamCreate() { return nullptr; }
void mgpuStreamSynchronize(void *) {}
void mgpuStreamDestroy(void *) {}
void *mgpuMemAlloc(uint64_t n, void *, bool) { return mrlang_take(n); }
void mgpuMemFree(void *p, void *) { mrlang_give(p); }
void *mgpuModuleLoad(const char *image) { return (void *)(intptr_t)(atoi(image) + 1); }
void *mgpuModuleGetFunction(void *m, const char *) { return m; }
void mgpuModuleUnload(void *) {}
void mrlang_cuda_fft_c2c_f32(int64_t rank, void *at, int64_t axes, int64_t flags) {
  transform<float>(rank, at, axes, flags);
}
void mrlang_cuda_fft_c2c_f64(int64_t rank, void *at, int64_t axes, int64_t flags) {
  transform<double>(rank, at, axes, flags);
}
void mrlang_cuda_launch_tiled(void *f, int64_t gx, int64_t gy, int64_t gz, int64_t bx,
                              int64_t by, int64_t bz, int32_t, void *, void **params,
                              void **, size_t) {
  running = runs[(intptr_t)f - 1], given = params;
  const size_t many = bx * by * bz;
  if (stacks.size() < many * STACK) stacks.resize(many * STACK);
  for (int64_t b = 0; b < gx * gy * gz; ++b) {
    block.assign(many, {});
    shared[(intptr_t)f - 1]();
    home_stack = nullptr;
    for (size_t t = 0; t < many; ++t) {
      const int64_t id[] = {int64_t(t) % bx, int64_t(t) / bx % by, int64_t(t) / bx / by,
                            b % gx, b / gx % gy, b / gx / gy, bx, by, bz, gx, gy, gz};
      std::copy(id, id + 12, block[t].id);
      getcontext(&block[t].at);
      block[t].at.uc_stack = {stacks.data() + t * STACK, 0, STACK};
      block[t].at.uc_link = nullptr;
      makecontext(&block[t].at, thread, 0);
    }
    for (size_t left = many; left;) {
      barriers = 0;
      size_t ended = 0;
      for (now = 0; now < many; ++now) {
        if (block[now].done) continue;
        __sanitizer_start_switch_fiber(&home_fake, stacks.data() + now * STACK, STACK);
        swapcontext(&home, &block[now].at);
        __sanitizer_finish_switch_fiber(home_fake, nullptr, nullptr);
        ended += block[now].done;
      }
      if (barriers && ended) {
        fprintf(stderr, "a barrier that not every thread comes to\n");
        abort();
      }
      left -= ended;
    }
  }
}
}
"""


def fresh(code: str, i: int) -> str:
    """The kernel's code, and ``fresh_i``: numbers that are none in shared memory."""
    shared = re.findall(
        r"^(@\S+) = internal (?:unnamed_addr )?global (\[.*\]) (?:undef|zero)",
        code,
        re.M,
    )
    lines = [
        f"  call void @llvm.memset.p0.i64(ptr {name}, i8 -1, i64 ptrtoint "
        f"(ptr getelementptr ({kind}, ptr null, i64 1) to i64), i1 false)"
        for name, kind in shared
    ]
    code += f"define void @fresh_{i}() {{\n" + "\n".join([*lines, "  ret void", "}"])
    if "declare void @llvm.memset.p0.i64" not in code:
        code += "\ndeclare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n"
    return code


def compiled(forms, level, work: pathlib.Path) -> str:
    """One library of the functions and their kernels, instrumented."""
    patch = pytest.MonkeyPatch()
    lower = [p.replace("=assembly", "=offloading") for p in _compile._CUDA[1]]
    patch.setattr(_compile, "_CUDA", [_compile._CUDA[0], lower])
    patch.setattr(_compile, "_deflate_images", lambda code: code)
    kernels, files = [], []

    def kept(m):
        i = len(kernels)
        raw = re.sub(
            rb"\\(\\|[0-9A-F]{2})",
            lambda e: b"\\" if e[1] == b"\\" else bytes([int(e[1], 16)]),
            m[2].encode("latin-1"),
        )
        done = subprocess.run(
            ["llvm-dis-18", "-", "-o", "-"], input=raw, capture_output=True, check=True
        )
        kernels.append(fresh(on_host(done.stdout.decode(), i), i))
        return f'{m[1]}[4 x i8] c"{i:03d}\\00"'

    try:
        for even in (False, True):
            text = "".join(t for _, t, e in forms if e == even)
            if text:
                host = _compile._ir(text, even, "cuda", work).read_text()
                files.append(work / f"host{even}.ll")
                files[-1].write_text(instrumented(IMAGE.sub(kept, host)))
    finally:
        patch.undo()
    for i, code in enumerate(kernels):
        files.append(work / f"kernel{i}.ll")
        files[-1].write_text(instrumented(code))
    files += [work / "card.cpp", work / "buffers.c"]
    runs = [f"run_{i}" for i in range(len(kernels))]
    said = "".join(f'extern "C" void {run}(void **);\n' for run in runs)
    said += f"extern Run const runs[] = {{{', '.join(runs)}}};\n"
    said += "".join(f'extern "C" void fresh_{i}();\n' for i in range(len(runs)))
    table = ", ".join(f"fresh_{i}" for i in range(len(runs)))
    said += f"extern Fresh const shared[] = {{{table}}};\n"
    files[-2].write_text(CARD + said)
    files[-1].write_text(BUFFERS)
    objects = [f.with_suffix(".o") for f in files]
    flags = ["-O1", "-fPIC", "-w", "-fsanitize=address", "-c"]
    waiting = [
        subprocess.Popen(["clang-18", *flags, str(f), "-o", str(o)])
        for f, o in zip(files, objects, strict=True)
    ]
    assert not any([p.wait() for p in waiting])
    out = str(work / "kernels.so")
    line = ["g++", "-shared", "-Wl,-Bsymbolic", *map(str, objects), "-o", out]
    subprocess.run(line, check=True)
    return out


FIRST, LAST = map(int, os.environ.get("MRLANG_SEEDS", "0:240").split(":"))
SEEDS = [range(k, min(k + 40, LAST)) for k in range(FIRST, LAST, 40)]


@pytest.mark.parametrize("some", SEEDS, ids=str)
def test_the_loops_of_a_product_are_what_it_means(some):
    cases = [Form(seed, card=True) for seed in some]
    wrong = differences(cases, "x86-64", None, compiled)
    assert not wrong, f"{len(wrong)} wrong: {dict(list(wrong.items())[:8])}"


def test_what_the_check_found_stays_repaired():
    check_repaired(compiled)


def test_a_fault_would_be_noticed():
    check_noticed(compiled)
