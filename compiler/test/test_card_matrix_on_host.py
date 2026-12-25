"""A card's kernels for a matrix along the last axis, run on the processor.

The passes stop at each kernel's LLVM code; its thread and block numbers become
variables of a thread, its shared memory plain arrays, and a block's threads run side by
side with a real barrier.  Which of the kernels a size takes is decided by the compiled
function itself, as on a card."""

import ctypes
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "src")]
torch = pytest.importorskip("torch")

RUNTIME = r"""
#include <barrier>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <thread>
#include <vector>
thread_local int32_t host_id[12];  // thread, block, block's threads, grid
static std::barrier<> *turn;
int launches[8], largest;
using Run = void (*)(void **);
extern Run const runs[];
extern "C" {
int32_t host_sreg(int i) { return host_id[i]; }
void host_barrier() { turn->arrive_and_wait(); }
void *mgpuStreamCreate() { return nullptr; }
void mgpuStreamSynchronize(void *) {}
void mgpuStreamDestroy(void *) {}
void *mgpuMemAlloc(uint64_t n, void *, bool) {
  return aligned_alloc(64, (n + 64) / 64 * 64);
}
void mgpuMemFree(void *p, void *) { free(p); }
void *mgpuModuleLoad(const char *image) { return (void *)(intptr_t)(atoi(image) + 1); }
void *mgpuModuleGetFunction(void *m, const char *) { return m; }
void mgpuModuleUnload(void *) {}
void mrlang_cuda_launch_tiled(void *f, int64_t gx, int64_t gy, int64_t gz, int64_t bx,
                              int64_t by, int64_t bz, int32_t, void *, void **params,
                              void **, size_t) {
  const int which = (int)(intptr_t)f - 1;
  ++launches[which];
  for (int64_t block = 0; block < gx * gy * gz; ++block) {
    std::barrier<> own(bx * by * bz);
    turn = &own;
    std::vector<std::thread> threads;
    for (int64_t t = 0; t < bx * by * bz; ++t)
      threads.emplace_back([=] {
        int32_t id[12] = {int32_t(t % bx), int32_t(t / bx % by),
                          int32_t(t / bx / by),
                          int32_t(block % gx), int32_t(block / gx % gy),
                          int32_t(block / gx / gy),
                          int32_t(bx), int32_t(by), int32_t(bz),
                          int32_t(gx), int32_t(gy), int32_t(gz)};
        memcpy(host_id, id, sizeof id);
        runs[which](params);
      });
    for (auto &t : threads) t.join();
  }
}
}
"""
IMAGE = re.compile(r'(_bin_cst = internal constant )\[\d+ x i8\] c"([^"]*)"')


def tool(name):
    found = shutil.which(f"{name}-18") or shutil.which(name)
    if not found:
        pytest.skip(f"needs {name}")
    return found


def on_host(code, i):
    """The kernel's code for the processor, and ``run_i``, which calls it."""
    kernel = f"kernel_{i}"
    code = re.sub(r"@mrlang_k_\w+_kernel\b", f"@{kernel}", code)
    code = re.sub(r"^!nvvm.*$|^target .*$", "", code, flags=re.M)
    code = re.sub(r" ?addrspace\(3\)", "", code)
    code = re.sub(r"^attributes #\d+ = .*$", "", code, flags=re.M)
    code = re.sub(r"(\)|\]) #\d+", r"\1", code)
    places = [
        f"{a}.{x}" for a in ("tid", "ctaid", "ntid", "nctaid") for x in ("x", "y", "z")
    ]
    code = re.sub(
        r"call [^@]*@llvm\.nvvm\.read\.ptx\.sreg\.([a-z]+\.[xyz])\(\)",
        lambda m: f"call i32 @host_sreg(i32 {places.index(m[1])})",
        code,
    )
    code = code.replace("@llvm.nvvm.barrier0()", "@host_barrier()")
    code = re.sub(r"^declare .*@(llvm\.nvvm\.|host_).*$", "", code, flags=re.M)
    code += "\ndeclare i32 @host_sreg(i32)\ndeclare void @host_barrier()\n"
    given = re.search(rf"define [^@]*@{kernel}\((.*?)\)", code)[1]
    kinds = [re.match(r"<[^>]*>|\w+", p)[0] for p in given.split(", ") if p]
    # A launch hands over the address of every argument.
    lines = [f"define void @run_{i}(ptr %p) {{"]
    for n, kind in enumerate(kinds):
        lines += [
            f"  %a{n} = getelementptr ptr, ptr %p, i64 {n}",
            f"  %b{n} = load ptr, ptr %a{n}",
            f"  %c{n} = load {kind}, ptr %b{n}, align 4",
        ]
    call = ", ".join(f"{kind} %c{n}" for n, kind in enumerate(kinds))
    lines += [f"  call void @{kernel}({call})", "  ret void", "}", ""]
    return code + "\n".join(lines)


def compiled(A, how, folder):
    """The library of a form's card kernels, and the name of its function."""
    from mrlang import _compile
    from mrlang._apply import form

    clang, dis = tool("clang++"), tool("llvm-dis")
    cuda = [
        [
            f"{p} {how}" if p.startswith("--mri-lower-matrix") else p
            for p in _compile._CUDA[0]
        ],
        [
            p.replace("=format=assembly", "=format=offloading")
            for p in _compile._CUDA[1]
        ],
    ]
    patch = pytest.MonkeyPatch()
    patch.setattr(_compile, "_CUDA", cuda)
    patch.setattr(_compile, "_deflate_images", lambda code: code)
    try:
        text, _ = form(A, device=torch.device("cuda"), dtype=torch.complex64)
        host = _compile._ir(text, True, "cuda", folder).read_text()
    finally:
        patch.undo()
    files = []

    def kept(m):
        i = len(files)
        raw = re.sub(
            rb"\\(\\|[0-9A-F]{2})",
            lambda e: b"\\" if e[1] == b"\\" else bytes([int(e[1], 16)]),
            m[2].encode("latin-1"),
        )
        (folder / "k.bc").write_bytes(raw)
        done = subprocess.run(
            [dis, str(folder / "k.bc"), "-o", "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        files.append(folder / f"k{i}.ll")
        files[-1].write_text(on_host(done.stdout, i))
        return f'{m[1]}[4 x i8] c"{i:03d}\\00"'

    host = IMAGE.sub(kept, host)
    runs = [f"run_{i}" for i in range(len(files))]
    files.append(folder / "host.ll")
    files[-1].write_text(host)
    files.append(folder / "run.cpp")
    files[-1].write_text(
        RUNTIME
        + "".join(f'extern "C" void {run}(void **);\n' for run in runs)
        + f"extern Run const runs[] = {{{', '.join(runs)}}};\n"
    )
    lib = folder / "lib.so"
    line = [clang, "-O1", "-shared", "-fPIC", "-std=c++20", "-pthread", "-o", str(lib)]
    done = subprocess.run(
        [*line, "-Wno-override-module", *map(str, files)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return ctypes.CDLL(str(lib)), re.search(r"define void @(mrlang_k_\w+)\(", host)[1]


def descriptor(x):
    """The arguments a memref takes: allocated, aligned, offset, sizes, strides."""
    at = ctypes.c_void_p(x.data_ptr())
    numbers = [0, *x.shape, *x.stride()]
    return [at, at, *map(ctypes.c_int64, numbers)]


WAYS = {
    "tiles": "tiles=1",
    "deep": "tiles=1 deep=8",
    "two at once": "tiles=1 ahead=2",
    "deep, four at once": "tiles=1 deep=8 ahead=4",
    "strips": "tiles=0",
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("weights", [torch.float32, torch.complex64])
@pytest.mark.parametrize("adjoint", [False, True])
def test_every_way_gives_the_product(way, weights, adjoint, tmp_path):
    from mrlang._linop import Diagonal, Mix

    g = torch.Generator().manual_seed(1)
    # No size is a whole number of blocks, tiles or sums of a thread.
    lead, lines, sums, terms = 2, 67, 70, 37
    W = torch.randn(sums, terms, dtype=weights, generator=g)
    over = torch.randn(terms, dtype=torch.complex64, generator=g)
    M = Mix(W, (lead, lines, terms), axis=2)
    if adjoint:
        A, given = M.H, [W]
        x = torch.randn(lead, lines, sums, dtype=torch.complex64, generator=g)
        want = x @ W.conj().to(torch.complex64)
    else:
        A, given = M @ Diagonal(over, (lead, lines, terms)), [W, over]
        x = torch.randn(lead, lines, terms, dtype=torch.complex64, generator=g)
        want = (x * over) @ W.T.to(torch.complex64)
    lib, name = compiled(A, WAYS[way], tmp_path)
    y = torch.full_like(want, float("nan"))
    call = getattr(lib, name)
    call.restype = None
    call(*(v for t in (x, *given, y) for v in descriptor(t)))
    assert float((y - want).abs().max()) < 1e-4
    launches = (ctypes.c_int * 8).in_dll(lib, "launches")
    # Strips have the matrix turned first, where it does not lie that way.
    assert sum(launches) == (2 if way == "strips" and not adjoint else 1)
