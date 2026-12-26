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
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <thread>
#include <vector>
thread_local int32_t host_id[12];  // thread, block, block's threads, grid
static std::barrier<> *turn;
int launches[8], largest, transforms;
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
// A plain sum in place of cuFFT.  Flags: 1 inverse, 2 centered, 4 scaled.
void mrlang_cuda_fft_c2c_f32(int64_t rank, void *at, int64_t axes, int64_t flags) {
  using C = std::complex<float>;
  C *x = *((C **)at + 1);
  const int64_t *n = (int64_t *)at + 3, *step = n + rank;
  int64_t all = 1;
  for (int64_t d = 0; d < rank; ++d) all *= n[d];
  ++transforms;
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
                                         double((j - half) * (k - half)) / n[a]);
      }
      for (int64_t k = 0; k < n[a]; ++k)
        x[from + k * step[a]] = C(line[k] / (flags & 4 ? std::sqrt(n[a]) : 1.0));
    }
  }
}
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
    # Shared memory of a size that the launch says.
    code = re.sub(
        r"@(__dynamic_shmem__\w*) = .*\[0 x i8\]( undef)?",
        r"@\1 = internal global [1048576 x i8] zeroinitializer",
        code,
    )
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
    kinds = re.findall(r"(\{[^}]*\}|<[^>]*>|\w+)[^,]*(?:, |$)", given)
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
            f"{p} {how}" if p.startswith("--mri-lower-matrix") and how else p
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
    "deep": "tiles=1 deep=1",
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


@pytest.mark.parametrize("sums, terms", [(70, 38), (69, 37), (24, 131)])
@pytest.mark.parametrize("how", [1, 3, 5, 7])
@pytest.mark.parametrize("many", [1, 100000])
@pytest.mark.parametrize("adjoint", [False, True])
def test_a_matrix_that_is_its_mirror_image(sums, terms, how, many, adjoint, tmp_path):
    """Half the products: the same for middles on a place and between two."""
    from mrlang._linop import Diagonal, Mix
    from mrlang._ramp import mirrored

    g = torch.Generator().manual_seed(1)
    lead, lines = 2, 67
    rows, columns = how >> 1 & 1, how >> 2
    W = torch.randn(sums, terms, dtype=torch.float32, generator=g)
    part = W[rows:, columns:]
    part[:] = (part + part.flip(0, 1)) / 2
    assert mirrored(W) == how
    over = torch.randn(terms, dtype=torch.complex64, generator=g)
    M = Mix(W, (lead, lines, terms), axis=2, mirrored=how)
    if adjoint:
        A, given = M.H, [W]
        x = torch.randn(lead, lines, sums, dtype=torch.complex64, generator=g)
        want = x @ W.to(torch.complex64)
    else:
        A, given = M @ Diagonal(over, (lead, lines, terms)), [W, over]
        x = torch.randn(lead, lines, terms, dtype=torch.complex64, generator=g)
        want = (x * over) @ W.T.to(torch.complex64)
    lib, name = compiled(A, f"tiles=1 many={many}", tmp_path)
    y = torch.full_like(want, float("nan"))
    call = getattr(lib, name)
    call.restype = None
    call(*(v for t in (x, *given, y) for v in descriptor(t)))
    assert float((y - want).abs().max()) < 1e-4
    launches = (ctypes.c_int * 8).in_dll(lib, "launches")
    assert sum(launches) == 1


@pytest.mark.parametrize("coils, most", [(6, 1), (3, 1), (6, 7)])
@pytest.mark.parametrize("way", ["there and back", "there", "back", "real", "phase"])
def test_an_echo_train_by_its_phases(way, coils, most, tmp_path):
    """``A``, ``A^H`` and ``A^H A`` with a field map, one launch or one for some of the
    coils; and ``A^H A`` on images that are real, or but for a phase."""
    from mrlang._line_times import echoes_normal
    from mrlang._linop import RealPairs

    g = torch.Generator().manual_seed(1)
    nz, ny, nx, folds, size = 4, 38, 11, 2, 8
    pairs = way in ("real", "phase")
    if pairs:
        nx = 14
    maps = torch.randn(coils, nz, ny, nx, dtype=torch.complex64, generator=g)
    field = 200 * torch.rand(nz, ny, nx, generator=g) - 100
    x = torch.randn(nz, ny, nx, dtype=torch.complex64, generator=g)
    phase = torch.randn(nz, ny, nx, dtype=torch.complex64, generator=g)
    phase = phase if way == "phase" else torch.ones_like(phase)
    if pairs:
        half, x = torch.view_as_complex(x.real.unflatten(-1, (-1, 2)).contiguous()), (
            x.real * phase
        )
    # Three shots of 11 lines, and more of them for a table that fills a block.
    first = torch.arange(3).repeat(most)
    time, ky, kz = 1e-3 * first.double(), 2.0 * first, first % 2
    step, up, over = 4e-4, 3, 1
    k = torch.arange(16)
    lines = first[:, None], k[None]
    turns = [
        (time[:, None] + step * k),
        ky[:, None] - ny // 2 + up * lines[1],
        kz[:, None] + over * lines[1],
    ]
    weights = torch.rand(len(first), 16, generator=g) * (k < 11)
    middle = [v.unflatten(1, (2, size)).double().mean(-1).flatten() for v in turns]
    runs = torch.stack([middle[0], 2 * middle[1], 2 * middle[2]], -1).float()
    steps = torch.tensor([step / 2, up, over])
    w = weights.unflatten(1, (2, size)).flatten(0, 1)
    N = echoes_normal(maps, field, runs, w, steps, folds)

    z, y = torch.arange(nz) - nz // 2, torch.arange(ny) - ny // 2
    t, a, b = (v.flatten().double() for v in turns)
    angle = field.double()[..., None] * t - (y[:, None] * a / ny)[:, None]
    angle = angle - (z[:, None] * b / nz)[:, None, None]
    E = torch.polar(torch.ones_like(angle), 2 * torch.pi * angle) * weights.flatten()
    s = torch.einsum("zyxl,czyx,zyx->czlx", E, maps.to(E), x.to(E))
    s = s.unflatten(1, (folds, -1)).sum(1, keepdim=True).expand(-1, folds, -1, -1, -1)
    want = torch.einsum(
        "zyxl,czyx,czlx->zyx", E.conj(), maps.to(E).conj(), s.flatten(1, 2)
    )
    A = N._factors()
    if pairs:
        R = RealPairs((nz, ny, nx), phase if way == "phase" else None)
        A, x = R.H @ N @ R, half
        want = (want * phase.conj()).real.unflatten(-1, (-1, 2)).contiguous()
        want = torch.view_as_complex(want)
    elif way != "there and back":
        A = A[2] @ A[3] if way == "there" else A[0] @ A[1]
        # One of the partitions that fall on each other, and runs of lines.
        samples = s.flatten(1, 2)[:, : nz // folds].unflatten(-2, w.shape)
        samples = samples.to(torch.complex64).contiguous()
        x, want = (x, samples) if way == "there" else (samples, want)
    else:
        A = N
    lib, name = compiled(A, "", tmp_path)
    got = torch.full(A.oshape, float("nan"), dtype=x.dtype)
    call = getattr(lib, name)
    call.restype = None
    train = field, runs, w, steps
    given = (x, *train, maps) if way == "there" else (x, maps, *train)
    if way == "phase":
        given = (x, phase, *given[1:])
    sizes = [ctypes.c_int64(folds)] * (1 if way in ("there", "back") else 2)
    call(*(v for t in given for v in descriptor(t)), *sizes, *descriptor(got))
    off = (got - want).abs().max() / want.abs().max()
    assert float(off) < 2e-5
    launches = (ctypes.c_int * 8).in_dll(lib, "launches")
    # Shared memory has room for 29 runs with 3 coils: 42 take two launches, for 3 coils each.
    assert sum(launches) == (4 if most > 1 else 1)


KINDS = ["shots", "lattice", "every partition", "together", "one"]


@pytest.mark.parametrize("kind", KINDS)
def test_encodings_that_are_echo_trains(kind, tmp_path, monkeypatch):
    """``FieldCorrected`` finds the trains, and their kernel is `A^H A`."""
    import mrlang as mr
    from mrlang import _line_times

    g = torch.Generator().manual_seed(2)
    coils, nz, ny, nx = 5, 10 if kind == "lattice" else 6, 60, 9
    y, z = torch.arange(ny), torch.arange(nz)[:, None]
    mask = (y % 2 == 0) & (y >= 14)
    maps = torch.randn(coils, nz, ny, nx, dtype=torch.complex64, generator=g)
    times = 4e-4 * (y // 2).double()
    if kind == "shots":  # three, each with a start of its own, on a shifted lattice
        mask = mask & ((z - y // 2) % 3 == 0)
        times = 7e-4 * (y // 6) + 1e-4 * (y // 2 % 3)
    if kind == "lattice":  # moved on from line to line, five partitions left
        mask = mask & ((z - y // 2) % 2 == 0)
    field = 150 * torch.rand(nz, ny, nx, generator=g) - 50
    x = torch.randn(nz, ny, nx, dtype=torch.complex64, generator=g)
    if kind == "together":
        turns = (z - nz // 2) * (y // 2 % 3) / 3 + 0.2 * y.double()
        phase = torch.polar(torch.ones_like(turns), -2 * torch.pi * turns)[..., None]
        E = mr.Sense(
            maps.transpose(0, 1),
            sets=True,
            mask=mask[:, None].float(),
            slice_phase=phase.to(torch.complex64),
        )
    elif kind == "one":
        maps, field, x = maps[:, 0], field[0], x[0]
        E = mr.Sense(maps, mask=mask[:, None].float())
    else:
        E = mr.Sense(maps, mask=mask.expand(nz, ny)[:, :, None].float())
    A = mr.FieldCorrected(E, field, times[:, None].float())
    monkeypatch.setattr(_line_times._runtime, "jit_enabled", lambda: True)
    made = A.own._as_train(whole=False)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    want = A.N(x), A(x), A.H(y)

    usual = mr._apply._run

    def on_card(op, x, into=None, **how):
        """The library's function for one of the train's three operators."""
        if not any(op is A for A in (made.normal, made.there, made.back)):
            return usual(op, x, into, **how)
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        lib, name = compiled(op, "", folder)
        N = made.normal._factors()
        given = [A.own.maps, *N[2].given]
        given = given[1:] + given[:1] if op is made.there else given
        got = torch.full(op.oshape, float("nan"), dtype=x.dtype)
        arrays = (v for t in (x, *given) for v in descriptor(t))
        sizes = [ctypes.c_int64(made.folds)] * (2 if op is made.normal else 1)
        call = getattr(lib, name)
        call.restype = None
        call(*arrays, *sizes, *descriptor(got))
        return got if into is None else into.copy_(got)

    monkeypatch.setattr(mr._apply, "_run", on_card)
    assert made is not None
    A.own._normal = (made,)
    for got, right in zip((A.N(x), A(x), A.H(y)), want, strict=True):
        assert float((got - right).norm() / right.norm()) < 3e-6
    # The acquired lines alone, as a series brings them to a card.
    few, rows = mr._lattice.from_lines(A.H, torch.device("cpu"))
    assert len(rows) == coils * made.count * len(made.slots)
    got = few(y.reshape(-1, y.shape[-1])[rows].view(few.ishape))
    assert float((got - want[2]).norm() / want[2].norm()) < 3e-6


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("apart", [2, 3, 6])
@pytest.mark.parametrize("way", ["there", "back"])
def test_no_pass_only_scales(way, apart, listed, tmp_path, monkeypatch):
    """An encoding with a regular pattern is three passes over the arrays and its three
    transforms: their scales and signs go into the sums and tables before them.  Places
    that share a value of a short grid are one thread's, a few of them at a time.
    ``listed``: samples as the lines acquired, one of them left out."""
    import mrlang as mr
    from mrlang import _cost, _lattice, _runtime
    from mrlang._apply import form
    from mrlang._linop import _Compose

    g = torch.Generator().manual_seed(1)
    nz, ny, nx = 4, 24, 6
    # Coils that fill a thread's group, and some left over.
    maps = torch.randn(4 + apart % 4, nz, ny, nx, dtype=torch.complex64, generator=g)
    mask = torch.zeros(nz, ny, 1)
    for ky in range(0, ny, apart):
        mask[ky // apart % 2 :: 2, ky] = 1
    if listed:
        mask[tuple(mask.nonzero()[1])] = 0
        at = mask[:, :, 0].nonzero().flip(0)
        A = mr.Sense(maps, positions=at)
    else:
        A = mr.Sense(maps, mask=mask)
    A = A if way == "there" else A.H
    x = given = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    if listed and way == "back":
        given = torch.zeros(maps.shape, dtype=x.dtype)
        given[:, at[:, 0], at[:, 1]] = x

    def centred(transform, x):
        x = torch.fft.ifftshift(x, dim=(1, 2, 3))
        return torch.fft.fftshift(transform(x, norm="ortho", dim=(1, 2, 3)), (1, 2, 3))

    if way == "there":
        want = mask * centred(torch.fft.fftn, maps * x)
        want = want[:, at[:, 0], at[:, 1]] if listed else want
    else:
        want = (maps.conj() * centred(torch.fft.ifftn, mask * given)).sum(0)
    monkeypatch.setattr(_cost, "shortened", lambda *a, **k: True)
    monkeypatch.setattr(_runtime, "has_kernel", lambda *a: (True, True))
    short = _lattice.stand_in(A, torch.device("cpu"))
    assert short is not A
    if listed:  # the reshape between list and grid moves nothing
        parts = [f for f in short._factors() if not getattr(f, "_view", False)]
        assert len(parts) == len(short._factors()) - 1
        short = _Compose(parts)
        x = x.reshape(short.ishape)
    _, given = form(short, device=torch.device("cpu"), dtype=torch.complex64)
    lib, name = compiled(short, "", tmp_path)
    got = torch.full(short.oshape, float("nan"), dtype=x.dtype)
    call = getattr(lib, name)
    call.restype = None
    call(*(v for t in (x, *given, got) for v in descriptor(t)))
    got = got.reshape(want.shape)
    assert float((got - want).abs().max() / want.abs().max()) < 1e-5
    launches = (ctypes.c_int * 8).in_dll(lib, "launches")
    assert sum(launches) == 3 and ctypes.c_int.in_dll(lib, "transforms").value == 3
