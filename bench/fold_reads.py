"""How a card should read coil maps where a regular pattern folds the image.

    python bench/fold_reads.py
    python bench/fold_reads.py --shape 32 432 496 --fold 2 12 --coils 12

Interleaved shots of an undersampled scan fold many places of the image onto one:
``in_three_any`` (runtime/cuda/lines/fold.cuh) sums over them, transforms the short
lines and takes them back to the image.  Its two outer passes read all coil maps
once each and do little else, so they should take what the memory takes.  The whole
normal took 7.2 ms on an A40 with 12 coils, 19.2 with 32, where the kernels by hand
(runtime/cuda/shots.cu, since gone) took
about 4.5 and 11.  This times the two passes alone in
several forms, to see whether the reading is to blame:

- ``coils``: how many coils a thread has in registers at a time, and ``places``: of
  how many places it asks for the maps before it uses the first;
- ``table``: where a place lies and its phase are read from memory, or computed;
- ``tiles``: a warp starts at a line's beginning, or lies across two lines;
- ``staged``: on the way back a thread keeps some places and goes over the coils, with
  the sums of its warp in shared memory (``k_spread`` of that file), and does not go
  over the places with the sums of all coils in registers.

It is not.  A40, 12 and 32 coils: the form that `in_three_any` has takes 1.25 and
3.19 ms there, 1.27 and 3.42 back, 87 to 93 % of the speed of reading the maps in a
row, and none of the others is more than 4 % faster.  A later
library took 3.2 ms, and 2.8 without an array on the thread's stack; what else had cost
time was not traced (docs/design/rules-in-mlir.md, "Motion by shots").  ``--whole``
lists the time of every kernel in the real normal operator.

An experiment; not part of the package.  The kernels are compiled here by NVRTC, which
comes with PyTorch.  One JSON line a form: ms, GB/s, registers a thread.
"""

import argparse
import ctypes
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
from bench_cufft_callbacks import library  # noqa: E402

SOURCE = r"""
struct Fold {
	const float2 *src, *maps, *phases;
	const int* to;		// (places, short z, short y), rows of the image
	float2 *sums, *dst;
	int nz, ny, nx, fz, fy, coils;
};

#define UNROLL _Pragma("unroll")
#define NIL float2{ 0.f, 0.f }

__device__ __forceinline__ void add(float2& s, float2 a, float2 b)
{
	s.x += a.x * b.x - a.y * b.y;
	s.y += a.x * b.y + a.y * b.x;
}
__device__ __forceinline__ void addc(float2& s, float2 a, float2 b)
{
	s.x += a.x * b.x + a.y * b.y;
	s.y += a.y * b.x - a.x * b.y;
}

struct Here { int q, x; bool live; };

// The short place of a thread, `unit` of `units` blocks' worth of them.
__device__ __forceinline__ Here here(const Fold& f, unsigned block, int tid)
{
	const int rows = f.nz / f.fz * (f.ny / f.fy);
#if TILES
	const int tiles = (f.nx + THREADS - 1) / THREADS;
	const int q = block / tiles, x = (block - q * tiles) * THREADS + tid;
	return Here{ q, x, q < rows && x < f.nx };
#else
	const size_t at = block * (size_t)THREADS + tid;
	return Here{ (int)(at / f.nx), (int)(at % f.nx), at < rows * (size_t)f.nx };
#endif
}

__device__ __forceinline__ size_t place(const Fold& f, int m, int q, float2* phase)
{
#if TABLE
	const int row = f.to[m * (f.nz / f.fz) * (f.ny / f.fy) + q];
	*phase = f.phases[row];
#else
	const int my = f.ny / f.fy, z = q / my + m / f.fy * (f.nz / f.fz);
	const int y = q % my + m % f.fy * my;
	const int row = z * f.ny + y;
	*phase = float2{ 1.f, 0.f };
#endif
	return row * (size_t)f.nx;
}

extern "C" __global__ void gather(Fold f)
{
	const int groups = (f.coils + COILS - 1) / COILS;
	const Here h = here(f, blockIdx.x / groups, threadIdx.x);
	const int c0 = blockIdx.x % groups * COILS;

	if (!h.live)
		return;

	const size_t all = (size_t)f.nz * f.ny * f.nx, each = all / (f.fz * f.fy);
	float2 sum[COILS];
	UNROLL for (int c = 0; c < COILS; c++)
		sum[c] = float2{ 0.f, 0.f };

	for (int m0 = 0; m0 < f.fz * f.fy; m0 += PLACES) {

		float2 in[PLACES], w[PLACES][COILS];

		UNROLL for (int e = 0; e < PLACES; e++) {

			float2 phase;
			const size_t g = place(f, m0 + e, h.q, &phase) + h.x;
			const float2 v = f.src[g];

			in[e] = float2{ 0.f, 0.f };
			add(in[e], v, phase);
			UNROLL for (int c = 0; c < COILS; c++)
				w[e][c] = (c0 + c < f.coils) ? f.maps[(c0 + c) * all + g] : NIL;
		}

		UNROLL for (int e = 0; e < PLACES; e++)
			UNROLL for (int c = 0; c < COILS; c++)
				add(sum[c], in[e], w[e][c]);
	}

	UNROLL for (int c = 0; c < COILS; c++)
		if (c0 + c < f.coils)
			f.sums[(c0 + c) * each + h.q * (size_t)f.nx + h.x] = sum[c];
}

#if !STAGED
extern "C" __global__ void scatter(Fold f)
{
	const Here h = here(f, blockIdx.x, threadIdx.x);

	if (!h.live)
		return;

	const size_t all = (size_t)f.nz * f.ny * f.nx, each = all / (f.fz * f.fy);
	const size_t own = h.q * (size_t)f.nx + h.x;

	for (int c0 = 0; c0 < f.coils; c0 += COILS) {

		float2 back[COILS];
		UNROLL for (int c = 0; c < COILS; c++)
			back[c] = (c0 + c < f.coils) ? f.sums[(c0 + c) * each + own] : NIL;

		for (int m0 = 0; m0 < f.fz * f.fy; m0 += PLACES) {

			float2 w[PLACES][COILS], phase[PLACES];
			size_t g[PLACES];

			UNROLL for (int e = 0; e < PLACES; e++) {

				g[e] = place(f, m0 + e, h.q, &phase[e]) + h.x;
				UNROLL for (int c = 0; c < COILS; c++)
					w[e][c] = (c0 + c < f.coils) ? f.maps[(c0 + c) * all + g[e]] : NIL;
			}

			UNROLL for (int e = 0; e < PLACES; e++) {

				float2 v{ 0.f, 0.f }, to = c0 ? f.dst[g[e]] : float2{ 0.f, 0.f };
				UNROLL for (int c = 0; c < COILS; c++)
					addc(v, back[c], w[e][c]);
				addc(to, v, phase[e]);
				f.dst[g[e]] = to;
			}
		}
	}
}
#else
// A block has 32 neighbours along the readout; a warp has PLACES places of them.
extern "C" __global__ void scatter(Fold f)
{
	__shared__ float2 staged[COILS][32];
	const int lane = threadIdx.x / 32, tx = threadIdx.x % 32, warps = blockDim.x / 32;
	const int tiles = (f.nx + 31) / 32, M = f.fz * f.fy;
	const int q = blockIdx.x / tiles, x = (blockIdx.x - q * tiles) * 32 + tx;
	const size_t all = (size_t)f.nz * f.ny * f.nx, each = all / M;
	const size_t own = q * (size_t)f.nx + x;
	const bool live = x < f.nx;
	float2 v[PLACES], phase[PLACES];
	size_t g[PLACES];

	UNROLL for (int e = 0; e < PLACES; e++) {

		v[e] = phase[e] = float2{ 0.f, 0.f };
		g[e] = (lane * PLACES + e < M)
			? place(f, lane * PLACES + e, q, &phase[e]) + x : 0;
	}

	for (int c0 = 0; c0 < f.coils; c0 += COILS) {

		__syncthreads();
		for (int c = lane; c < COILS; c += warps)
			staged[c][tx] = (live && c0 + c < f.coils)
				? f.sums[(c0 + c) * each + own] : NIL;
		__syncthreads();

		float2 w[PLACES][COILS];
		UNROLL for (int e = 0; e < PLACES; e++)
			UNROLL for (int c = 0; c < COILS; c++)
				w[e][c] = (live && c0 + c < f.coils && lane * PLACES + e < M)
					? f.maps[(c0 + c) * all + g[e]] : NIL;
		UNROLL for (int e = 0; e < PLACES; e++)
			UNROLL for (int c = 0; c < COILS; c++)
				addc(v[e], staged[c][tx], w[e][c]);
	}

	UNROLL for (int e = 0; e < PLACES; e++)
		if (live && lane * PLACES + e < M) {

			float2 to{ 0.f, 0.f };
			addc(to, v[e], phase[e]);
			f.dst[g[e]] = to;
		}
}
#endif

// What the memory gives: all maps, line after line.
extern "C" __global__ void straight(Fold f)
{
	const size_t n = (size_t)f.nz * f.ny * f.nx * f.coils;
	const size_t t = (size_t)gridDim.x * blockDim.x;
	float2 s{ 0.f, 0.f };
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += t) {
		s.x += f.maps[i].x;
		s.y += f.maps[i].y;
	}
	if (s.x == 1.2345f)
		f.dst[0] = s;
}
"""


class Fold(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_void_p) for n in ("src", "maps", "phases", "to", "sums", "dst")
    ] + [(n, ctypes.c_int) for n in ("nz", "ny", "nx", "fz", "fy", "coils")]


def compiled(rtc, **defines) -> bytes:
    major, minor = torch.cuda.get_device_capability()
    program = ctypes.c_void_p()
    made = rtc.nvrtcCreateProgram(
        ctypes.byref(program), SOURCE.encode(), b"fold_reads.cu", 0, None, None
    )
    options = [f"--gpu-architecture=sm_{major}{minor}", "-std=c++17"]
    options += [f"-D{k}={int(v)}" for k, v in defines.items()]
    words = (ctypes.c_char_p * len(options))(*(o.encode() for o in options))
    size = ctypes.c_size_t()
    if made or rtc.nvrtcCompileProgram(program, len(options), words):
        rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(program, log)
        raise SystemExit(log.value.decode())
    rtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    image = ctypes.create_string_buffer(size.value)
    rtc.nvrtcGetCUBIN(program, image)
    return image.raw


class Kernels:
    def __init__(self, cuda, image):
        self.cuda, self.module = cuda, ctypes.c_void_p()
        self.ok(cuda.cuModuleLoadData(ctypes.byref(self.module), image))

    @staticmethod
    def ok(status):
        if status:
            raise SystemExit(f"CUDA error {status}")

    def __call__(self, name, fold, blocks, threads):
        """Milliseconds, the median of 15, and the registers of a thread."""
        f, regs = ctypes.c_void_p(), ctypes.c_int()
        self.ok(
            self.cuda.cuModuleGetFunction(ctypes.byref(f), self.module, name.encode())
        )
        self.ok(self.cuda.cuFuncGetAttribute(ctypes.byref(regs), 4, f))
        args = (ctypes.c_void_p * 1)(ctypes.addressof(fold))
        times = []
        for _ in range(20):
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.ok(
                self.cuda.cuLaunchKernel(
                    f, blocks, 1, 1, threads, 1, 1, 0, None, args, None
                )
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        return 1e3 * statistics.median(times[5:]), regs.value

    def free(self):
        self.cuda.cuModuleUnload(self.module)


# coils, places, table, tiles, staged, threads.  The first is `in_three_any` as it is.
FORMS = [
    (16, 1, 1, 0, 0, 128),
    (16, 1, 1, 1, 0, 128),
    (16, 1, 0, 0, 0, 128),
    (16, 1, 0, 1, 0, 128),
    (16, 1, 0, 1, 0, 32),
    (12, 1, 0, 1, 0, 128),
    (12, 2, 0, 1, 0, 128),
    (4, 1, 0, 1, 0, 128),
    (4, 4, 0, 1, 0, 128),
    (4, 8, 0, 1, 0, 32),
    (4, 8, 1, 1, 0, 128),
    (4, 8, 0, 1, 1, 128),
    (4, 4, 0, 1, 1, 128),
    (4, 8, 1, 1, 1, 128),
    (1, 8, 0, 1, 0, 128),
    (1, 8, 0, 1, 1, 128),
    (2, 8, 0, 1, 1, 128),
]


def whole(shape, coils, times=10):
    """Every kernel that ``A.N`` of the library runs for a shot of three, regular
    lines, by PyTorch's profiler, a line each: how often a call and ms a call."""
    import mrlang as mr
    from bench_motion import shots
    from torch.profiler import ProfilerActivity, profile

    mask = shots(shape)[0][:, :, None].float().cuda()
    maps = torch.randn(coils, *shape, dtype=torch.complex64, device="cuda")
    N = mr.Sense(maps, mask=mask).N
    x = torch.randn(*shape, dtype=torch.complex64, device="cuda")
    for _ in range(3):
        N(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(times):
        N(x)
    torch.cuda.synchronize()
    print(json.dumps({"A.N ms": 1e3 * (time.perf_counter() - start) / times}))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(times):
            N(x)
        torch.cuda.synchronize()
    for e in p.key_averages():
        if e.self_device_time_total:
            ms = e.self_device_time_total / 1e3 / times
            row = {"kernel": e.key, "a call": e.count / times, "ms": round(ms, 3)}
            print(json.dumps(row))


def main():
    parse = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parse.add_argument("--shape", type=int, nargs=3, default=(32, 432, 496))
    parse.add_argument("--fold", type=int, nargs=2, default=(2, 12))
    parse.add_argument("--coils", type=int, default=12)
    parse.add_argument("--whole", action="store_true", help="the real operator")
    args = parse.parse_args()
    if args.whole:
        return whole(tuple(args.shape), args.coils)
    (nz, ny, nx), (fz, fy), coils = args.shape, args.fold, args.coils
    many, short = fz * fy, nz // fz * (ny // fy)

    def random(*shape):
        return torch.randn(*shape, dtype=torch.complex64, device="cuda")

    src, maps = random(nz, ny, nx), random(coils, nz, ny, nx)
    rows = torch.arange(nz * ny, device="cuda").view(fz, nz // fz, fy, ny // fy)
    to = rows.permute(0, 2, 1, 3).reshape(many, short).to(torch.int32).contiguous()
    phases = torch.ones(nz * ny, dtype=torch.complex64, device="cuda")
    folded = (src * maps).view(coils, fz, nz // fz, fy, ny // fy, nx).sum((1, 3))
    want = (folded[:, None, :, None] * maps.conj().view(
        coils, fz, nz // fz, fy, ny // fy, nx)).sum(0).view(nz, ny, nx)  # fmt: skip
    sums, dst = torch.zeros_like(folded), torch.zeros_like(src)
    held = [t.data_ptr() for t in (src, maps, phases, to, sums, dst)]
    fold = Fold(*held, nz, ny, nx, fz, fy, coils)
    rtc, cuda = library("nvrtc"), ctypes.CDLL("libcuda.so.1")
    giga = maps.numel() * 8 / 1e6  # ms to GB/s

    for coil, places, table, tiles, staged, threads in FORMS:
        if many % places:
            continue
        run = Kernels(cuda, compiled(
            rtc, COILS=coil, PLACES=places, TABLE=table, TILES=tiles, STAGED=staged,
            THREADS=threads,
        ))  # fmt: skip
        groups = -(-coils // coil)
        blocks = short * -(-nx // threads) if tiles else -(-short * nx // threads)
        there, regs = run("gather", fold, blocks * groups, threads)
        if staged:
            back = run("scatter", fold, short * -(-nx // 32), 32 * many // places)
        else:
            back = run("scatter", fold, blocks, threads)
        off = (dst - want).norm() / want.norm()
        print(json.dumps({
            "coils": coil, "places": places, "table": table, "tiles": tiles,
            "staged": staged, "threads": threads,
            "gather ms": round(there, 2), "GB/s": round(giga / there),
            "registers": regs,
            "scatter ms": round(back[0], 2), "scatter GB/s": round(giga / back[0]),
            "scatter registers": back[1], "off": f"{off:.0e}",
        }), flush=True)  # fmt: skip
        if (coil, places) == (16, 1) and table and not tiles:
            best, _ = run("straight", fold, 84 * 16, 128)
            print(
                json.dumps({"straight ms": round(best, 2), "GB/s": round(giga / best)})
            )
        run.free()


if __name__ == "__main__":
    main()
