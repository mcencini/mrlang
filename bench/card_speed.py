"""What a card's memory and its last cache give, for the limits of ``bench/limits.py``.

    python bench/card_speed.py

One JSON line a size: GB/s read, copied (a read and a write) and added (two reads and a
write, as the planner's probe in src/mrlang/_choices.py does it).  Small sizes are gone
over many times inside one launch.  The probe starts a kernel for each time instead, so
at 3 MiB it times the launch, 5 us, and not the cache.  The kernels are compiled by
NVRTC, which comes with PyTorch.
"""

import ctypes
import json

import fold_reads
import torch

fold_reads.SOURCE = r"""
struct Way {
	float2 *a, *b, *c;
	size_t n;
	int times;
};

#define EVERY(body)                                                       \
	const size_t t = (size_t)gridDim.x * blockDim.x;                      \
	const size_t from = blockIdx.x * (size_t)blockDim.x + threadIdx.x;    \
	for (int k = 0; k < w.times; ++k)                                     \
		for (size_t i = from; i < w.n; i += t) {                          \
			body;                                                         \
		}

extern "C" __global__ void read(Way w)
{
	// Volatile: the same read again must not be left out.
	const volatile unsigned long long *a = (unsigned long long *)w.a;
	unsigned long long s = 1;
	EVERY(s ^= a[i])
	if (s == 12345)
		w.c[0].x = 0.f;
}

extern "C" __global__ void copy(Way w)
{
	const volatile unsigned long long *a = (unsigned long long *)w.a;
	volatile unsigned long long *c = (unsigned long long *)w.c;
	EVERY(c[i] = a[i])
}

extern "C" __global__ void add(Way w)
{
	const volatile unsigned long long *a = (unsigned long long *)w.a;
	const volatile unsigned long long *b = (unsigned long long *)w.b;
	volatile unsigned long long *c = (unsigned long long *)w.c;
	EVERY(c[i] = a[i] + b[i])
}
"""


class Way(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in "abc"]
    _fields_ += [("n", ctypes.c_size_t), ("times", ctypes.c_int)]


def main():
    cuda, rtc = ctypes.CDLL("libcuda.so.1"), fold_reads.library("nvrtc")
    torch.zeros(1, device="cuda")  # PyTorch opens the card, which the kernels need
    run = fold_reads.Kernels(cuda, fold_reads.compiled(rtc))
    processors = torch.cuda.get_device_properties(0).multi_processor_count
    for mib in (0.75, 1.5, 3, 4.5, 6, 12, 48, 768):  # of all arrays of a way together
        line = {"MiB": mib}
        for name, arrays in (("read", 1), ("copy", 2), ("add", 3)):
            n = int(mib * 2**20) // (8 * arrays)
            held = [torch.zeros(n, dtype=torch.complex64, device="cuda")]
            held += [torch.zeros_like(held[0]) for _ in range(arrays - 1)]
            a, b, c = held[0], held[min(1, arrays - 1)], held[-1]
            times = max(1, int(3072 / mib))
            way = Way(a.data_ptr(), b.data_ptr(), c.data_ptr(), n, times)
            ms, _ = run(name, way, processors * 8, 256)
            line[name] = round(8 * arrays * n * times / ms / 1e6)
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
