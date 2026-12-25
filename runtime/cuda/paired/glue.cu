/* mrlang's side of bartorch's pair kernels: the stream they run on. */
#include <cuda_runtime_api.h>

static thread_local cudaStream_t current = 0;

extern "C" cudaStream_t mrlang_cuda_paired_current(void) { return current; }
extern "C" void mrlang_cuda_paired_stream(void* stream) { current = (cudaStream_t)stream; }
extern "C" int mrlang_cuda_paired_last_error(void) { return (int)cudaGetLastError(); }

/* The architectures these kernels are compiled for, as in "_86_89"
 * (tools/build_modules.py): their machine code runs on no other cards. */
#define MRLANG_WORD(x) #x
#define MRLANG_TEXT(x) MRLANG_WORD(x)
extern "C" const char* mrlang_cuda_paired_archs(void) { return MRLANG_TEXT(MRLANG_PAIRED_ARCHS); }

/* bartorch's octet kernels (ops/octet.cu) build their function with cuFFT.
 * PyTorch ships cuFFT under a soname that changes with its CUDA version, so
 * the five entry points are looked up at run time in whichever is present,
 * as runtime/cuda/fft.c does, instead of being linked. */
#include <cufft.h>
#include <dlfcn.h>
#include <stdint.h>

static void* cufft_entry(const char* name)
{
	static void* lib = nullptr;
	static const char* names[] = { "libcufft.so.12", "libcufft.so.11", "libcufft.so.10", "libcufft.so" };

	for (unsigned i = 0; (nullptr == lib) && (i < sizeof names / sizeof *names); i++)
		lib = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);

	return (nullptr == lib) ? nullptr : dlsym(lib, name);
}

extern "C" cufftResult cufftPlan3d(cufftHandle* plan, int nx, int ny, int nz, cufftType type)
{
	auto f = (cufftResult (*)(cufftHandle*, int, int, int, cufftType))cufft_entry("cufftPlan3d");
	return f ? f(plan, nx, ny, nz, type) : CUFFT_SETUP_FAILED;
}

extern "C" cufftResult cufftSetStream(cufftHandle plan, cudaStream_t stream)
{
	auto f = (cufftResult (*)(cufftHandle, cudaStream_t))cufft_entry("cufftSetStream");
	return f ? f(plan, stream) : CUFFT_SETUP_FAILED;
}

extern "C" cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* in, cufftComplex* out, int direction)
{
	auto f = (cufftResult (*)(cufftHandle, cufftComplex*, cufftComplex*, int))cufft_entry("cufftExecC2C");
	return f ? f(plan, in, out, direction) : CUFFT_EXEC_FAILED;
}

extern "C" cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex* in, cufftDoubleComplex* out, int direction)
{
	auto f = (cufftResult (*)(cufftHandle, cufftDoubleComplex*, cufftDoubleComplex*, int))cufft_entry("cufftExecZ2Z");
	return f ? f(plan, in, out, direction) : CUFFT_EXEC_FAILED;
}

extern "C" cufftResult cufftDestroy(cufftHandle plan)
{
	auto f = (cufftResult (*)(cufftHandle))cufft_entry("cufftDestroy");
	return f ? f(plan) : CUFFT_SETUP_FAILED;
}

/* The function made from the samples in double precision needs cuFINUFFT's
 * double-precision transform, which is in the NUFFT module and not in this
 * library: mrlang hands its entry over (mrlang_cuda_nufft_spread_double), and
 * until it does the octet's function is made from the eight sets
 * (bartorch_octet_create). */
typedef int (*spread_fn)(const int64_t*, int64_t, double*, double*, double*,
		cufftDoubleComplex*, double, double, cufftDoubleComplex*);

static spread_fn spread_double = nullptr;

extern "C" __attribute__((visibility("default"))) void mrlang_cuda_paired_set_spread(void* entry)
{
	spread_double = (spread_fn)entry;
}

extern "C" int bartorch_finufft_spread_double(const int64_t* modes, int64_t M, double* x, double* y, double* z,
		cufftDoubleComplex* c, double eps, double upsampling, cufftDoubleComplex* f)
{
	return (nullptr == spread_double) ? 1 : spread_double(modes, M, x, y, z, c, eps, upsampling, f);
}

/* The shortest length the octet kernels were compiled for that is at least
 * `need`, or 0: what ops/octet.cu's entry_for finds, for the planner. */
#include "octet_sizes.h"

extern "C" int64_t mrlang_cuda_octet_length(int64_t need)
{
	int64_t best = 0;
#define MRLANG_OCTET_LENGTH(n) if (((n) >= need) && ((0 == best) || ((n) < best))) best = (n);
	BARTORCH_OCTET_SIZES(MRLANG_OCTET_LENGTH)
#undef MRLANG_OCTET_LENGTH
	return best;
}
