/* The cuFFT in the process, looked up where PyTorch has loaded it
 * (runtime/cuda/fft.c), with the entry point that links callbacks into a plan
 * (`cufftXtSetJITCallback`; bartorch's `set_jit_callback`,
 * src/csrc/ops/fft_callbacks.cu). */
#pragma once

#include <cuda_runtime.h>

#include <dlfcn.h>
#include <stddef.h>

namespace mrlang_cufft {

enum { LOAD_COMPLEX = 0x0, STORE_COMPLEX = 0x4, C2C = 0x29 };

struct Library {

	int (*create)(int*);
	int (*destroy)(int);
	int (*own_area)(int, int);
	int (*set_area)(int, void*);
	int (*set_stream)(int, cudaStream_t);
	int (*make)(int, int, int*, int*, int, int, int*, int, int, int, int, size_t*);
	int (*exec)(int, void*, void*, int);
	int (*set_jit)(int, const char*, const void*, size_t, int, void**);
	bool ready;
};

template <class F>
bool found(void* lib, const char* name, F& f)
{
	f = (F)dlsym(lib, name);
	return nullptr != f;
}

inline Library opened(void)
{
	Library l = {};
	/* cuFFT 11 (CUDA 12) has this entry point under a versioned name, and
	 * an older one under the plain name; cuFFT 12 (CUDA 13) has it plain. */
	const char* names[2][2] = { { "libcufft.so.12", "cufftXtSetJITCallback" },
				    { "libcufft.so.11", "__cufftXtSetJITCallback_12_7" } };

	/* The one in the process before any other. */
	for (int mode : { RTLD_NOW | RTLD_NOLOAD, (int)RTLD_NOW })
		for (auto& [file, jit] : names) {

			void* lib = l.ready ? nullptr : dlopen(file, mode);

			if (nullptr != lib)
				l.ready = found(lib, "cufftCreate", l.create) && found(lib, "cufftDestroy", l.destroy)
					&& found(lib, "cufftSetAutoAllocation", l.own_area) && found(lib, "cufftSetWorkArea", l.set_area)
					&& found(lib, "cufftSetStream", l.set_stream) && found(lib, "cufftMakePlanMany", l.make)
					&& found(lib, "cufftExecC2C", l.exec) && found(lib, jit, l.set_jit);
		}

	return l;
}

inline const Library& cufft(void)
{
	static const Library l = opened();
	return l;
}

} // namespace mrlang_cufft
