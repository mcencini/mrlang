/* cuFFT's plans with a generated kernel's callbacks linked in
 * (callbacks.cuh).  After bartorch's src/csrc/ops/fft_callbacks.cu
 * (`set_jit_callback`, `bartorch_cb_grid_create`, `run_grid`).  cuFFT is
 * looked up in the process, where PyTorch has loaded it (runtime/cuda/fft.c). */
#include "callbacks.cuh"

#include <dlfcn.h>

#include <map>
#include <tuple>

namespace mrlang_lines {

namespace {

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

Library opened(void)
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

const Library& cufft(void)
{
	static const Library l = opened();
	return l;
}

/* By card, kernel, size and batch. */
typedef std::tuple<int, const void*, unsigned, unsigned, unsigned, unsigned, bool> Key;

std::map<Key, Linked*> pairs;

#define MOST_PAIRS 24

void dropped(Linked* p)
{
	for (int plan : p->plan)
		if (0 <= plan)
			cufft().destroy(plan);

	cudaFree(p->info);
	delete p;
}

/* All of this card's pairs: rare, since a solve needs one or two. */
void drop_all(int device)
{
	cudaDeviceSynchronize();

	for (auto it = pairs.begin(); it != pairs.end();) {

		if (std::get<0>(it->first) != device) {

			++it;
			continue;
		}

		if (nullptr != it->second)
			dropped(it->second);

		it = pairs.erase(it);
	}
}

int last_error = 0;
thread_local int alone = 0;

} // namespace

int last_alone(void) { return alone; }

Linked* linked(const Image& image, size_t info, unsigned axes, const unsigned n[3], unsigned batch, bool woven)
{
	if (!cufft().ready)
		return nullptr;

	int device = 0;
	cudaGetDevice(&device);

	const Key key(device, image.data, n[0], n[1], n[2], batch, woven);
	auto known = pairs.find(key);

	if (pairs.end() != known)
		return known->second;

	if (MOST_PAIRS <= pairs.size())
		drop_all(device);

	Linked* p = new Linked{ { -1, -1 }, nullptr, 0, {}, {}, {} };
	int r = (cudaSuccess == cudaMalloc(&p->info, info)) ? 0 : 2;
	int sizes[3] = { (int)n[0], (int)n[1], (int)n[2] };
	const char* load[2] = { "mrlang_load_in", "mrlang_load_middle" };
	const char* store[2] = { "mrlang_store_middle", "mrlang_store_out" };

	for (int i = 0; (i < 2) && (0 == r); i++) {

		size_t work = 0;

		if (0 != (r = cufft().create(&p->plan[i]))) {

			p->plan[i] = -1;
			break;
		}

		r = cufft().set_jit(p->plan[i], load[i], image.data, image.size, LOAD_COMPLEX, &p->info);

		if (0 == r)
			r = cufft().set_jit(p->plan[i], store[i], image.data, image.size, STORE_COMPLEX, &p->info);

		if (0 == r)
			r = cufft().own_area(p->plan[i], 0);

		if (0 == r)
			r = cufft().make(p->plan[i], (int)axes, sizes, woven ? sizes : nullptr, woven ? (int)batch : 1,
				woven ? 1 : 0, woven ? sizes : nullptr, woven ? (int)batch : 1, woven ? 1 : 0, C2C,
				(int)batch, &work);

		if (work > p->work)
			p->work = work;
	}

	if (0 != r) {

		last_error = r;
		dropped(p);
		cudaGetLastError();
		p = nullptr;
	}

	/* What could not be linked is not tried again. */
	return pairs[key] = p;
}

bool transformed(Linked* pair, int which, cplx* volume, void* area, cudaStream_t s)
{
	const int plan = pair->plan[which];
	int r = 0;

	/* Only what is new: telling a plan costs as much as a small transform
	 * (A40: some 0.2 ms for every one of a normal's). */
	if (!pair->told[which] || (s != pair->on[which]))
		r = cufft().set_stream(plan, s);

	if ((0 == r) && (0 < pair->work) && (!pair->told[which] || (area != pair->area[which])))
		r = cufft().set_area(plan, area);

	pair->told[which] = (0 == r);
	pair->on[which] = s;
	pair->area[which] = area;

	/* In place: what goes in and out is read and written by callbacks, so
	 * the volume is only where the transform works. */
	if (0 == r)
		r = cufft().exec(plan, volume, volume, (0 == which) ? -1 : 1);

	if (0 != r)
		last_error = r;

	return 0 == r;
}

} // namespace mrlang_lines

/* Whether the cuFFT here links callbacks in. */
extern "C" int mrlang_callbacks_ready(void) { return mrlang_lines::cufft().ready ? 1 : 0; }

/* Whether the function of the kernels that run next is the same all along the
 * last axis, so that no transform along it is needed; with 2 the plan keeps the
 * image's own order, planes point beside point. */
extern "C" void mrlang_callbacks_last_alone(int yes) { mrlang_lines::alone = yes; }

/* cuFFT's last error, of a plan or a transform. */
extern "C" int mrlang_callbacks_error(void) { return mrlang_lines::last_error; }
