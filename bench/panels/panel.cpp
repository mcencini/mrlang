// Trial of the CPU panel schedule (Anderson, Tamir et al., Algorithm 1),
// for  sum_c conj(m_c) Z^H F^H K F Z m_c x : coils outermost, lines along z
// a row of columns at a time, then every z-plane on its own (y and x there,
// the function, back) in a buffer that fits the cache, then z back.
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>
typedef std::complex<float> cf;
typedef void (*fft_t)(void*, int64_t, const int64_t*, const int64_t*, int64_t, int64_t, double, int64_t);

extern "C" void panel_normal(const cf* x, const cf* maps, const float* K, cf* out,
                             int64_t C, int64_t n0, int64_t n1, int64_t n2,
                             int64_t P0, int64_t P1, int64_t P2, fft_t fft, int threads)
{
	const int64_t V = n0 * n1 * n2;
	const float scale = 1.f / (float)(P0 * P1 * P2);
	std::vector<cf> W((size_t)P0 * n1 * n2);
	std::memset((void*)out, 0, sizeof(cf) * V);

	#pragma omp parallel num_threads(threads)
	{
		std::vector<cf> lines((size_t)n2 * P0), plane((size_t)P1 * P2);
		const int64_t ls[2] = { n2, P0 }, lt[2] = { P0, 1 };
		const int64_t ps[2] = { P1, P2 }, pt[2] = { P2, 1 };

		for (int64_t c = 0; c < C; c++) {
			const cf* m = maps + c * V;

			#pragma omp for schedule(static)
			for (int64_t y = 0; y < n1; y++) {
				if (P0 > 1) {
					for (int64_t xx = 0; xx < n2; xx++) {
						cf* l = lines.data() + xx * P0;
						for (int64_t z = 0; z < n0; z++) {
							const int64_t g = (z * n1 + y) * n2 + xx;
							l[z] = m[g] * x[g];
						}
						for (int64_t z = n0; z < P0; z++)
							l[z] = 0;
					}
					fft(lines.data(), 2, ls, lt, 2, 1, 1.0, 1);
					for (int64_t z = 0; z < P0; z++)
						for (int64_t xx = 0; xx < n2; xx++)
							W[(z * n1 + y) * n2 + xx] = lines[xx * P0 + z];
				} else {
					for (int64_t xx = 0; xx < n2; xx++)
						W[y * n2 + xx] = m[y * n2 + xx] * x[y * n2 + xx];
				}
			}

			#pragma omp for schedule(static)
			for (int64_t z = 0; z < P0; z++) {
				cf* w = W.data() + z * n1 * n2;
				for (int64_t y = 0; y < n1; y++) {
					std::memcpy((void*)(plane.data() + y * P2), w + y * n2, sizeof(cf) * n2);
					std::memset((void*)(plane.data() + y * P2 + n2), 0, sizeof(cf) * (P2 - n2));
				}
				std::memset((void*)(plane.data() + n1 * P2), 0, sizeof(cf) * (P1 - n1) * P2);
				fft(plane.data(), 2, ps, pt, 3, 1, 1.0, 1);
				const float* k = K + z * P1 * P2;
				for (int64_t i = 0; i < P1 * P2; i++)
					plane[i] *= k[i];
				fft(plane.data(), 2, ps, pt, 3, 0, 1.0, 1);
				for (int64_t y = 0; y < n1; y++)
					std::memcpy((void*)(w + y * n2), plane.data() + y * P2, sizeof(cf) * n2);
			}

			#pragma omp for schedule(static)
			for (int64_t y = 0; y < n1; y++) {
				if (P0 > 1) {
					for (int64_t z = 0; z < P0; z++)
						for (int64_t xx = 0; xx < n2; xx++)
							lines[xx * P0 + z] = W[(z * n1 + y) * n2 + xx];
					fft(lines.data(), 2, ls, lt, 2, 0, 1.0, 1);
					for (int64_t xx = 0; xx < n2; xx++)
						for (int64_t z = 0; z < n0; z++) {
							const int64_t g = (z * n1 + y) * n2 + xx;
							out[g] += std::conj(m[g]) * lines[xx * P0 + z] * scale;
						}
				} else {
					for (int64_t xx = 0; xx < n2; xx++)
						out[y * n2 + xx] += std::conj(m[y * n2 + xx]) * W[y * n2 + xx] * scale;
				}
			}
		}
	}
}
