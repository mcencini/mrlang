# Against BART on the CPU

First comparison, 2026-12-23. One case on one shared cloud machine: read the times as
good to about 30 %.

3-D radial, 64 x 64 x 64, 8 coils, 200 frames of 16 spokes, a real basis of rank 4, conjugate
gradients with an l2 penalty (0.01 of the largest eigenvalue), 30 iterations, 4 threads of a
Xeon at 2.1 GHz with AVX-512. BART 1.0.00 (commit 6d1a605 of pulserver/bart, which adds portability
fixes), GCC 13, `-O3 -march=native`, OpenBLAS, FFTW with threads. The samples come from
FINUFFT in double precision, the reference solution from a double-precision solver that
is neither's (`src/tests/bench_against_bart.py`).

| | total s | set-up s | iteration s | peak MiB | error against the exact 30th iterate |
| --- | --- | --- | --- | --- | --- |
| mrlang | 10.5 | 2.0 | 0.28 | 779 | 6e-5 |
| mrlang before 975ddeb | 26.1 | 2.3 | 0.79 | 737 | 6e-5 |
| BART, defaults | 51.5 to 63 | 40 | 0.39 to 0.70 | 2460 | 3.3e-4 |
| BART, `-U` (low memory) | 57.5 | 31 | 0.88 | 703 | 3.3e-4 |

- mrlang is about 5 times faster on the whole, mostly because its Toeplitz function takes
  2 s and BART's 30 to 40.
- Per iteration it is 1.4 to 2.5 times faster. That comes from the compiler's generated
  kernels, which this comparison made the default for a subspace (975ddeb). Without them BART's
  iterations were the faster ones.
- `BART -U` needs the least memory. About 270 MiB of mrlang's peak are Python and PyTorch.
- mrlang ran with `tolerance=1e-5, upsampling=2`. With its default, 1e-3, the error is 8e-3,
  25 times BART's. All of it comes from the right-hand side `A.H(y)`; the Toeplitz
  function is accurate whatever the tolerance. The finer setting costs about 0.1 s, once.
- BART's `compress-psf` and `upper-triag-psf` made its iterations slower here (2 to 3 s).
- The error against the true object is 0.37 for both: that of the undersampled problem
  after this penalty.

Not covered: other sizes and thread counts, wavelet or low-rank penalties, a card.
