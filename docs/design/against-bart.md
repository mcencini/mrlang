# Against BART and bartorch

2026-12-23, one shared cloud machine: read the times as good to about 30 %.

3-D radial, 8 coils, 200 frames, a real basis of rank 4, conjugate gradients with an l2
penalty (0.01 of the largest eigenvalue), 30 iterations, 4 threads of a Xeon at 2.1 GHz with
AVX-512. BART 1.0.00 (commit 6d1a605 of pulserver/bart, which adds portability fixes),
GCC 13, `-O3 -march=native`, OpenBLAS, FFTW with threads. bartorch 0.0.63 from its wheel.
The samples come from FINUFFT in double precision, the reference iterate from a solver that
is none of the three (`src/tests/bench_against_bart.py`; double precision at 64^3, transforms
in single precision at 128^3). Peak: the whole process, about 270 MiB of it Python and PyTorch.

64 x 64 x 64, 16 spokes a frame:

| | total s | set-up s | iteration s | peak MiB | error against the exact 30th iterate |
| --- | --- | --- | --- | --- | --- |
| mrlang, defaults | 9.1 | 1.7 | 0.25 | 538 | 8.3e-3 |
| mrlang, `A^H y` at 1e-5 / 2 | 9.4 | 1.8 | 0.25 | 535 | 7e-5 |
| mrlang, the same with `low_memory` | 9.5 | 1.7 | 0.26 | 499 | 8e-4 |
| BART, defaults | 51 to 66 | 40 to 44 | 0.39 to 0.72 | 2460 | 3.3e-4 |
| BART, `-U` (low memory) | 57 to 63 | 31 to 45 | 0.62 to 0.88 | 702 | 3.3e-4 |
| bartorch, defaults | 91 | 6.8 | 2.8 | 458 | 8.3e-3 |

128 x 128 x 128, 32 spokes a frame, one run each:

| | total s | set-up s | iteration s | peak MiB | error |
| --- | --- | --- | --- | --- | --- |
| mrlang, defaults | 94 | 9.5 | 2.8 | 1580 | 7.8e-3 |
| mrlang, `A^H y` at 1e-5 / 2 | 96 | 12 | 2.8 | 1600 | 6e-5 |
| mrlang, the same with `low_memory` | 95 | 11 | 2.8 | 1300 | 7e-4 |
| BART, `-U` | 440 | 232 | 6.9 | 5040 | 1.1e-4 |
| bartorch, defaults | 821 | 40 | 26 | 1370 | 7.8e-3 |

- BART's default mode was left out at 128^3: from 64^3 it would need about 20 GB, and the
  machine has 16.
- bartorch's iterations are slow here with any coil batch, thread setting or compression of
  its function. The cause was not found; its normal operator was tuned on cards.
- BART's `compress-psf` and `upper-triag-psf` made its iterations slower (2 to 3 s at 64^3).

## What the accuracy of the transforms costs

Tolerance / upsampling of one of the two varies, the other is at 1e-6 / 2. 128^3, seconds:

| | Toeplitz function | image error | `A^H y` | image error |
| --- | --- | --- | --- | --- |
| 1e-3 / 1.25 | 9.2 | 6e-5 | 2.1 | 7.7e-3 |
| 3e-4 / 1.25 | 10.0 | 1.1e-4 | 2.4 | 3.0e-3 |
| 1e-4 / 1.25 | 12.0 | 1.0e-4 | 2.3 | 3.0e-3 |
| 1e-5 / 1.25 | 12.3 | 1.2e-4 | 2.6 | 8.0e-3 |
| 1e-5 / 2 | 15.8 | 2e-5 | 4.1 | 5e-5 |
| 1e-6 / 2 | 17.2 | 2e-5 | 4.5 | 2e-5 |

- The function's tolerance hardly matters, also with a penalty 1000 times weaker. It stays at
  1e-3 / 1.25 whatever `A^H y` is made with (3cc0e35).
- The error at the defaults comes from `A^H y`, and bartorch at its defaults has the same.
- An upsampling of 1.25 cannot reach below about 1e-4 in single precision: asking for more
  makes it worse. Finer tolerances need 2.
- The error grows with undersampling: 0.8 % above, 2 % for 0.4 M samples at 64^3
  (`src/tests/bench_tolerance.py`).

## On a card: `A^H y` at the size of a real reconstruction

A40, `src/tests/bench_tolerance.py cuda case=delics bartorch=1`: the size of the Deli-CS experiment
of mri2qmap-bartorch (256^3, 6 virtual coils, rank 4, 500 frames of 6 spirals of 1678 samples, on
synthetic spirals), its 34 conjugate gradient steps with their penalties, the denoiser left
out. Memory: what making and running the operator adds to the whole card, good to about 270 MiB.

| `A^H y` | s | added MiB | before the maps were fused | image error |
| --- | --- | --- | --- | --- |
| 1e-3 / 1.25 (default) | 0.51 | 1516 | 0.49 s, 2456 | 1.3e-3 |
| 3e-4 / 1.25 | 0.78 | 1516 | 0.76 s, 2204 | 2.8e-4 |
| 1e-4 / 2 | 1.10 | 2284 | 1.08 s, 3239 | 4.1e-5 |
| 1e-5 / 2 | 1.73 | 2284 | 1.71 s, 2972 | 4.0e-6 |
| bartorch 0.0.55, defaults | 0.47 | 2220 | | 1.3e-3 |

- The 34 steps take 15.2 s, and 17.2 s under an 8 GB budget; the finer `A^H y` adds 1.2 s once.
- Making the Toeplitz function and using it once takes 3.4 s at 1e-3 and 12.2 s at 1e-6.
- On radial data with 0.35 to 1.5 samples a voxel for 4 coefficients, 30 steps and a weak penalty, the default leaves an
  error of 12 %, bartorch the same (192^3, 96^3, 64^3). 1e-4 / 2 brings it to 0.24 %, for
  0.3 s more at 192^3. The default is that of bartorch; such data want the finer setting.

## On a card: the solve, gridded and Toeplitz

A40, `bench/gridded_normal.py`, mrlang at 161d093: 256^3, 6 coils held as k-space kernels of
24, rank 4, 34 conjugate gradient steps. Seconds, and the peak of the whole card in MiB.
"Gridded" has the samples moved onto the grid by iGROG first, on both sides.

| | mrlang | bartorch 0.0.55 |
| --- | --- | --- |
| gridded | 4.65 s, 6399 | 5.29 s, 6057 |
| gridded, 8 GB free | 4.66 s, 6132 | 5.30 s, 5790 |
| Toeplitz | 9.27 s, 11235 | 15.78 s, 7393 |
| Toeplitz, 8 GB free | 17.50 s, 6145 | 16.22 s, 7393 |

With 8 GB free the Toeplitz solve is still 8 % slower than bartorch's.
