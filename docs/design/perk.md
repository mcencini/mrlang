# Maps by regression with kernels (PERK)

`tools.PERK(signals, values)` learns from simulated signals what T1, T2 and other
parameters they stand for, and `train(images)` gives them for every voxel, with its
density. It is the regression of Nataraj et al. (IEEE Trans Med Imaging 37:2103, 2018) with
random features. Code: `runtime/perk.h`, `runtime/cpu/perk.cpp`, `runtime/cuda/perk.cu`,
`src/mrlang/_perk.py`. Tests: `src/tests/test_perk.py`, which also runs the card's kernels
on the host.

## What is computed

    y = centre + sum over features f of  weight_f cos(2 pi (turns_f . z + shift_f))

`turns` are normal numbers over the width of the kernel, `shift` uniform ones, `weight` and
`centre` the ridge regression of the values on the features. That is BlochSim's estimator
(`src/blochsim/estimators/_perk.py`): its features, its default width and its ridge, with
all sums of the training in double precision.

An input that is the same in all training signals gets no turns. Its spread would be the
rounding of the training, and a kernel as narrow as that would answer to the rounding of
the images.

## Density and phase are taken out first

BlochSim can divide a signal by its length, and then learns the reciprocal of the length
that a signal has with a density of one, which gives the density back (`normalize=True`).
Here that is always done, and the phase `p` of the signal's product with the training's
main signal `m` is taken out as well, for the training as for the images:

    p = <m, s> / |<m, s>|,   x = conj(p) s / |s|

The regression then sees the same signal whatever the coil maps, the receive phase and the
scale of a reconstruction were, and nothing has to be learned about them. With `q` the
reciprocal that is learned, the voxel's density is `n p q`.

Complex images may have a training with real signals: only the real part of `x` is used.

Both steps are part of the kernel, forth and back. The adjoint uses

    dx = u - x Re<x, u> - i x Im<m, u> / Re<m, x>,   u = conj(p) ds / n

so that maps can stand in a loss or in a network, and only the image is kept for it.

## Memory

- The features of an image never exist, in chunks neither: a block of voxels goes through
  the features one after another, and each is added to the outputs at once.
- A run holds what it returns, and on a processor some KiB a thread. The gradient makes the
  features again instead of keeping them.
- The image is read as `(outer, K, inner)`, so no axis has to be moved.
- The training holds the features of 4096 signals and two matrices of features by features.

## Processor

Four registers of voxels at a time, the inputs held one after another. The cosine is a
series on a quarter turn, after the whole turns are taken off; angles are in turns, so
that taking them off is exact.

16,777,216 voxels (256³), complex images, 1000 features, T1, T2 and density, four threads
with AVX-512, measured with `src/tests/bench_perk.py`. Memory is beside the image, results
included. PyTorch computes the same sums as products of matrices for 16,384 voxels at a
time.

| | real signals, K 5 | complex signals, K 5 |
|---|---|---|
| maps | 1.85 s, 256 MiB | 2.35 s, 256 MiB |
| gradient for the images | 4.4 s, 640 MiB (its result) | 4.6 s, 640 MiB |
| `mr.Dictionary`, 40,000 atoms | 3.6 s, 320 MiB | 4.3 s, 320 MiB |
| PyTorch | 51 s | 47 s |

PyTorch had a sixteenth of the volume; its time is multiplied, and it held about 195 MiB
beside its results. The largest difference between both results is 6e-5. Training on 40,000
signals took 0.7 s, and 4 s with 3000 features.

The dictionary has the training's signals as its atoms. With noise of 1 % of a signal's
length in every real number, the median errors of T1 and T2 are

| K, features | regression | dictionary |
|---|---|---|
| 5 real, 1000 | 2.2 %, 3.5 % | 2.0 %, 3.2 % |
| 5 complex, 1000 | 2.7 %, 3.0 % | 2.0 %, 2.4 % |
| 5 complex, 3000 | 2.6 %, 2.9 % | the same |
| 10 complex, 1000 | 2.9 %, 2.8 % | 1.8 %, 2.1 % |
| 10 complex, 3000 | 2.6 %, 2.6 % | the same |

So with two parameters a dictionary is the more exact, and more features close only part of
the distance. A regression's time does not grow with the number of parameters, while a
dictionary has more atoms by a factor for each.

## Card

BlochSim's kernel (`src/blochsim/_perk_kernels.hpp`): a block of 64 threads with two voxels
each has their inputs, already without length and phase, and 32 features (16 for the
gradient) in shared memory, and keeps angles and sums in registers. Up to 32 inputs are
made once a voxel; more are made again for each block of features. No kernel has a stack
frame. BlochSim's split of a small launch among more blocks is left out.

A40, the same volumes and memory as above:

| | maps | gradient | dictionary | PyTorch |
|---|---|---|---|---|
| K 5 real, 1000 features | 0.086 s, 256 MiB | 0.20 s, 640 MiB | 0.26 s, 321 MiB | 1.06 s |
| K 5 complex, 1000 | 0.100 s, 256 MiB | 0.22 s, 640 MiB | 1.57 s, 322 MiB | 1.05 s |
| K 10 complex, 1000 | 0.133 s, 256 MiB | 0.26 s, 1280 MiB | 2.89 s, 324 MiB | 1.07 s |
| K 5 real, 300 | 0.028 s, 256 MiB | 0.07 s, 640 MiB | 0.26 s, 321 MiB | 0.37 s |

The errors of T1 and T2 are those of the processor.
