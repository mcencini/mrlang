# Maps by regression with kernels (PERK)

`tools.PERK(signals, values)` learns from simulated signals what T1, T2 and other
parameters they stand for, and `train(images)` gives them for every voxel, with its
density. It is the regression of Nataraj et al. (IEEE Trans Med Imaging 37:2103, 2018) with
random features. Code: `src/mrlang/_perk.py`. Tests: `src/tests/test_perk.py`, which also
runs the card's kernel on the host.

There is no kernel for it. `PERK._equation` is the mapping of one voxel written in PyTorch,
as a user writes a signal equation, and the runtime works it out with its gradient
([signal-equations.md](signal-equations.md)): what is taken out of a signal are single
steps, and the features the rows of a table. Until 2026-12-28 kernels written by hand did
this; the last section compares both.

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

Both steps are part of the equation, so that maps can stand in a loss or in a network,
and only the image is kept for it.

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

A40, the same volumes as above; seconds, by the kernels written by hand (BlochSim's,
`src/blochsim/_perk_kernels.hpp`), which are gone, and by the equation (22eadade), and MiB at the
peak of both:

| | maps, by hand | equation | gradient, by hand | equation |
|---|---|---|---|---|
| K 5 real, 1000 features | 0.087 | 0.054 | 0.202 | 0.149 |
| K 5 complex, 1000 | 0.100 | 0.067 | 0.221 | 0.186 |
| K 10 complex, 1000 | 0.132 | 0.106 | 0.263 | 0.274 |
| K 5 real, 300 | 0.028 | 0.020 | 0.071 | 0.059 |
| peak | 256 | 256 | 640, K 10 1280 | 640, K 10 1280 |

The dictionary took 0.26, 1.57, 2.89 and 0.26 s with 321 to 324 MiB, PyTorch 1.06, 1.05, 1.07 and
0.37 s. The errors of T1 and T2 are those of the processor.

## The equation against the kernels written by hand

Processor as above, 96 x 160 x 160 voxels, complex images, best of five runs (gradient: of
three); ms, MiB at the peak beyond the image, results included:

| | maps, by hand | maps, equation | gradient, by hand | gradient, equation |
|---|---|---|---|---|
| K 5 real, 1000 features | 273, 38 | 267, 38 | 509, 128 | 533, 94 |
| K 5 complex, 1000 | 389, 38 | 319, 38 | 663, 94 | 665, 94 |
| K 10 complex, 1000 | 466, 38 | 483, 38 | 1016, 188 | 1065, 188 |
| K 5 real, 300 | 94, 38 | 89, 38 | 179, 94 | 177, 94 |

Against double precision, over 25,600 of these voxels: maps 2.5e-7 to 8.3e-7 by the equation
and 5.5e-7 to 9.9e-7 by hand, gradients 1.2e-6 to 1.0e-5 and 1.6e-6 to 7.6e-6.
