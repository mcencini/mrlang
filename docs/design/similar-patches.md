# Low rank among similar patches

A small patch of an image has many others like it: along the cortex, in white matter, in a
vessel wall. Put side by side, with all contrasts of a scan, they are nearly a low-rank
array, and what is not is mostly noise and aliasing. PROST and HD-PROST (Bustin et al.,
Magn Reson Med 81:102 and 81:3705, 2019) use that as the prior of a reconstruction. The
contrasts may as well be the shots of a diffusion scan, each with its own phase, or the
coefficients of a subspace.

```python
prior = mr.priors.SimilarPatches((-3, -2, -1), weight, block=5, similar=20, search=7)
x = mr.admm(A.N, A.H(y), prior)

# Compared once, in another image; the step is then the same function every time.
prior = mr.priors.SimilarPatches((-3, -2, -1), weight, like=first_look)
```

`LocallyLowRank` takes each block by itself. It lowers the rank of `contrasts x voxels`,
which leaves the noise of the contrast that stays. Here the patches of a group are lowered
against each other too, so a voxel is averaged over what looks the same elsewhere.

## What is computed

References stand every `step` voxels along each axis. For each one (`runtime/similar.h`):

1. The `similar` patches that are nearest to it, by the sum of squared differences over all
   contrasts, among those at most `search` voxels away. Of equally near ones the
   less displaced come first.
2. Their array of K patches by L contrasts by V voxels is shrunk as a K x LV matrix, and the
   result as an L x KV matrix.
3. Every patch goes back to where it came from. A voxel is the mean of all it gets.

Both shrinkages are those of `runtime/low_rank.h`: only the K x K or L x L matrix of
products is ever formed. The thresholds are `weight * (sqrt(m) + sqrt(n))` for an m x n
matrix, so `weight` stands for the noise of a voxel that is to go, for any size of patches.

**Not as in the paper:** singular values are lowered, not cut off, since that is the step of
a convex function while the patches keep their places. And the array is not unfolded along
the voxels of a patch, whose matrix would be 125 x 125 for blocks of 5.

## Memory

The references of a plane read and write only `2 search + block` planes of the image. Those
are kept beside it, and the image's own planes take the sums. With the default sizes
that is 19 planes, whatever the length of the volume: 7 % of the image at 256 planes. On a
card the places of the patches are found before, 2 bytes a patch: 25 MiB for 256^3 and 20
patches.

## The search

Two patches that overlap share most of their differences. So the squared differences for one
displacement are formed once per voxel of a plane, and summed along each axis of a patch,
as Darbon et al. did for non-local means (ISBI 2008). On the processor, displacements that
differ along the readout only are done together: they read the same rows, which then stay in
the fastest cache (three times faster with ends of rows done by whole registers). On a card
a thread block takes up to 8 x 8 references together, a thread for each voxel they cover.

It is two thirds of a step, and in proportion to the contrasts. With `like` it is done once
for a solve, in one image or a few.

## Gradients

`prox` can be differentiated by the image and by the weight, where every patch keeps its
place. The derivative of a shrinkage is `derivative` in `runtime/low_rank.h`. The adjoint of
the step divides by the number of patches first and goes through the two shrinkages in
reverse order. For it the image, the places and that number per voxel are kept.

## Limits

- Up to 48 similar patches and 48 contrasts. On a card both must fit into shared memory
  with some voxels of the patches: 40 and 5, or 32 and 32, do. A derivative takes more:
  24 and 24, or 32 and 5.
- One to three axes in space; others are independent images.
- Solvers call the step through Python, as they do a network's. It runs no slower for it,
  since a step takes seconds, but it is not merged with the encoding.
- Diffusion scans with more than 48 images need the directions split up.

## Checks

`src/tests/test_similar.py`, on the processor and with the card's kernels on the host:

- The step equals the same written plainly in double precision, group after group, within
  1e-6: 2-D and 3-D, one contrast, one patch, more contrasts than voxels, a patch as wide as
  the image.
- Gradients by the image and the weight equal PyTorch's through that code, within 2e-4.
- Six inversion times with a sixth of the lines each, 4 coils, noise, 15 iterations of ADMM.
  Distance from the truth, each prior at its best weight of those tried:

| | SENSE | overlapping low-rank blocks | similar patches |
| --- | --- | --- | --- |
| six contrasts, 64 x 64 | 0.215 | 0.153 | 0.113 |

A simulated diffusion scan, not part of the tests: 4 shots with a phase of their own, 6
directions, 16 coils, 96 x 96, a quarter of the lines a shot. Distance of the magnitudes
from the truth:

| | SENSE | overlapping low-rank blocks | similar patches |
| --- | --- | --- | --- |
| over the shots | 0.275 | 0.143 | 0.124 |
| over shots and directions | 0.275 | 0.108 | 0.104 |

With 6 coils neither helps there: a quarter of the lines of one shot says too little about
its phase (0.35 to 0.37, against 0.38).

## Cost

`src/tests/bench_similar.py`, 5 contrasts of 192^3 (270 MiB), 20 patches of 5^3, 4 threads of
a processor with AVX-512, with the memory beside the image:

| | time | memory |
| --- | --- | --- |
| a step | 26 s | 45 MiB |
| the first step with `like` | 13 s | 71 MiB |
| every other step with `like` | 9.9 s | places, 10 MiB |
| a step that keeps what its gradient needs | 27 s | 350 MiB, 270 of it the image |
| the gradient | 25 s | 341 MiB, 270 of it the result |

Overlapping low-rank blocks take 0.7 s for that image. So this prior is for a card, or for
few iterations. On the card its kernels assemble without a stack frame.

A40, five contrasts, memory beside the image, `src/tests/bench_similar.py`:

| | 192³ (270 MiB) | 256³ (640 MiB) |
|---|---|---|
| step, places searched | 5.64 s, 40 MiB | 15.0 s, 76 MiB |
| first step with `like` | 1.59 s, 64 MiB | 3.82 s, 152 MiB |
| later steps with `like` | 0.71 s, 29 MiB | 1.69 s, 52 MiB |
| gradient | 2.66 s, 324 MiB | 5.86 s, 736 MiB |

The search is 87 to 89 % of a full step, so it is what a faster kernel would have to change.
