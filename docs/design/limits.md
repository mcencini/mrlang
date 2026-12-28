# How close to the card's limits

What an A40 could do at best, next to what mrlang takes. `bench/limits.py` makes the
table from the planner's own counts (`runtime/common/counts.h`) and the timings on record.
The speeds of the card's memory and cache, and the CG and FISTA rows, were measured for it.

## What the columns mean

A card computes much faster than it reads its memory. In all these cases the arithmetic
alone would take about half of the least time or less, so the limit is the bytes that have to be moved.

- **Least**: maps, function and image are read once, the answer is written once. The card's
  fast memory (its cache, 6 MiB) holds one plane of 256 x 256 but not a volume. So a 3-D
  transform has to put its half-done data into the slow memory and fetch them again: once on
  the way to k-space, once on the way back. That makes three trips over the data. Where
  only the plane is transformed (Cartesian lines, the readout fully sampled), one trip is enough.
  What then stays in the cache is counted at the cache's speed.
- **Passes at full speed**: the bytes our kernels move today, at the memory's full speed.
  The generated ones make a trip an axis: five for a volume (z, y, x there and back, y, z).
  cuFFT with callbacks (iGROG) makes a few more. Slices that stay in the cache make one.
- **Took**: measured.

So *took / passes* says how good the kernels are, and *passes / least* what fewer trips could bring.

| A40 | least, ms | passes at full speed, ms | took, ms | took / least | took / passes | MiB, a call + kept | least, MiB |
|---|---|---|---|---|---|---|---|
| `A.N`, Cartesian, random points, 256^3, 8 coils | 14.3 | 24.3 | 27.0 | 1.9 | 1.11 | 128 + 0 * | 256 |
| `A.N`, radial, 256^3, 4 coils | 13.9 | 29.1 | 33.1 | 2.4 | 1.14 | 128 + 256 | 384 |
| `A.N`, radial, rank 4, 192^3, 4 coils | 23.2 | 54.1 | 66.1 | 2.8 | 1.22 | 216 + 1080 | 648 |
| `A.N`, iGROG, rank 4, 256^3, 6 coils as kernels of 24 | 33.5 | | 84.4 | 2.5 | | 525 + 453 | |
| `A.N`, EPI 32 x 432 x 496, 4 x 2, 12 coils | 1.8 | 3.9 | 3.9 | 2.1 | 1.01 | 52 + 4 | 52 |
| `A.N`, cine, 20 x 384^2, 8 coils | 0.15 | | 2.3 | 15 | | 22 + 12 | |
| `A.N`, wave, 64 x 256^2, 8 coils | 7.2 | | 22.2 | 3.1 | | 32 + 0 | |
| Ramps of an EPI, 32 x 432 x 496, 12 coils | 0.3 | | 3.2 | 9.7 | | 83 + 10 | |
| CG iteration, Cartesian lines, 256^3, 8 coils | 5.6 | 5.8 | 15.2 | 2.7 | 2.6 | 320 + 128 | 128 |
| CG iteration, stack of stars, rank 4, 128 x 256^2, 6 coils | 10.1 | 30.3 | 54.7 | 5.4 | 1.80 | 344 + 266 | 256 |
| FISTA iteration, wavelets in the plane, Cartesian lines, 256^3, 8 coils | 4.6 | 4.9 | 17.2 | 3.7 | 3.5 | 402 + 128 | 128 |
| ADMM iteration, total variation, 10 CG steps, 192^3, 8 coils | 24.5 | 25.4 | 51.6 | 2.1 | 2.0 | 298 + 54 | 297 |
| CG iteration, EPI 32 x 432 x 496, 4 x 2, 12 coils | 2.4 | 4.5 | 5.8 | 2.4 | 1.30 | 314 + 108 | |
| FISTA iteration, low rank, Cartesian lines, rank 4, 192^3, 8 coils as kernels of 24 | 7.1 | 29.5 | 35.3 | 5.0 | 1.20 | 656 + 282 | 432 |
| CG iteration, radial, rank 4, 192^3, 6 coils as kernels, in a budget of 1 GiB | 35.1 | 83.6 | 169.7 | 4.8 | 2.03 | 594 + 279 | |
| *Older times:* `A.N`, radial, 192^3, 4 coils | 5.9 | 12.3 | 16.0 | 2.7 | 1.30 | 502 | 162 |
| Wavelet FISTA step without an encoding, 4 x 256^3 | 3.9 | | 16.0 | 4.1 | | 1604 | 1024 |
| Low-rank step, one grid of 8^3, 4 x 256^3 | 1.9 | | 5.1 | 2.6 | | 0 | 0 |
| Low-rank step, all blocks of 8^3, 4 x 256^3 | 1.9 | | 21.7 | 11 | | 154 | 0 |
| ADMM iteration, low rank, 6 CG steps, iGROG, rank 4, 256^3, 6 coils as kernels (24 December) | 243 | 535 | 720 | 3.0 | 1.35 | 5776 on the card | |
| FISTA iteration, wavelets, radial, rank 4, 256^3, 4 coils | 59 | 132 | not timed | | | | |
| `A.N`, 3 shots with a pose each, regular lines, 32 x 432 x 496, 12 coils (by hand) | 6.2 | | 24.0 | 3.8 | | 131 | |
| The same, lines at random (by hand) | 6.2 | | 53 | 8.5 | | 157 | |
| Lines to images, 4 x 240 x 240 excited together, every third line, 12 coils (by hand) | 0.05 | | 0.18 | 3.9 | | 376 on the card | |
| `J^H A^H A J` of a T1 fit, 40 images, 8 coils, 192^3 (by hand) | 161 | 570 | 1130 | 7.0 | 1.98 | 922 | |
| The same through 7 transforms a coil (by hand) | 28 | 100 | 434 | 15 | 4.35 | 908 | |
| Its Newton step, 5 products and the right-hand side (by hand) | 965 | 3420 | 6800 | 7.0 | 1.99 | 922 | |

The upper part has the times of the eleventh round (`bench/rounds/12a0943.jsonl`); `ROUND` in the
script names it. Memory is beside the user's data, what a call takes and what the operator keeps. (*) By the
memory of the process the kernels hold another 128 MiB there, which PyTorch does not know of.
Against the table of 2025-12-25 CG on Cartesian lines went from 25.1 to 15.2 ms, FISTA from 31.3 to 17.2
and ADMM from 109 to 51.6: their planes stay in the cache now. The passes of these three leave out that the
volume is turned so that its readout comes first, which is most of what they take beyond that.

Four cases can only be estimated:

- **Wavelets off the grid**, 256^3, rank 4: the product took 66.1 ms at 192^3, which is 157 at 256^3 by the
  number of voxels, and the wavelet's step 16. So about 170 ms, 2.9 times the least, all of it the trips of the radial product.
- **NLINV in 3-D** was never timed by itself on the card (images of 2-D slices took 0.3 s). It works on a grid of
  24^3 whatever the image is, and all its coils fit the cache nearly whole. A simulated head of 64^3 with 8 coils took about
  150 products, 1.4 s on four cores. The gap may be large, as such small launches never fill a card, but it is a second
  or less of a reconstruction that takes many.

- **The Bloch fit**, 192^3, six Newton steps with `mr.Voxelwise`: 160 s, 5067 MiB. At 1.3 s a
  product that is about 120 products, so at least some 25 s. The number of products was not
  recorded; the simulation itself is left out (under 0.1 s a step, by a rough count of its arithmetic).
- **A training step with DRUNet**, 32 x 432 x 496, rank 4: 38.8 s, 4340 MiB. Here arithmetic is the
  limit. Convolutions were 78 % of an earlier step of 45.2 s. The tensor cores reach 108 x 10^12
  operations a second in large matrix products, not the data sheet's 150. At 256^3 the
  convolutions take 57 s of a step of 75, at least 48 at that speed: 1.2 times the least
  (`bench/convolutions.py`, `networks.md`). For this size that makes the least about 25 s.

## What it assumes

- **Memory at 553 GB/s**, the planner's probe on this card: `torch.add` on 256 MiB, two reads and
  a write. `bench/card_speed.py` measured 591 reading, 525 copying and 545 adding (768 MiB), so that
  is right; the data sheet's 696 are not reached. No kernel in the table beats 553 by its
  count; the best (EPI) comes to 90 % of it.
- **The cache at 3200 GB/s**, copying 3 to 6 MiB (the same script; 2100 reading). That is six times
  the memory. At 12 MiB nearly all of it is gone (760 to 850).
- **All 6 MiB of the cache.** In trials half-done planes stayed there only up to 2 or 2.5 MiB. One coil of
  the stack of stars has 4 MiB with its four coefficients, so its least (12.6 ms) is a true lower
  limit, but no kernel is known that comes near.
- **Transforms at 20 x 10^12 operations a second**, as measured in registers at length 256
  (`bench/transform_alone`, 6489494a; 16 at 512). In shared memory ours do half of that. Blocks that meet
  at a counter in the cache wait 0.8 to 1.05 us each time, which the least leaves out.
- **The transform's trips**: with M numbers in the cache, one trip reaches M numbers, two reach
  M^2 (Hong and Kung 1981; Aggarwal and Vitter 1988). M is 786 000 here, a volume has 16.8 million.
- **Same numbers.** `complex64` images and full maps. Halves or coils as k-space kernels move the
  limit itself: 8 maps of 256^3 are 1024 MiB, their kernels of 24 under 1 MiB, and in the
  CG row the maps are a third of the least time.
- **Same iterations.** The table is a limit for an iteration, not for a solve. The preconditioner
  took a radial solve (192^3, 6 coils, 3 coefficients, 30 iterations) from 31.5 s / 1054 MiB to
  10.9 s / 1284 MiB and changed no row here.
- Which kernel ran in the CG, FISTA and ADMM rows was not recorded; the formula's choice is
  assumed (cuFFT with callbacks). It predicts 25.7 ms for the product inside the CG iteration.
- The all-blocks low-rank row is the loosest: it takes for granted that the sums over blocks fit the cache.

## Where to push

1. **Cartesian lines: 2 to 4 times**, 5 to 6 before. A plane of each coil stays in the cache now
   (`planes-in-cache.md`), and its maps are read once: 256 slices of 256^2 with 8 coils take 9.5 ms, where
   passes take 19.2. With the readout last in memory the same product takes 16.5, as maps and image
   are turned on the way. That is what is left. Cine
   takes 0.78 ms and not 2.3 with the transform along the readout, which cancels, left out (pull
   request 145, after the round in the table).
2. **Stacks with a matrix across coefficients: 5 times.** Their planes, zero-filled and four at a time, are
   too large for the card to hold enough blocks, so they still go by passes, at 55 % of the
   memory's speed.
3. **Volumes, radial and iGROG: 2 to 3 times**, nearly all of it trips. The kernels reach 77 to 87 % of
   the memory's speed, so tuning them further brings a quarter at most. Taking y and x in
   one trip through the cache (three trips in all) would bring about twice the speed.
4. **Fits with few samples an image: 7 times, or 40.** A product of the T1 fit moves 140 bytes a voxel
   for each image and coil: 54 between maps and images, 86 in the gridding. But it need not transform
   40 images. `exp(-t R)` and `t exp(-t R)` at all 40 times follow from their values at 7 of them, for
   every `R` from 0 up, within 1e-3, which the gridding is off by too, and at 8 within 3e-4. Each image
   at those times is transformed, and every sample adds up what they give it:
   `mr.LookLocker(interpolate=3e-4)`. That is the same fit to that accuracy, not a subspace that the
   user chose. 236 of the 434 ms a product now takes (7 images) are samples, spread and read one grid after
   the other. A visit that takes all values of a sample at once is what is left to count.

   | whole T1 fit, 192^3, A40 | s | MiB added | T1 of 0.4, 0.9 and 1.6 s against all images, medians |
   |---|---|---|---|
   | 40 images | 18.9 | 3366 | |
   | 8, 3e-4 | 7.8 | 3504 | +0.36, +0.29, -0.15 % |
   | 8, 3e-4, in a budget of 8 GB | 7.9 | 3504 | +0.39, +0.29, -0.14 % |
   | 8, 3e-4, by gridding on every grid | 17.7 | 3504 | +0.03, -0.02, -0.06 % |
   | 40 images, more iterations | 38.8 | 3366 | |
   | 8, 3e-4, as many iterations | 15.1 | 3504 | +0.03, -0.01, +0.55 % |

   The fit begins on 48^3 and 96^3, where a convolution is taken, as its functions are small there; at 192^3
   they would hold 4 GB. The differences come from that convolution's rounding, not from the interpolation.

5. **Cartesian lines with a basis (T2 shuffling): 5 times.** The planes that stay in the cache (1.) are for one
   image only. With four coefficients every coil's volumes still go to the slow memory and back twice (`columned` in
   `columns.cuh`): 544 bytes for each voxel and coefficient, where image and answer are 16. A plane of one coil
   with its four coefficients has 1.1 MiB at 192^2, so two of them would fit.
6. **A pose for every shot: 4 times, 8 with lines at random.** Its turns, its coils and its transforms are launches of
   their own. The least here has them share five trips a shot.
7. **Series of slices excited together**: 0.18 ms a frame for 0.05, but a frame's lines (1.5 MiB) take as long to reach the
   card, about 0.1 ms, and longer from a disk.
8. **All-block low rank: 11 times on paper**, 21.7 ms beside an encoding of 100 and more. It was
   37.8 with the sums over blocks in passes of their own (`solvers.md`). The matrices are eight
   times the image and go to the card's memory and back once more, so the limit is not within reach.

## Where to stop

- **Regular EPI**: 4.3 ms, at 90 % of what its three passes allow, 56 MiB of at least 52.
- **One-grid low rank** (5 ms) and **wavelets** (16 ms for four volumes): small beside any encoding.
- **Convolutions of large networks**: NVIDIA's, within 1.2 times of the least.
- **Tuning kernels of volumes by blocks and registers**: a quarter at most is left.

- A transform in three trips for volumes with a basis, counted twice. It needs coefficients
  innermost and one column in shared memory, 99 KiB at most. At rank 4 192^3 just fits; at
  256^3 the two widths may be 12 each, and their product has to reach 256.
- The signal model joined with the image's passes. Its derivative is in the encoding's kernels
  already (`model-kernels.md`), and `J^H E^H E J` takes about 12 % more than `E^H E` for 8
  echoes. A threshold in FISTA's last store would save about 3 % at 256^3.

## Before asking for time on the A40

Two checks find most slow kernels on any processor.

`bench/traffic.py` counts the bytes a voxel that a product moves through the slow memory. It
asks the planner for the calls and the coils in each, as on an A40, and runs the generated
kernel on this processor with every load and store counted. In 7 minutes for 9 products
(`python bench/traffic.py epi` runs one):

| bytes a voxel | slow memory | cache | least | ms at full speed | measured, ms |
|---|---|---|---|---|---|
| random points, 256^3, 8 coils | 872 | 80 | 404 | 26.9 | 32.6 (callbacks) |
| radial, 256^3, 4 coils | 1000 | 160 | 352 | 31.2 | 33.4 |
| radial, rank 4, 192^3, 4 coils | 1096 | 160 | 328 | 57.5 | 67.6 |
| EPI 32 x 432 x 496, 12 coils | 304 | 103 | 113 | 4.0 | 4.26 |
| Cartesian lines, 256^3, 8 coils, planes in the cache | 144 | 289 | 80 | 5.9 | 9.5 |
| the same, 192^3 | 136 | 289 | 80 | 2.4 | 4.1 |
| both before the maps were kept | 200 | 296 | 80 | 7.6, 3.2 | 10.9, 4.4 |

With planes in the cache, every reading of an image or map counts as slow, though some may still be in the cache.

`--passes` shows each launch, `--check` fails where a product moves more than
`bench/traffic.jsonl` has, or where one call with all coils would move less than the calls that
were planned. The second was a real fault: 8 calls of one coil for Cartesian lines.

`tools/machine_code.py` compiles units for the A40 (nvcc, no card) and counts what became of
them: loads through the stack or of an unknown memory, up to 8 times slower, and arithmetic that
the compiler deleted (`--against REF`). It compiles out of the text that
is shipped for every card (compute_60): with one instruction that this text does not know, the
driver refuses the whole file. Units come from `bench/traffic.py --units DIR`:

    PYTHONPATH=src python bench/traffic.py radial --units units --check
    PYTHONPATH=src NVCC=nvcc python tools/machine_code.py units/*.cu --against main

Neither sees time. Cache lines of which only a part is used, waiting for the memory once a term
in place of once for many, and too few threads for want of registers cost time at equal bytes;
two ramp kernels were ranked wrongly by their bytes alone. So a count that is too high rules a kernel out, and
one that is right only makes it worth a run.

## A few planes at a time with today's kernels

A40, ca4b9fe0, 8 coils, `bench/solves.py`, ms an iteration and MiB beside the data:

| places at a time | CG, 256^3 | FISTA, wavelets in the plane, 256^3 | CG, 192^3 |
|---|---|---|---|
| all | 35.5, 528 | 38.7, 412 | 15.3, 222 |
| by the rule | **30.5, 320** | **31.3, 322** | **13.9, 217** |
| 16 | 32.9, 224 | 33.4, 225 | |
| 8 | 33.4, 176 | 33.8, 176 | |
| 4 | 40.7, 152 | 41.4, 152 | 17.1, 67 |
| 2 | 39.9, 140 | 43.4, 140 | |

Few planes alone do not bring the gain. Two planes with all 8 coils are 8 MiB, more than the cache
holds, and every part starts all kernels again: at some 6 to 9 us a launch, the 128 parts lose
several ms. So the coils have to follow each other within one launch, and a launch has
to hold many planes, each kept in the cache by the few blocks that work on it. Eight places cost
8 to 10 % more time than the rule and 45 % less memory.

CG ran 5 iterations: this problem is solved after about 10, and a whole solve then ends by itself,
which makes the time an iteration of a longer run too small.
