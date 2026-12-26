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
  cuFFT with callbacks (the Cartesian, iGROG, CG, FISTA and ADMM rows) makes a few more.
- **Took**: measured.

So *took / passes* says how good the kernels are, and *passes / least* what fewer trips could bring.

| A40 | least, ms | passes at full speed, ms | took, ms | took / least | took / passes | peak, MiB | least, MiB |
|---|---|---|---|---|---|---|---|
| `A.N`, Cartesian, random points, 256^3, 8 coils | 14.3 | 28.2 | 32.6 | 2.3 | 1.16 | 2194 card | 1802 |
| `A.N`, radial, 256^3, 4 coils | 13.9 | 29.1 | 33.4 | 2.4 | 1.15 | 1182 | 384 |
| `A.N`, radial, 192^3, 4 coils | 5.9 | 12.3 | 16.0 | 2.7 | 1.30 | 502 | 162 |
| `A.N`, radial, rank 4, 192^3, 4 coils | 23.2 | 54.1 | 67.6 | 2.9 | 1.25 | 2936 card | 2490 |
| `A.N`, iGROG, rank 4, 256^3, 6 coils | 36.4 | 82.7 | 103.0 | 2.8 | 1.25 | 3560 card | 2886 |
| `A.N`, EPI 32 x 432 x 496, 4 x 2, 12 coils | 1.8 | 3.9 | 4.26 | 2.3 | 1.10 | 56 | 52 |
| CG iteration, Cartesian lines, 256^3, 8 coils | 6.1 | 20.9 | 25.1 | 4.1 | 1.20 | 320 | 128 |
| CG iteration, stack of stars, rank 4, 128 x 256^2, 6 coils | 12.6 | 45.1 | 55.8 | 4.4 | 1.24 | 344 | 256 |
| FISTA iteration, wavelets in the plane, Cartesian lines, 256^3, 8 coils | 5.2 | 19.9 | 31.3 | 6.0 | 1.57 | 322 | 128 |
| ADMM iteration, total variation, 10 CG steps, 192^3, 8 coils | 26.8 | 88.9 | 109 | 4.1 | 1.23 | 312 | 297 |
| Wavelet FISTA step without an encoding, 4 x 256^3 | 3.9 | | 16.0 | 4.1 | | 1604 | 1024 |
| Low-rank step, one grid of 8^3, 4 x 256^3 | 1.9 | | 5.1 | 2.6 | | 0 | 0 |
| Low-rank step, all blocks of 8^3, 4 x 256^3 | 1.9 | | 21.7 | 11 | | 154 | 0 |
| `J^H A^H A J` of a T1 fit, 40 images, 8 coils, 192^3 (estimate) | 230 | 900 | 1330 | 5.8 | 1.5 | 922 | |

Peaks are beside the data, or of the whole card where it says so ("card", with some 330 MiB
of the process itself); the least is counted in the same way. For each timing's commit see the script.

Two cases can only be estimated:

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

1. **Cartesian lines: 5 to 6 times.** Every plane along the readout is a problem of its own and
   its transform fits the cache, but today's kernels go through the slow memory eight times a
   coil. If a plane stays in the cache, a product needs one trip. Whole iterations could stay
   there too: a plane with 8 maps and 4 vectors is 6 MiB, just the cache, and 2 MiB
   with coil kernels. The CPU already works this way (`_places.py`). It covers 2-D
   multislice, cine, 3-D Cartesian, stacks and the solves inside ADMM. It takes a kernel
   of its own, see below. The generated ones (`planes-in-cache.md`) took
   10.9 ms for 256 slices of 256^2 with 8 coils, where the passes take 19.2. The table's rows were timed before them.
2. **Volumes, radial and iGROG: 2 to 3 times**, nearly all of it trips. The kernels reach 77 to 87 % of
   the memory's speed, so tuning them further brings a quarter at most. Taking y and x in
   one trip through the cache (three trips in all) would bring about twice the speed.
3. **Fits with few samples an image: 6 times.** Of this 1.5 times is speed that today's passes do
   not reach; the rest is trips.
4. **All-block low rank: 11 times on paper**, 21.7 ms beside an encoding of 100 and more. It was
   37.8 with the sums over blocks in passes of their own (`solvers.md`). The matrices are eight
   times the image and go to the card's memory and back once more, so the limit is not within reach.

## Where to stop

- **Regular EPI**: 4.3 ms, at 90 % of what its three passes allow, 56 MiB of at least 52.
- **One-grid low rank** (5 ms) and **wavelets** (16 ms for four volumes): small beside any encoding.
- **Convolutions of large networks**: NVIDIA's, within 1.2 times of the least.
- **Tuning kernels of volumes by blocks and registers**: a quarter at most is left.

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
| Cartesian lines, 256^3, 8 coils, planes in the cache | 200 | 296 | 80 | 7.6 | 10.9 |
| the same, 192^3 | 200 | 291 | 80 | 3.2 | 4.6 |

With planes in the cache, every reading of an image or map counts as slow, though some may still be in the cache.

`--passes` shows each launch, `--check` fails where a product moves more than
`bench/traffic.jsonl` has, or where one call with all coils would move less than the calls that
were planned. The second was a real fault: 8 calls of one coil for Cartesian lines.

`tools/machine_code.py` compiles units for the A40 (nvcc, no card) and counts what became of
them: loads through the stack or of an unknown memory, up to 8 times slower, and arithmetic that
the compiler deleted (`--against REF`). Units come from `bench/traffic.py --units DIR`:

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
