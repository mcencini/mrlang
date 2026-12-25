# How close to the card's limits

What an A40 could do at best, next to what mrlang takes. `bench/limits.py` makes the
table from the planner's own counts (`runtime/common/counts.h`) and the timings on record.
Nothing was run on a card for it.

## What the columns mean

A card computes much faster than it reads its memory. In all these cases the arithmetic
alone would take at most a quarter of the least time, so the limit is the bytes that have to be moved.

- **Least**: maps, function and image are read once, the answer is written once. The card's
  fast memory (its cache, 6 MiB) holds one plane of 256 x 256 but not a volume. So a 3-D
  transform has to put its half-done data into the slow memory and fetch them again: once on
  the way to k-space, once on the way back. That makes three trips over the data. Where
  only the plane is transformed (Cartesian lines, the readout fully sampled), one trip is enough.
- **Passes at full speed**: the bytes our kernels move today, at the memory's full speed.
  The generated ones make a trip an axis: five for a volume (z, y, x there and back, y, z).
  cuFFT with callbacks (the Cartesian, iGROG, CG, FISTA and ADMM rows) makes a few more.
- **Took**: measured.

So *took / passes* says how good the kernels are, and *passes / least* what fewer trips could bring.

| A40 | least, ms | passes at full speed, ms | took, ms | took / least | took / passes | peak, MiB | least, MiB |
|---|---|---|---|---|---|---|---|
| `A.N`, Cartesian, random points, 256^3, 8 coils | 12.3 | 28.2 | 32.6 | 2.7 | 1.16 | 2194 card | 1802 |
| `A.N`, radial, 256^3, 4 coils | 10.7 | 29.1 | 33.4 | 3.1 | 1.15 | 1182 | 384 |
| `A.N`, radial, 192^3, 4 coils | 4.5 | 12.3 | 16.0 | 3.6 | 1.30 | 502 | 162 |
| `A.N`, radial, rank 4, 192^3, 4 coils | 16.8 | 54.1 | 67.6 | 4.0 | 1.25 | 2936 card | 2490 |
| `A.N`, iGROG, rank 4, 256^3, 6 coils | 28.6 | 82.7 | 103.0 | 3.6 | 1.25 | 3560 card | 2886 |
| `A.N`, EPI 32 x 432 x 496, 4 x 2, 12 coils | 1.4 | 3.9 | 4.26 | 3.1 | 1.10 | 56 | 52 |
| CG iteration, Cartesian lines, 256^3, 8 coils | 3.9 | 20.9 | 28.4 | 7.3 | 1.36 | 544 | 128 |
| CG iteration, stack of stars, rank 4, 128 x 256^2, 6 coils | 29.9 | 45.1 | 69.6 | 2.3 | 1.54 | 736 | 256 |
| FISTA iteration, wavelets in the plane, Cartesian lines, 256^3, 8 coils | 2.9 | 19.9 | 32.4 | 11 | 1.63 | 515 | 128 |
| ADMM iteration, total variation, 10 CG steps, 192^3, 8 coils | 17.2 | 88.9 | 155 | 9.0 | 1.74 | 324 | 297 |
| Wavelet FISTA step without an encoding, 4 x 256^3 | 3.9 | | 16.0 | 4.1 | | 1604 | 1024 |
| Low-rank step, one grid of 8^3, 4 x 256^3 | 1.9 | | 5.1 | 2.6 | | 0 | 0 |
| Low-rank step, all blocks of 8^3, 4 x 256^3 | 1.9 | | 36.0 | 19 | | 154 | 0 |
| `J^H A^H A J` of a T1 fit, 40 images, 8 coils, 192^3 (estimate) | 230 | 900 | 1900 | 8.3 | 2.1 | 760 | |

Peaks are beside the data, or of the whole card where it says so ("card", with some 330 MiB
of the process itself); the least is counted in the same way. For each timing's commit see the script.

Two cases can only be estimated:

- **The Bloch fit**, 192^3, six Newton steps with `mr.Voxelwise`: 212 s, 4905 MiB. At 1.9 s a
  product that is about 110 products, so at least some 25 s. The number of products was not
  recorded; the simulation itself is left out (under 0.1 s a step, by a rough count of its arithmetic).
- **A training step with DRUNet**, 32 x 432 x 496, rank 4: 38.8 s, 4340 MiB. Here arithmetic is the
  limit. Convolutions were 78 % of an earlier step of 45.2 s and ran at half of what the data
  sheet gives the tensor cores (75 of 150 x 10^12 operations a second, `networks.md`). So the
  least is about 13 to 18 s, and only NVIDIA's library could come closer.

## What it assumes

- **Memory at 553 GB/s**, the planner's probe on this card: `torch.add` on 256 MiB, two reads and
  a write. The data sheet says 696; with that every least is 1.26 times smaller. No kernel in the
  table beats 553 by its count; the best (EPI) comes to 90 % of it.
- **The transform's trips**: with M numbers in the cache, one trip reaches M numbers, two reach
  M^2 (Hong and Kung 1981; Aggarwal and Vitter 1988). M is 786 000 here, a volume has 16.8 million.
- **The cache costs nothing.** This is the weakest assumption, above all for the rows with one trip.
  The planner's probe cannot say: at 3 MiB it times the launch of a kernel (5 us), not the cache.
- **Same numbers.** `complex64` images and full maps. Halves or coils as k-space kernels move the
  limit itself: 8 maps of 256^3 are 1024 MiB, their kernels of 24 under 1 MiB, and in the
  CG row the maps are half of the least time.
- **Same iterations.** The table is a limit for an iteration, not for a solve. The preconditioner
  took a radial solve (192^3, 6 coils, 3 coefficients, 30 iterations) from 31.5 s / 1054 MiB to
  10.9 s / 1284 MiB and changed no row here.
- Which kernel ran in the CG, FISTA and ADMM rows was not recorded; the formula's choice is
  assumed (cuFFT with callbacks). It predicts 25.7 ms for the product inside the CG iteration.
- The all-blocks low-rank row is the loosest: it takes for granted that the sums over blocks fit the cache.

## Where to push

1. **Cartesian lines: 7 to 11 times.** Every plane along the readout is a problem of its own and
   its transform fits the cache, but today's kernels go through the slow memory eight times a
   coil. If a plane stays in the cache, a product needs one trip. Whole iterations could stay
   there too: a plane with 8 maps and 4 vectors is 6 MiB, just the cache, and 2 MiB
   with coil kernels. The CPU already works this way (`_places.py`). It covers 2-D
   multislice, cine, 3-D Cartesian, stacks and the solves inside ADMM.
2. **Volumes, radial and iGROG: 3 to 4 times**, nearly all of it trips. The kernels reach 77 to 87 % of
   the memory's speed, so tuning them further brings a quarter at most. Taking y and x in
   one trip through the cache (three trips in all) would bring 2 to 3 times.
3. **Fits with few samples an image: 8 times.** About 2 times is speed that today's passes do not
   reach and nobody has looked for; the rest is trips. By count, profile it first.
4. **All-block low rank: 19 times on paper**, 36 ms beside an encoding of 100 and more. Worth a look
   at the sums (`k_sums`) only where it is the prior in use.

## Where to stop

- **Regular EPI**: 4.3 ms, at 90 % of what its three passes allow, 56 MiB of at least 52.
- **One-grid low rank** (5 ms) and **wavelets** (16 ms for four volumes): small beside any encoding.
- **Convolutions of large networks**: NVIDIA's.
- **Tuning kernels of volumes by blocks and registers**: a quarter at most is left.

## To check on the card

`bench/card_speed.py` (memory and cache by themselves) and `bench/solves.py --places 2, 4, 8, 16`
(does a plane in the cache pay today, before anything is written?). The second decides whether
point 1 is real.
