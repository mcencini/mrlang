# Regular undersampling: short transforms

Parallel imaging with a regular pattern (every second line, CAIPIRINHA, the multiband and
3D-EPI protocols) needs no transform as long as the image. Code: `src/mrlang/_lattice.py`,
`mri.fold` in the compiler.

## What happens to the image

With every fourth line sampled, places a quarter of the field of view apart fall on each other.
So the four places are added first, each with the phase of where the pattern starts, and a transform a
quarter as long gives the samples. `Fold` is that sum. Its adjoint copies the short array back to all
four places.

A shift between the lines (CAIPIRINHA) moves which places fall on each other:

- a shift by whole places is another table of places, and both axes fold at once;
- a shift by a part of a place, as with 128 lines, every 2nd line and every 3rd partition, cannot be
  a table. Then the lines fold first and are transformed, and the partitions fold after that with a
  phase for each line.

The tables and phases are data. One compiled kernel serves every pattern of its kind, and any size:
the transforms are not centred, the phases do that, so odd lengths are no special case.

## What is left in `A.N`

A transform next to its adjoint disappears where the pattern does not vary between them:

| pattern | transforms left in `A.N` |
|---|---|
| regular only | none |
| and partial Fourier along the lines | one, along the lines, short |
| and partial Fourier along both axes | both, short |
| with calibration lines sampled in full, or random | not regular: the whole transform, as before |

## Who decides

The product the user wrote stays as it is. When it is planned, `_lattice.stand_in` reads the pattern
and gives the product that runs in its place; `plan()` says so. `MRLANG_SHORT=0` turns it off,
`1` on. On a card it is on where both axes fold at once, and where the one pass below takes the
pattern; where the axes fold one after the other and it does not, the whole transforms stay.

## One pass on a card

Between the coil maps and their adjoint nothing but short lines is left, so a block of a card can hold
all of it: `runtime/cuda/lines/fold.cuh`, called by the code `EmitLines.cpp` writes (`emitFolded`).
A block takes a few short lines side by side. Each of its threads keeps the places of the image that
fall on one short place, and goes over the coils: maps, sum, short transform, weights, back, adjoint
maps. The image is read and written once, every map read once, and no coil image is ever written.

It takes the normal operator where the weights vary along at most the one axis that is still
transformed, with up to 256 places on the short line and the numbers of places listed in `fold.cu`
(`MRLANG_FOLDS`). For anything else it answers 1 before writing, and the plain kernel runs. The
planner asks `mrlang_lines_folds` first. `src/tests/test_fold_on_host.py` runs the same code on the CPU,
also with a real thread for every place of a block. Not timed on a card yet.

## Measured

4 cores, 12 coils, `complex64` maps, ms and MiB added while applying (`src/tests/bench_epi.py`, with
`MRLANG_SHORT=0` for the first column):

| matrix, acceleration | `A.N`, whole transforms | short |
|---|---|---|
| 32 x 432 x 496, 4 x 2, partial Fourier 6/8 | 595 / 314 | 129 / 104 |
| 40 x 270 x 310, 3 x 2, partial Fourier 6/8 | 387 / 127 | 59 / under 1 |
| 90 x 128 x 128, 2 x 3, shift by a part | 69 / 56 | 46 / 63 |

A40, the same coils, whole card, times also with 8 GB free (bartorch 0.0.55 beside it):

| matrix, acceleration | `A.N`, whole transforms | short | bartorch |
|---|---|---|---|
| 32 x 432 x 496, 4 x 2, partial Fourier 6/8 | 29.1 / 1196 | 12.2 / 1170 | 21.6 / 1370 |
| 40 x 270 x 310, 3 x 2, partial Fourier 6/8 | 15.3 / 1112 | 6.8 / 750 | 14.2 / 906 |
| 90 x 128 x 128, 2 x 3, shift by a part | 4.3 / 666 | 10.1 / 518 | 4.0 / 664 |

The passes over the maps are most of what is left. They read a line of the image at a time; the
tables are read once a line (`mri-parallelize-outer-loops` moves those reads in front of it), without
which LLVM does not vectorize them and the way back takes 336 ms and not 72. In the same pass a parallel
loop inside another became a plain one. That helps matrices along an axis too: a subspace normal,
128^3 with 4 coils and rank 4, 328 to 241 ms; a packed matrix alone 1.5 to 1.1 ms; a Cartesian
normal stays as it was.

## GRAPPA and exact SENSE

Both are one more product of the same kind, `Coils.H @ FFT.H @ Sampling.H` with other maps, so they
need no kernel of their own and run with the short transforms.

- `mr.Grappa` (`src/mrlang/_grappa.py`, calibration as in bartorch's `tools/_grappa.py`): on a
  lattice the kernels of all missing samples are one convolution of k-space, which is a product in the
  image. In front of a coil combination the compiler takes it into the maps. That convolution goes
  round the edges of k-space (`edges="wrap"`); with `edges="zero"` the result is bartorch's, and the
  kernels are applied in k-space. `mr.SliceGrappa` goes into the maps of the slices.
- `mr.SenseUnfolding` (`src/mrlang/_unfold.py`, after bartorch's `apps/_unfold.py`) solves
  regularised SENSE for the few places that fall on each other. Of one coil the images at those
  places are one number times known phases, so the inverse goes into the maps too. Where the shift is by a
  part of a place the sets are large, and it refuses.

4 cores, 12 coils, ms and MiB added, with the coil combination:

| matrix, acceleration | GRAPPA | bartorch | exact SENSE | bartorch |
|---|---|---|---|---|
| 32 x 432 x 496, 4 x 2, partial Fourier 6/8 | 166 / 187 | 8396 / 3998 | 151 / 157 | 984 / 209 |
| 40 x 270 x 310, 3 x 2, partial Fourier 6/8 | 76 / 93 | 5202 / 3094 | 76 / 59 | 374 / 51 |

A40, ms and MiB on the whole card: GRAPPA 11.1 / 3082 (bartorch 160.6 / 7914) and 6.5 / 1766 (95.5 /
6538), exact SENSE 11.1 / 2524 (17.9 / 4462) and 6.5 / 1488 (9.5 / 2516).
