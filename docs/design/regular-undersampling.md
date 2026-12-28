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
`1` on. On a card it is on where both axes fold at once. Where they fold one after the other it is on if a
kernel below takes the pattern and the cost formula (`_choices.py`) says that it is faster than the
whole transforms.

## Kernels on a card

`runtime/cuda/lines/fold.cuh`, called by the code `EmitLines.cpp` writes (`emitFolded`), has a kernel for
each of three situations. None of them writes a bank of coil images of the full size.

- **One transform is left, all places fall at once** (partial Fourier along the lines, whole shifts):
  three passes, for half as many coils at a time as places fall on each other (`in_three`). The first
  reads the image and those coils' maps and writes the sums, the second transforms them there and back
  with the weights between, the third adds them to the image. The short arrays held are half an image.
- **The axes fold one after the other** (shift by a part of a place): one pass (`folded`). A block
  takes a few short lines side by side. Each of its threads keeps the places of the image that fall on
  one short place, and their maps, in registers and goes over the coils: maps, sum, short transform,
  phases, sum over the sets, weights, and all of it back.
- **No transform is left**: one pass, a thread for every short place (`directly`).

They take the normal operator where the weights vary along at most the one axis that is still
transformed, with the numbers of places listed in `fold.cu`; the one pass up to 256 places on the short
line. For anything else they answer 1 before writing, and the plain kernel runs. The planner asks
`mrlang_lines_folds` first. `src/tests/test_fold_on_host.py` runs the same code on the CPU, also with a
real thread for every place of a block.

A40, 12 coils, `A.N`, ms and MiB on the whole card; the same times with 8 GB free, but for the last row,
which was not run so:

| matrix, acceleration | whole transforms | short, plain kernels | one pass | three passes |
|---|---|---|---|---|
| 32 x 432 x 496, 4 x 2, partial Fourier 6/8 | 26.6 / 1144 | 12.2 / 1170 | 11.1 / 1102 | **8.1 / 1110** |
| 40 x 270 x 310, 3 x 2, partial Fourier 6/8 | 18.2 / 726 | 6.8 / 750 | 6.0 / 712 | **4.4 / 718** |
| 90 x 128 x 128, 2 x 3, shift by a part | 4.3 / 506 | 10.2 / 518 | **1.9 / 486** | |
| 5 x 136 x 156, 2 x 5, shift by a part | **0.40 / 358** | 0.48 / 360 | 0.53 / 340 | |

What did not help: the one pass reading maps again and not keeping them in registers, so that more lines
fit side by side, was slower everywhere (14.3, 7.5, 3.7 and 0.64 ms), and leaving out its transforms
hardly changed it (13.7 for 14.3), so it is not the arithmetic that takes the time.

At 5 x 136 x 156 the one pass is 39 blocks for the 84 processors of the card, which stay idle in part. The
cost formula counts it so (`_counts.FOLD_FILLS`), and `_lattice._quicker` keeps the whole transforms there.

## Measured

4 cores, 12 coils, `complex64` maps, ms and MiB added while applying (`src/tests/bench_epi.py`, with
`MRLANG_SHORT=0` for the first column):

| matrix, acceleration | `A.N`, whole transforms | short |
|---|---|---|
| 32 x 432 x 496, 4 x 2, partial Fourier 6/8 | 595 / 314 | 129 / 104 |
| 40 x 270 x 310, 3 x 2, partial Fourier 6/8 | 387 / 127 | 59 / under 1 |
| 90 x 128 x 128, 2 x 3, shift by a part | 69 / 56 | 46 / 63 |

bartorch 0.0.55 on the A40 takes 21.6 / 1370, 14.2 / 906 and 4.0 / 664 for these three (ours above), and
0.68 ms at 5 x 136 x 156.

### One trip on the CPU

Where the CPU's line library has the form, the plain kernels of the table's last column are not used but
the other half of `fold.cuh`:

- **A volume** (`folded_piece`): a thread takes the places that fall on some short lines over a piece of the
  readout that its cache holds, and goes through all coils with them. The image is read and written once
  and every map read once. The rows of a map that a piece needs lie pages apart, where a processor does
  not read ahead by itself, so they are asked for eight rows early.
- **Planes** (`folded_plane`): in a solve that goes through a few places along the readout at a time
  (`_places.py`), the readout is in front and a thread takes a place: its plane, the maps of a coil there
  and the short lines all fit the cache of a core.

4 cores, 12 coils. `A.N`, ms and MiB at the peak with the answer in it (two of them alive at the peak):

| matrix | plain kernels, short | one trip |
|---|---|---|
| 32 x 432 x 496 | 133 / 157 | 99 / 104 |
| 40 x 270 x 310 | 56 / 102 | 51 / 51 |
| 90 x 128 x 128 | 34 / 45 | 14 / 22 |
| 5 x 136 x 156 | 3.4 / 2 | 3.3 / 1 |
| 4 x 240 x 240 | 1.8 / 4 | 2.1 / 3 |

An iteration of conjugate gradients (30 of them for the last column, whose first step copies the maps in the
solve's order; 10 for the others), ms and MiB at the peak:

| matrix | before | one trip, whole volume | one trip, 16 places at a time |
|---|---|---|---|
| 32 x 432 x 496 | 139 / 314 | 115 / 261 | **72 / 104** |
| 40 x 270 x 310 | 59 / 153 | 55 / 153 | **30 / 32** |

With a known phase and real images (partial Fourier) the phase goes into the maps of the places at hand:
40 x 270 x 310, 10 iterations, 94 / 181 to 53 / 31.

So such a solve goes through a few places at a time (`_places.plan`), where it held the whole volume before.
With 4 iterations it takes 63 ms for 59, or 164 for 116, and the same small memory. Timings on this machine
vary by a fifth between runs.

### The plain kernels

The passes over the maps are most of what is left there. They read a line of the image at a time; the
tables are read once a line (`mri-parallelize-outer-loops` moves those reads in front of it), without
which LLVM does not vectorize them and the way back takes 336 ms and not 72. In the same pass a parallel
loop inside another became a plain one. That helps matrices along an axis too: a subspace normal,
128^3 with 4 coils and rank 4, 328 to 241 ms; a packed matrix alone 1.5 to 1.1 ms; a Cartesian
normal stays as it was.

## Slices excited together

A multiband sample is the sum of the slices' samples, each with a phase that depends on the line:
`Mix @ FFT @ Coils`, or the slices taken apart by `mr.SliceGrappa`, whose adjoint of `Mix` is the same
row. `_lattice._Bands` reads the row off the weights, and the rule `SlicesTogether` (`NormalRules.cpp`)
puts folds and short transforms in its place. The slices are an axis of the grid along which every
line has one sample, so the tables and the kernels are those above, with nothing new to compile:

- the readout is transformed once a coil. It was once a coil and slice, although the phase of a slice is
  the same all along a line;
- only the lines of the lattice are transformed along the phase encoding, so with an acceleration of 3 a
  slice has transforms a third as long;
- in `A.N` the readout's transforms go. A phase that moves a slice by whole places of the short array
  (a quarter of the field of view at 80 lines) makes slices and lines fold at once. Any other phase, also one
  that is not even from line to line, is a weight between two folds.

`mr.Sense(maps, mask=mask, slice_phase=phase)` puts the mask into the phases, so that it is seen as well (4 cores,
8 coils, 3 slices of 324 x 320, every third line: `A.N` 10.1 to 2.8 ms and 19 to 2 MiB). A mask that wants a
gradient stays a factor of its own.

A phase counts as such a move up to 3e-5, the rounding of single precision after some hundred turns. On a card
only `A.N` may change, where the cost formula says so (A40, 12 coils, ms / MiB on the card): 4 x 240 x 240 every
third line 0.76 / 438 to 0.22 / 390, taken; 5 x 136 x 156 every second 0.36 / 368 to 0.47 / 360, not taken.

## The rest of the multiband chain

- **Ramp resampling** (`mr.RampResampling`) is a matrix on every line. Where the factor beside it is a mask
  or the row above, `_lattice._on_lines` reads which lines have a weight, and the others are left at zero.
- **Homodyne** (`mrlang.tools.homodyne`) keeps its filters between calls, takes the real part without the
  phase written out, and works on a few slices at a time (`AT_ONCE`).

4 cores, 12 coils, samples on ramps to a real image, median ms / most MiB added, before and after
(`bench/multiband.py`, `.jsonl`):

| | 4 x 240 x 240, 3 x 4, 7/8 | 5 x 136 x 156, 2 x 5, 7/8 |
|---|---|---|
| ramps and unfolding | 13.9 / 7 to 6.2 / 8 | 7.5 / 3 to 4.5 / 3 |
| homodyne | 4.1 / 11 to 2.9 / 8 | 3.7 / 4 to 2.5 / 6 |
| all of it | 18.7 / 13 to 9.6 / 17 | 11.5 / 6 to 7.4 / 7 |
| `A.N` of multiband SENSE | 8.8 / 14 to 1.4 / 3 | 8.2 / 2 to 3.3 / 1 |

What still makes a full array: the resampled lines (coils x lines x readout, 5 MiB), and the image between
unfolding and homodyne.

## The A40 on these protocols

12 coils, ms / MiB on the card, short transforms at 3307da73 (`bench/timings.jsonl`). The way in bold is the one the cost
formula takes by itself, asked without a card in the cloud with the A40's numbers.

| `A.N` | whole transforms | short |
|---|---|---|
| 32 x 432 x 496, 4 x 2 | 26.62 / 1144 | **4.26 / 1102** |
| 40 x 270 x 310, 3 x 2 | 18.20 / 726 | **2.73 / 712** |
| 90 x 128 x 128, 2 x 3 | 4.30 / 506 | **0.74 / 486** |
| 5 x 136 x 156, 2 x 5 | **0.40 / 358** | 0.81 / 338 |
| 4 x 240 x 240, 3 x 4 | 0.75 / 368 | **0.22 / 368** |

Before, 32 x 432 x 496 took 12.26 because the planner gave the kernel one coil at a time, and 90 x 128 x 128 took
3.12 with 167 registers a thread for 123 now. 5 x 136 x 156 by the short way had got slower, 0.48 (plain kernel)
and 0.53 (one pass) to 0.88: its lines of 68 = 4 x 17 take the kernel for all factors, which kept 592 bytes a thread
in memory to stay at 128 registers. With 255 registers, 96 bytes and narrower tiles for small images (78 blocks for 39
on 84 processors) it takes 0.81 at e304bf58, so that was not the main reason; the formula takes whole transforms
there. The two largest cases took 4.33 and 0.80 in that run, 2 to 8 % more than in the table.

One way alone, samples to image (`A.H`: GRAPPA, exact SENSE, a solve's right-hand side) and image to samples (`A`), by
the plain kernels as mrlang plans them (`bench/one_way.py`; before at 1aac75ea, PyTorch's transforms agree to 3e-7):

| | `A.H` before | now | `A` before | now |
|---|---|---|---|---|
| 32 x 432 x 496, 4 x 2 | 11.09 / 1730 | **3.50 / 1892** | 8.34 / 1676 | **4.74 / 1892** |
| 40 x 270 x 310, 3 x 2 | 6.50 / 1028 | **2.19 / 1142** | 5.31 / 1002 | **2.77 / 1142** |
| 4 x 240 x 240, 3 x 4 | 0.34 / 398 | **0.14 / 398** | 0.42 / 398 | **0.18 / 398** |

The memory includes the maps and, for `A`, the samples. `A.H` at 32 x 432 x 496, by what changed: 11.09 one coil a call;
6.41 all 12 in one, which adds 162 MiB; 4.39 with the signs and scales of a transform in the kernel beside it, the coils'
sum in registers and the transformed axis in front, so that cuFFT takes one launch for 108 points along y instead of 384;
3.50 where a thread takes four coils at a place and reads the image's entry and its place in the pattern once
(`ShareReads.cpp`). Of the 3.50, 2.26 are our three launches and 1.22 the three of cuFFT. With less memory free fewer
coils go together: four take 4.40 / 1790.

The acquired lines alone, `mr.Sense(maps, positions=...)`, hold an eighth of the k-space at 32 x 432 x 496. They took whole
transforms, a coil at a time, between a gather or scatter of their own. Now the short transforms read and write the list by
the same table as the grid (`_listed` in `_lattice.py`), in any order of the lines and with their weights; a line of the
lattice that was not taken counts as zeros (`partial` of `mri.fold`). Lines taken twice keep whole transforms. Kernels of
4a3bf7e1 with the listed forms, on 1a210417, all 12 coils in one call, errors 1e-7 to 3e-7:

| lines alone | `A.H` before | now | `A` before | now |
|---|---|---|---|---|
| 32 x 432 x 496, 4 x 2 | 17.15 / 1242 | **3.51 / 1304** | 11.32 / 1188 | **3.65 / 1304** |
| 40 x 270 x 310, 3 x 2 | 10.02 / 790 | **2.20 / 854** | 6.81 / 764 | **2.27 / 854** |
| 90 x 128 x 128, 2 x 3 | 3.80 / 534 | **1.13 / 588** | 2.82 / 534 | **1.18 / 588** |
| 4 x 240 x 240, 3 x 4 | 0.54 / 410 | **0.18 / 376** | 0.51 / 388 | **0.18 / 376** |
| 5 x 136 x 156, 2 x 5 | 0.31 / 356 | **0.13 / 352** | 0.27 / 346 | **0.13 / 352** |

`A` is faster than on the grid (4.74) because the grid of 628 MiB is not written. One way alone short transforms win at
every size, also where the axes fold one after the other and `A.N` keeps whole ones: on the grid 2.45 / 634 to 1.09 / 720
and 2.36 / 634 to 1.36 / 720 at 90 x 128 x 128 (the planner gives 8 coils a call there, which is not timed), 0.23 / 356 to 0.09 / 352 and 0.24 / 346 to 0.11 / 352 at 5 x 136 x 156.

With a field map, ten iterations of CG by the exact matrices: 14.5 / 606 at 4 x 240 x 240, 77.5 / 1054 at
90 x 128 x 128, 374.5 / 2308 at 32 x 432 x 496 (375.7 with 8 GiB free). By 15 time segments one single `A.N` at
90 x 128 x 128 takes 158.1 / 906 and is 0.2 % off.

A matrix along an axis (ramps, coil compression, a basis), ms / MiB added:

| | loops, before | compiled | PyTorch's product |
|---|---|---|---|
| ramps, 156 | 5.70 / 0 | 0.076 / 0 | 0.092 / 3 |
| ramps, 310 | 57.24 / 0 | 0.61 / 0 | 0.71 / 46 |
| ramps, 400 | 240.22 / 0 | 1.23 / 0 | 1.08 / 64 |
| ramps, 496 | 459.27 / 0 | 2.08 / 0 | 1.53 / 88 |
| field map, 136 | 3.43 / 0 | 0.18 / 0 | 0.18 / 10 |
| field map, 270 | 7.47 / 0 | 0.31 / 0 | 0.35 / 16 |
| field map, 432 | 13.71 / 0 | 0.28 / 0 | 0.25 / 10 |
| basis | 1.80 / 0 | 0.50 / 0 | 0.51 / 0 |
| coil compression | 3.28 / 0 | 0.50 / 0 | 0.50 / 0 |

A field map's matrices, one for every place, are larger than the card's cache, so each pass over them counts: a thread
keeps 4 sums of 4 coils (`coils=4` of `mri-lower-matrix`, 121 registers). With 2 coils, 72 registers, it took 0.27,
0.49 and 0.48.

Ramps go by tiles, as in Goto's matrix product. A thread that reads its entries as it needs them waits for the card's
memory once a term, 992 times at 496 sums. A block of 16 x 16 threads makes 64 sums of 64 lines instead, 4 of 4 a
thread: it copies the data and the entries of 32 terms into shared memory, 25 KB, waits for them once, and multiplies
there. No copy of the matrix is made. Forward and adjoint, ms, nothing added on the card but by PyTorch (strips and
packed entries timed at 20018405, tiles at 34d11c1f, PyTorch at d779f494):

| ramps | strips: four sums of four lines a thread | the same, entries packed | tiles, 4 sums | tiles, 8 sums | PyTorch, forward |
|---|---|---|---|---|---|
| 156 | 0.112 / 0.070 | 0.139 / 0.085 | **0.069 / 0.052** | 0.101 / 0.069 | 0.104, 2.5 MiB |
| 310 | 0.76 / 0.85 | 0.92 / 0.92 | **0.563 / 0.623** | 0.564 / 0.633 | 0.71, 46 MiB |
| 400 | 2.09 / 1.92 | 1.53 / 1.66 | 1.15 / **1.15** | **1.04** / 1.18 | 1.08, 64 MiB |
| 496 | 3.55 / 3.08 | 2.57 / 2.66 | 1.81 / **1.76** | **1.62** / 1.81 | 1.53, 88 MiB |

With 4 sums a thread reads 12 numbers from shared memory for 32 products, with 8 sums 16 for 64. The bold ones are
chosen: 8 sums forward from 250,000 numbers (`deep`), a bound between the two sizes timed. PyTorch's adjoint is not timed.

A readout sampled symmetrically about the middle of k-space has a matrix that is its own mirror image,
`W(-k, -s) = W(k, s)`, whatever the gradient's shape (`_ramp.mirrored` looks, to float32's last digit; a measured
gradient delay breaks it, and the matrix runs as any other). With `e` and `o` the halves of the sum and of the
difference of the entries at `s` and `-s`, the sum over `s > 0` of `e (y(s) + y(-s))` and of `o (y(s) - y(-s))`, added,
is the result at `k`, and subtracted the one at `-k`: half the products. `mri.mix {mirrored}` says it, and
`LowerMatrix.cpp` writes it for both kinds of processor. 4 cores, 7776 readouts, forward / adjoint, ms:

| ramps | as any matrix | by halves |
|---|---|---|
| 156 | 4.40 / 5.39 | 3.19 / 3.93 |
| 310 | 16.7 / 17.1 | 9.7 / 11.3 |
| 496 | 40.4 / 46.8 | 23.4 / 24.5 |

A40, 3b99cf0e, forward / adjoint, ms, nothing added on the card but by PyTorch:

| ramps | as any matrix | by halves, 2 pairs of sums | by halves, 4 pairs | PyTorch, forward |
|---|---|---|---|---|
| 156 | 0.069 / 0.052 | **0.061 / 0.047** | 0.077 / 0.055 | 0.098, 2.5 MiB |
| 310 | 0.563 / 0.623 | 0.497 / 0.587 | **0.402 / 0.504** | 0.708, 46 MiB |
| 400 | 1.04 / 1.15 | 0.912 / 0.921 | **0.705 / 0.876** | 1.075, 64 MiB |
| 496 | 1.62 / 1.76 | 1.421 / 1.392 | **1.082 / 1.294** | 1.527, 88 MiB |

All readouts of a frame, 12 coils, ms / MiB on the card, with PyTorch's product as before and now: 32 x 432 x 496
3.24 / 1226, 2.28 / 1196; 40 x 270 x 310 1.51 / 798, 1.12 / 770.

Strips are left for matrices below 40,000 numbers and for fewer than 32 lines, sizes that are not timed; they need the
matrix turned first in the forward direction, a copy that is the runtime's own and not in PyTorch's count.

Tried and gone: packed entries; strips made into squares (0.141, 1.32 and 4.14); blocks of 128 lines by half the sums
(2.64 at 496: 97 registers, two blocks a processor for three); two or four elements read at once while a tile is
copied (up to 40 % slower). Copying without a branch at the matrix's end gained 5 to 12 %.

At 496 by halves, copying the tiles takes about 0.65 ms of the 1.08 and the products 0.34, one after the other. Reading
the next tile into registers while one is multiplied gained 0 to 9 % (1.055 / 1.235), with 200 registers for 118 and a
second way through the kernel, and is not used; nor is an order of blocks in which all sums of the same lines run side
by side (5 % faster to 5 % slower).

An early packed kernel took 13.24 ms at 496: it got the places of the entries in their vector as arguments, not as
constants, and sent every entry through its stack. `compiler/test/test_device_access.py` looks for a stack, and
`compiler/test/test_card_matrix_on_host.py` runs the card's code on the processor, a thread for a thread.

## Every EPI protocol, one by one

The protocols of pulserver-experiments (`epi/cheap3d`, `epi/cheap2d`) with 12 virtual
coils, and `mb1mm`, a multiband case at 1 mm.  4 cores, ms / MiB beside the input;
`bench/protocols.py` and `.jsonl`, which has the plan of each too.  Iterations: 10 of
CG and FISTA, 5 of ADMM with 2 of CG in each.

| | matrix | acceleration | partial Fourier | `A.N` | CG | wavelet | TV | GRAPPA | exact SENSE | `A.N`, field map | CG, field map |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hcp | 5 x 136 x 156 | 2, five slices together | 7/8 | 3.9 / 5 | 49.4 / 8 | 68.6 / 8 | 43.6 / 9 | 1.9 / 2 | refused | 17 / 14 | 74 / 12 |
| mb1mm | 4 x 240 x 240 | 3, four slices together | 7/8 | 2.5 / 8 | 21.4 / 14 | 42.5 / 15 | 26 / 18 | 1.7 / 4 | 0.9 / 4 | 47 / 18 | 172 / 18 |
| caipi2mm | 90 x 128 x 128 | 2 x 3 | full | 13.5 / 35 | 274 / 69 | 389 / 49 | 362 / 86 | 16.3 / 34 | refused | 241 / 68 | 857 / 77 |
| lam3d | 40 x 270 x 310 | 3 x 2 | 6/8 | 38.9 / 129 | 314 / 97 | 620 / 186 | 589 / 244 | 49.5 / 77 | 40.8 / 77 | 494 / 116 | 2020 / 115 |
| col32 | 32 x 432 x 496 | 4 x 2, 3 shots | 6/8 | 96.1 / 158 | 535 / 141 | 1290 / 327 | 1190 / 446 | 96.6 / 157 | 94.2 / 157 | 1205 / 208 | 4518 / 158 |

Without a field map every encoding is one kernel with the short transforms; nothing
falls back.  Exact SENSE refuses the two patterns that are not regular on their grid.

### Off-resonance

In echo-planar imaging the time of a sample is, but for the short readout, that of its
phase-encode line.  `mr.FieldCorrected` with such times is exact, without segments
(`_line_times.py`): for a coil and a place along the readout the encoding with the
field is one matrix, lines by phase encodes, the same for all coils, times what the
partitions or the slices excited together do.  The matrices are made for a few places
along the readout, a solve does all its iterations there (`_places`), and goes on to
the next.

On the processor the lines of a shot are a transform. From an echo to the next the phase
of a voxel goes on by the same step, `field * spacing - ky y / ny - kz z / nz` turns, so a
train is the transform of the voxels at places of their own. `mri.echoes` with whole shots is
lowered so by `mri-lower-trains` (LowerTrains.cpp): a voxel goes to 7 cells of a grid 2.3 times
as long as the train or longer (`runtime/common/echoes.h`), one transform gives all lines,
and the same way leads back. `A`, `A.H` and `A.N` are one kernel each, and a solve goes through its
iterations 16 places along the readout at a time.

| ms / MiB beside the caller's arrays | | two tables | a transform along the train |
|---|---|---|---|
| mb1mm, 4 x 240 x 240 | `A.N` | 36 / 20 | 4 / 9 |
| | none, 10 iterations of CG | 203 / 13 | 57 / 19 |
| | total variation, 5 of ADMM | 574 / 34 | 86 / 24 |
| caipi2mm, 90 x 128 x 128 | `A.N` | 158 / 88 | 33 / 56 |
| | none, 10 iterations of CG | 1103 / 71 | 299 / 64 |
| | wavelet, 10 of FISTA | 1396 / 109 | 363 / 81 |
| | total variation, 5 of ADMM | 2533 / 130 | 593 / 134 |
| col32, 32 x 432 x 496 | `A.N` | 986 / 173 | 160 / 157 |
| | none, 10 iterations of CG | 5383 / 157 | 1043 / 141 |
| | wavelet, 10 of FISTA | 9001 / 394 | 1665 / 378 |
| | total variation, 5 of ADMM | 13704 / 564 | 2599 / 556 |

(`bench/epi_solves.py --way`, 4 cores with AVX-512, 12 coils, known phase, field map.) `A^H A`
is off by 2e-7 from the sums in double precision, the tables by 6e-7 to 1e-6. Over 8 to 128
lines a shot, 1 to 4 shots, 4 to 32 coils, 1 and 4 threads (`bench/echo_ways.jsonl`) the transform
is 2 to 29 times as fast as the tables in every case and takes less memory, so there is nothing
to choose. Half of its time was waiting for the coil maps: those of 16 places lie a row apart
for every phase encode, and asking for them a few rows ahead took `A.N` of 32 x 432 x 496 from
200 to 240 ms down to 100 to 130. A grid of more than 192 cells no longer fits the nearest cache
with the one it is transformed to, and a line costs up to 1.5 times as much.

Where the echoes are not even (partitions sampled at random), `A.N` does not write the matrices
out either (`_Tables`). Lines that follow each other
in an echo train differ by one phase per phase encode, so an entry is one number for the
line in a block of 8, 12 or 16 times one for the block, and the compiled kernel multiplies
the two as it sums. The tables are made for 16 places along the readout and as many
partitions as fit the cache; the image keeps its order. A solve without a prior goes on
with the matrices, as it makes them once for all its iterations.

| a solve, ms / MiB beside the caller's arrays | prior | matrices | two tables | with a budget of 4 images: matrices | two tables |
|---|---|---|---|---|---|
| mb1mm, 4 x 240 x 240 | none, 10 iterations of CG | 225 / 21 | 253 / 16 | 241 / 17 | 248 / 18 |
| mb1mm, 4 x 240 x 240 | wavelet, 10 of FISTA | 708 / 24 | 512 / 28 | 790 / 24 | 479 / 37 |
| mb1mm, 4 x 240 x 240 | total variation, 5 of ADMM | 868 / 31 | 503 / 38 | 748 / 30 | 517 / 32 |
| caipi2mm, 90 x 128 x 128 | none, 10 iterations of CG | 1169 / 71 | 1211 / 63 | 1485 / 71 | 1224 / 90 |
| caipi2mm, 90 x 128 x 128 | wavelet, 10 of FISTA | 2854 / 118 | 2345 / 103 | 3003 / 129 | 2056 / 128 |
| caipi2mm, 90 x 128 x 128 | total variation, 5 of ADMM | 3634 / 152 | 2318 / 137 | 3496 / 152 | 2301 / 141 |
| col32, 32 x 432 x 496 | none, 10 iterations of CG | 6423 / 156 | 6183 / 157 | - | - |
| col32, 32 x 432 x 496 | wavelet, 10 of FISTA | 16761 / 436 | 13172 / 395 | 17924 / 429 | 13130 / 394 |
| col32, 32 x 432 x 496 | total variation, 5 of ADMM | 18275 / 578 | 13408 / 576 | 18654 / 576 | 12678 / 556 |

(`bench/epi_solves.py`, 4 cores, 12 coils, known phase; the machine varies by up to 1.7,
so the ways took turns.) ADMM keeps more than ten images of its own and does not fit four:
the budget holds for the products, not for the solver's vectors.

#### An echo train in one launch on a card

One image of 32 x 432 x 496 with 12 coils, step by step (`bench/epi_whole.py`, A40, ms / MiB on the card):

| | without a field map | with one |
|---|---|---|
| ramps onto the grid | 3.25 / 1226 | the same |
| right-hand side | 11.4 / 1920 | 72.1 / 2272 |
| `A^H A` | 4.64 / 1272 | 81.5 / 1572 |
| ten iterations of CG | 58.5 / 1542 | 824 / 1932 |
| TV, 5 of ADMM with 2 of CG | 101 / 1728 | 1253 / 2130 |

With 8 GB left on the card the times are the same within 0.6 %. Of the 81.5 ms the matrices take 41.5, the maps 5.6, the
product to the lines 13.2, the fold 1.7 and the way back 18.3: the matrices of a volume are 4.4 GB, and every number of
them is made, written and read. The arithmetic alone, with the phases turned as a thread sums, is about 3 ms at the
card's peak.

`mri.echoes` (`LowerEchoes.cpp`) does that. In echo-planar imaging the phase of a voxel goes on evenly from line to line
of a shot, so a thread needs one sine and cosine for the middle of a run of 8 lines and one for the step. Lines as far
before the middle as after it share their products. The sums of a thread's coils stay in registers from the image to the
lines and back, so nothing is kept in the card's memory but the image. `A` and `A^H` are the same kernel, ended at the
samples or started from them; a transform along the readout and the partitions does the rest. `mr.FieldCorrected` finds
the trains: one shot or up to 16, a lattice along the partitions, slices excited together. Other masks keep the matrices.
The phases, which all coils share, are made once a block in shared memory: that alone took 4 coils a thread from 11.5 to
9.9 ms.

32 x 432 x 496, 12 coils, A40, ms / MiB on the card (`bench/epi_whole.py`, the same within 0.5 % with 8 GiB free):

| with a field map | matrices | one launch |
|---|---|---|
| right-hand side | 72.1 / 2272 | 8.2 / 1964 |
| `A^H A` | 81.5 / 1572 | 9.3 / 1242 |
| ten iterations of CG | 824 / 1932 | 107 / 1566 |
| TV, 5 of ADMM with 2 of CG | 1253 / 2130 | 175 / 1752 |

Without a known phase `A^H A` takes 8.8, and the other protocols 4.3 (40 x 270 x 310), 1.70 (90 x 128 x 128), 0.87
(5 x 136 x 156) and 1.26 (4 x 240 x 240). All agree with the matrices to 2.4e-6 or better, `A` and `A^H` too. Ten
iterations of CG with a field map now cost 1.8 times those without one. The shape is that of `bench/card_echoes.py`'s
fastest: 3 coils and 8 lines a thread, 8 places a block, at most 80 registers, so that two blocks fit a processor.

Of the 9.3 ms of `A^H A`, reading the maps twice takes 2.4 at least, the products about 2.6, shared memory 1.5 and the
sines 0.7. Runs of 10 lines with 3, 4 or 6 coils a thread, tried on the A40, took 8.8 to 16.9 ms for the 8.65 of the
present shape without a known phase, and gained at most 10 % at the smaller protocols: they are not built. A transform
along the train in place of the sums keeps its grid in shared memory, which is the limit already.

A block has all runs of the train and as many coils as there is shared memory for, 48 KiB on every card. With 3 coils a
thread that is 29 runs of 8 lines; a longer train takes several launches, each with a part of the runs, and adds up their
images. Before, a block had all runs and as many coils as it had threads for, too much from 12 runs with 10 coils and 21 with 4 on (162
lines, 4 coils): the driver refused the launch. `src/tests/blocks_on_host.py` runs what the compiler writes for a card
with NumPy, all threads in step, and checks sums, bounds and shared memory for 1 to 128 runs and 1 to 64 coils.

#### Images known to be real

With a known phase the image is real, and a complex solver carries zeros. On a card `mr.cg` keeps two neighbours along the
readout as one complex number (`mri.pairs`, `RealPairs`): each of its arrays has half the size. The kernel of an echo
train reads and writes the pairs itself, with the phase inside; other kernels have a pass on either side.

32 x 432 x 496, 12 coils, ten iterations of CG from images to images, A40, and series of 8 frames on the full grid from
host memory to host memory, ms / MiB added on the card (`bench/epi_whole.py`):

| | complex | pairs |
|---|---|---|
| CG | 60.1 / 314 | 50.8 / 239 |
| CG with a field map | 106 / 366 | 110 / 131 |
| total variation | 99.5 / 392 | 85.9 / 279 |
| total variation with a field map | 174 / 445 | 174 / 183 |
| a frame of a series | 151 / 998 | 61.7 / 403 |
| a frame of a series with a field map | 205 / 1063 | 125 / 294 |

The images agree to the last figure given. The series gained in two ways more. The encoding of real images alone now takes
the short transforms its normal operator had (`_layout.one_way`), and an echo train with a field map reads a list of lines
(`LineTimes.from_lines`), so that a frame goes to the card as its acquired lines; as many images are solved for together as
take the memory of those lines, here one. The maps, the pattern and the field map stay on the card, and the tables and
plans made of them for the first frame serve all. ADMM
keeps pairs too: its finite differences and its shrinkage work on real numbers there. FISTA still has complex images.

Slices excited together (`sets=True`) are an echo train too where their phases go on evenly from slice to slice, which
blips do. A phase that a slice has on every line, such as that of its band in the pulse, goes into its maps first
(`_own_phases`); and slices without blips, or the two maps of ESPIRiT, are added after the transform and not before
(`_slices_apart`). `A.N` at 4 x 240 x 240, 12 coils, 4 cores: 58 to 5 ms with such phases, and 74 to 6 ms without blips,
which went by time segments. Their solves on a card have images of known phase in half the size as well.

#### Beside one image: frames, a basis, sets of maps, maps kept as kernels

`FieldCorrected` took the echo train for one image, or for frames with the same lines, and time segments for the rest: 36
to 200 small kernels. All of them are trains now (`_line_times.with_line_times`), exact, and one kernel for every frame:

- Frames with other lines, other times or a field map of their own: one encoding for each kind, the frames laid beside
  one another by `Block`. A solve goes a frame at a time where nothing couples them.
- A basis over the frames (`OfBasis`): the image of a frame is made of the coefficients, encoded and added back, one frame
  at a time. Frames with the same lines and times are encoded only as often as there are coefficients: with `Phi = Q R`
  for these frames, `Q^H Q` cancels in `A^H A`, so 40 repeats with 5 coefficients are 5 encodings.
- Sets of maps are more partitions. Those of a second set fall on the same ones of the first, as folded partitions do, so
  the kernel is the same and only the place of a partition among the samples is another.
- Maps kept as k-space kernels: the planner of slabs makes the maps of some coils at a time, for any budget, as it does
  without a field map.

16 x 128 x 128, 8 coils, 4 cores, ms / MiB added (`bench/epi_beside.py`), with six frames and four coefficients:

| | `A^H A` before | now | 10 CG before | now |
|---|---|---|---|---|
| one image | 6 / 2 | 5 / 2 | 80 / 0 | 68 / 1 |
| frames of two shots | 642 / 108 | 28 / 11 | 5442 / 156 | 291 / 49 |
| the same as six echoes, each with times of its own | 2385 / 96 | 32 / 11 | 21181 / 144 | 285 / 50 |
| a basis over frames of two shots | 941 / 104 | 32 / 8 | 8974 / 136 | 353 / 0 |
| a basis over frames with the same lines | 868 / 104 | 23 / 8 | 8452 / 136 | 270 / 1 |
| two sets of maps | 123 / 21 | 8 / 4 | 1196 / 35 | 99 / 1 |
| two sets and a basis | 830 / 111 | 56 / 16 | 9701 / 176 | 741 / 4 |
| maps kept as kernels | 85 / 19 | 4 / 2 | 811 / 33 | 47 / 5 |

A solve with a basis or two sets goes a few places along the readout at a time, as one of an image does (`Apart`). At 32
x 256 x 256 with 12 coils that takes 2.6 s and 80 MiB for ten steps with a basis, and the whole volume 3.6 s and 400 MiB;
at 16 x 128 x 128 it is up to 20 % slower than the whole volume, for a tenth of the memory.

Time segments are left to what is no train: lines that do not go on evenly beside frames, a basis, sets or kernels, and
maps that are learned beside them. With hundreds of frames, all with lines of their own, and few coefficients, segments
would do fewer transforms; the trains are taken all the same, as they are exact and hold one frame.

#### Samples on ramps inside a solve

`E = S @ A` has its samples where the ramps of the readout gradient take them (`S`, a matrix along the readout), and in
`E.N` the product `S^H S` is one `n x n` matrix between the lines' mask and its adjoint. That matrix kept the mask from
being read with the transforms beside it, so every coil went to its whole grid and back. `_lattice._between_lists` puts
lists of the acquired lines on both sides of the matrix; each side then takes its short transforms, or the echo train's
own kernel with a field map (`LineTimes.on_lines`), and only the lines of the coils are held in between. Masks that differ
from frame to frame, or keep more than three quarters of the lines, stay on the grid; so does the row of phases of slices
excited together without a field map, whose resampling already skips the lines left out.

Whole solves, 12 coils, known phase, 4 cores, ms / MiB added, before and after (`bench/epi_solves.py --ramps`):

| | 10 CG | total variation, 5 ADMM |
|---|---|---|
| 32 x 432 x 496 | 3892 / 791 to 2071 / 458 | 6300 / 871 to 3983 / 543 |
| the same with a field map | 6136 / 2266 to 2695 / 605 | 9818 / 2397 to 4385 / 726 |
| 90 x 128 x 128 | 824 / 191 to 465 / 112 | 1286 / 219 to 740 / 133 |
| 4 x 240 x 240 | 54 / 53 to 40 / 14 | |
| the same with a field map | 117 / 105 to 77 / 22 | |

The same on an A40 (`bench/epi_whole.py --ramps`), and what the samples cost that are on the grid already:

| 32 x 432 x 496 | before | now | no ramps |
|---|---|---|---|
| `A^H A` | 18.0 / 253 | 9.3 / 118 | 4.5 / 108 |
| 10 CG | 187 / 359 | 98.8 / 301 | 50.8 / 239 |
| total variation | 289 / 398 | 157 / 341 | 84.8 / 279 |
| `A^H A` with a field map | 31.1 / 1256 | 14.5 / 232 | 9.4 / 105 |
| 10 CG with a field map | 342 / 2147 | 155 / 474 | 110 / 131 |
| total variation with a field map | 522 / 2186 | 241 / 514 | 174 / 183 |

At 4 x 240 x 240, 10 CG 11.9 / 53 to 4.3 / 9, with a field map 22.8 / 74 to 18.5 / 14.

**The ramps as a convolution.** With samples on ramps along the readout, `F_x^H S^H S F_x` has the same entries along every
diagonal, whatever the ramps' shape: a convolution of the readout of the image. The rule `ReadoutConvolution` takes the readout's
transforms and the matrix out of `E.N` and puts a padded transform, a spectrum of real numbers and the transform back in
front of the coil maps. The line kernels hold that form (`convolvedLast` in `EmitLines.cpp`, `fold.cuh`), so the volume is
no longer read and written for the matrix alone. Where no kernel holds it (a field map) the lists above stay. One `A.N`, 12 coils, 4 cores, ms (`bench/ramps.py`):

| | lists | convolution | no ramps |
|---|---|---|---|
| 32 x 432 x 496 | 162 | 97 | 68 |
| 40 x 270 x 310 | 94 | 47 | 30 |
| 90 x 128 x 128 | 34 | 26 | 14 |
| 4 x 240 x 240 | 3.2 | 2.7 | 1.7 |
| 5 x 136 x 156 | 2.2 | 2.2 | 1.8 |

10 CG, ms / MiB: 2314 / 458 to 1437 / 340 at 32 x 432 x 496, 502 / 116 to 383 / 77 at 90 x 128 x 128, 45.7 / 14 to
28.8 / 13 at 4 x 240 x 240, equal to 3e-7.

On an A40, 12 coils, ms / MiB added, no real part or phase asked for:

| | `A.N`, lists | convolution | no ramps | 10 CG, lists | convolution |
|---|---|---|---|---|---|
| 32 x 432 x 496 | 8.32 / 118 | 4.35 / 52 | 3.94 / 52 | 94.8 / 327 | 55.1 / 209 |
| 40 x 270 x 310 | 5.13 / 76 | 2.71 / 26 | 2.36 / 26 | 57.5 / 179 | 33.1 / 103 |
| 4 x 240 x 240 | 0.34 / 3 | 0.27 / 2 | 0.24 / 2 | 4.39 / 10 | 3.57 / 7 |
| 90 x 128 x 128 | 3.52 / 26 | 1.22 / 12 | 0.77 / 12 | 37.5 / 60 | 15.0 / 47 |

`A.N` is within 2 to 4e-7 of the encoding and its adjoint one after the other. The convolution is a pass between the
sums over the places and their short transform; with several sets of folds it goes over the acquired lines, between two
halves of the block that does both folds (`folded_and_along`).
At 5 x 136 x 156 the lists stay on a card, 0.23 ms and 3.1 for 10 CG.

A pattern without folds (lines at random, a denser middle) takes the same convolution with whole transforms, zero-filled
along the readout, and one function between them (`OneConvolution` in NormalRules.cpp): the kernel that radial Toeplitz functions have.
4 cores, 12 coils, `A.N` on the grids of all coils and so: 32 x 432 x 496 719 / 472 to 647 / 52, 90 x 128 x 128 110 / 113
to 67 / 0, 4 x 240 x 240 21 / 61 to 17 / 0. An A40, 10 CG: 288 / 325 to 191 / 209, 89 / 73 to 45 / 45,
12.2 / 56 to 9.8 / 7, 40 x 270 x 310 183 / 161 to 113 / 103; 5 x 136 x 156 7.2 / 28 to 8.3 / 3, taken for the memory.

**Solves of complex images** went a few places of the readout at a time on a card (`_places.py`), with whole transforms;
they now keep the short ones (`_layout.folded`). A40, 12 coils, 10 CG without ramps, ms / MiB:

| | a few places | whole volume, short transforms |
|---|---|---|
| 32 x 432 x 496 | 68.0 / 262 | 50.6 / 209 |
| 40 x 270 x 310 | 40.1 / 230 | 29.3 / 102 |
| 90 x 128 x 128 | 39.5 / 196 | 10.3 / 46 |
| 4 x 240 x 240 | 9.9 / 31 | 3.1 / 7 |

Every group of places has steps of its own, so that at 32 x 432 x 496 they leave 0.0057 of the right-hand side after ten
where the whole volume leaves 0.0067; in the others the residuals are the same to three digits.

**Long trains on a card.** Trains of 162 lines (32 x 432 x 496, a field map) have more places than the shared memory of a
group of threads holds; from 30 runs of 8 lines on a train takes several launches. A40, 4 / 8 / 12 coils: `A.N` 13.7 / 20.5 / 27.4 ms with 52 MiB,
10 CG 150 / 219 / 288 ms with 262 MiB, equal to the processor to 9e-7.

Tried and not built:

- Resampling a frame once, outside a solve, with the samples near a point taken as they are and 8 numbers for each group
  far from it: 0.31 of the products at 496 and 0.36 at 400 for an error of 3e-7, where the symmetric matrix has 0.5. In C++
  on 4 cores 24 to 11 ms at 496, but about 1 of the 10 ms of a frame on a card.

Where a series of images shares the mask and the field map as well as the maps, `mr.Sense(maps, (frames,
*shape))` under `mr.FieldCorrected` makes the tables once for all frames. Before, a series
went by time segments, 20 whole transforms a frame: 8 frames of 4 x 240 x 240, `A.N` 4934
ms / 253 MiB, now 203 / 41. Ten iterations with a locally low-rank prior over 32 frames
take 10.0 s / 407 MiB, of which the encoding is 8.7 s.

Before, time segments ran as whole transforms, one after the other: 91 of them at hcp,
as mri-nufft chooses, 746 ms for `A.N`.  15 segments are enough there for an error of
3e-4; folded with the short transforms they were estimated at 40 to 65 ms (hcp), 230
(caipi2mm) and 900 (lam3d) in a prototype, against 17, 241 and 494 of the matrices.

Times that change along the readout, or a trajectory, still go by segments:
`segments=-1` takes as few as stay within `tolerance` (1e-4) of the exact phase.

What the lists left, against an estimate of the least (bytes moved at the rate the A40 reaches): `A.N` with
ramps 9.3 ms for 2.2 (4 times), an iteration of conjugate gradients 3.5 times, without ramps 2.4 times.
The convolution above moves 2.3 GB a product at 32 x 432 x 496, against 2.14 without ramps.

### Training on them

An unrolled network takes the gradient to the image and the network through the same
kernels, since `A.N` is its own adjoint. Learned coil maps were the exception: every
step ran and was kept by itself, and with a field map the maps got no gradient,
without a word. Both now have a rule of their own.

- `_live_maps.py`: with `N x = sum_c conj(m_c) K (m_c x)` the maps get
  `conj(x) K (m_c g) + conj(g) K (m_c x)`. That is `N` for one "coil", twice: with
  `a = x + s g` and `b = x - s g` it is `(conj(a) K (a m_c) - conj(b) K (b m_c)) / 2s`,
  so the short transforms serve it too. Only the image is kept on the way forward.
- `_line_times.py`: with a field map the maps' gradient is read off the same matrices, a
  few places along the readout at a time.
- Several frames go one by one through both. Second derivatives are recorded
  step by step, slower and with the coil images.

Four cores, twelve coils, three iterations with three convolutions of 8 channels, loss
and its gradients (`bench/training_epi.py`, `.jsonl`), ms / MiB. PyTorch is the same
written with `torch.fft`, its field map as 15 segments. Repeats vary by up to 30 %.

| | mrlang | PyTorch |
| --- | --- | --- |
| 5x136x156, multiband 5 | 79 / 63 | 160 / 98 |
| the same, learned maps | 96 / 75 | 136 / 132 |
| with a field map | 207 / 59 | 1595 / 165 |
| with a field map, learned maps | 332 / 82 | 1760 / 804 |
| four frames, field map, learned maps | 1388 / 194 | 9712 / 2297 |
| 90x128x128 | 1581 / 665 | 3152 / 1068 |
| the same, learned maps | 2100 / 785 | 4142 / 1372 |
| with a field map | 3449 / 666 | 27369 / 1339 |
| with a field map, learned maps | 5091 / 736 | 38887 / 8035 |

What is left in the memory is the network's own arrays. New maps mean a new `mr.Sense`
every step, about 10 ms of looking at the pattern, which only small frames notice.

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

Samples given as the acquired lines alone go through the same kernel: `A @ mr.Sampled(lines,
shape, ndim=3).H` for `mr.Grappa`, `ndim=2` for the lines of `mr.SliceGrappa`. No grid of
samples is made. For a series this is what counts: a frame of 32 x 432 x 496 with 12 coils
is 628 MiB on the grid and about an eighth of that as lines, and bringing it to a card takes
longer than its image. File to file on 4 cores, ms and MiB a frame (`bench/series.py --lines`):

| | on the grid | lines alone |
|---|---|---|
| GRAPPA, 40 x 270 x 310 | 153.7 / 639 | 60.2 / 102 |
| slice GRAPPA, 4 x 240 x 240 | 5.7 / 12 | 3.4 / 5 |

On an A40, from host memory to an image there, ms a frame / MiB added on the card (`bench/grappa_whole.py`). The
product itself is 3.5, 2.2 and 0.18 ms; what led was new host memory for every image, and `mr.series` now brings
images back through two page-locked arrays in turn, one filled while the other is written. It also brings the next
frame while the card computes, where that takes no more than a 32nd of the free memory (one frame more on the card):

| | grid, before | grid, now | lines alone, before | lines alone, now |
|---|---|---|---|---|
| GRAPPA, 32 x 432 x 496 | 104.8 / 733 | 9.4 / 131 | 38.4 / 111 | 8.0 / 111 |
| GRAPPA, 40 x 270 x 310 | 46.6 / 358 | 6.6 / 78 | 15.7 / 64 | 4.8 / 64 |
| slice GRAPPA, 4 x 240 x 240 | 2.05 / 7 | 0.90 / 21 | 1.82 / 4 | 0.68 / 24 |

Frames on the full grid go to the card as their acquired lines (`_lattice.from_lines`): 628 MiB took 61 ms to bring,
the lines are an eighth of it. Frames up to 128 MiB are copied by a thread to page-locked arrays, from which the card
reads (lines alone, 32 x 432 x 496: 14.2 to 9.3 ms).
Frames below 8 MiB go to the card and back several at a time, up to 8 (slice GRAPPA, median of five runs in turns, one
at a time and now: grid 1.37 and 0.90 ms, 5 and 21 MiB; lines alone 1.09 and 0.68, 5 and 24; runs differ by up to
40 % from the median). The volumes are one run each.
The product for 4 x 240 x 240 is at its end on the A40: 0.18 ms when each is waited for, 0.12 in a series, and its
kernels run for 117 of 131 us. In such a series the card stood idle for half the time, waiting for copies between
arrays of the host, 0.4 to 0.6 ms a frame. Copies by 1 to 16 threads of our own were tried on that server: 1.6 MB in
0.08 to 0.10 ms by eight against 0.085 by PyTorch, 0.05 to 0.08 by sixteen; not kept.
The calibration takes 132, 81 and 130 ms on the card, once a series, more than half of it the kernels taken into the
maps.

From a file, only the pieces with acquired lines are kept: on 4 cores a frame on the grid of 32 x 432 x 496 needs 271
MiB beside the input for 1360 before, one of 40 x 270 x 310 136 for 639, in about the same time.

The calibration is done once a series. Its normal matrix is Hermitian: half of it is
computed, in blocks, and solved by Cholesky (40 x 270 x 310: 425 to 260 ms; slice GRAPPA at
4 x 240 x 240: 1378 to 970 ms). The matrix made from the products at each distance of two
samples (it is nearly Toeplitz) was 2.5 times faster for slices, but 4 times slower for
volumes, and is not used. Taking the kernels into the maps costs about 500 ms more at 40 x
270 x 310. `bench/grappa_whole.py` times all steps on a card.
