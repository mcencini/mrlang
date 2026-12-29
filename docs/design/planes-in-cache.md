# Flat images that stay in the card's cache

The normal operator of 2-D slices with coils, `sum_c S_c^H F^H M F S_c`, goes over an image
three times by lines: along the columns, along the rows and back, along the columns. On a
card each pass reads and writes the coil images in the slow memory. A half-done slice of
256 x 256 is 512 KiB, and an A40 has a cache of 6 MiB.

`runtime/cuda/lines/plane.cuh` is one kernel for all of it. Some blocks share a slice. Each
has eight columns, keeps their sum over the coils in its shared memory, and passes only
the half-done transform of one coil to the others, through the cache. The blocks of a
slice wait for each other twice a coil, so all of them have to be on the card at once: a
cooperative launch. What happens at a point is what the compiler wrote for the passes, so
every flat encoding has it, with a matrix across coefficients and with a solver's sum too.

The planner and the driver ask the same function (`planes.h`) how a slice is laid out and
whether that pays. `MRLANG_PLANES=0` turns it off.

## Times

A40, one normal, ms. All results are within 3e-7 of plain `torch.fft`.

| slices | coils | chosen before | by lines | planes, coils one by one | planes, all coils in a call | by hand |
|---|---|---|---|---|---|---|
| 256 x 256^2 | 8 | 23.3 | 19.2 | 16.3 | 10.9 | 9.7 |
| 256 x 256^2 | 32 | 92.8 | 76.0 | 66.4 | 42.8 | 38.5 |
| 192 x 192^2 | 8 | 9.9 | 8.2 | 7.4 | 4.6 | 3.4 |
| 128 x 192^2, zero-filled | 8 | 9.6 | 9.3 | 6.5 | 6.5 | |
| 192 x 256^2, zero-filled | 8 | 24.4 | 24.4 | 25.4 | refused now | |
| 64 x 192^2, zero-filled, rank 4 | 8 | | 22.2 | 27.5 | refused now | |
| 128 x 128^2, zero-filled, rank 4 | 8 | | 15.1 | 16.4 | refused now | |

On the card the first three take 28 MiB less than by lines. The kernel by hand
(`bench/plane_in_cache/plane.cu`) keeps the maps of a coil in shared memory at 192^2; the
compiler's read them twice until it kept them too, see below.

## The maps, read once

A coil's maps are needed on the way there and on the way back. In between the blocks meet, and a
fence there empties the processor's first cache, so they came from the slow memory
twice: 200 bytes a voxel with 8 coils, where 80 are the least. Now a block keeps the maps of its
columns in shared memory in as many rows as there is room for beside a second block: all up to
240^2, 7 in 8 at 256^2, half at 288^2, a quarter at 320^2 (`Laid::kept`). By count
(`bench/traffic.py`) that leaves 136 bytes a voxel, 144 at 256^2.
A40, ms, the working memory unchanged; `MRLANG_PLANES_KEPT=0` reads them twice:

| slices | coils | eighth round | maps twice | half the rows | as many as fit |
|---|---|---|---|---|---|
| 192 x 128^2 | 8 | 1.58 | 1.68 | 1.48 | 1.34 |
| 192 x 192^2 | 8 | 4.43 | 4.56 | 4.20 | 4.07 |
| 256 x 256^2 | 8 | 10.87 | 10.97 | 10.03 | 9.53 |
| 256 x 256^2 | 32 | 42.6 | 43.3 | 39.5 | 37.3 |
| 128 x 288^2 | 8 | 9.52 | 9.59 | 9.18 | 9.13 |
| 96 x 320^2 | 8 | 6.03 | 6.22 | 6.07 | 6.06 |
| 256^3, readout last | 8 | 17.85 | 18.04 | 17.2 | 16.7 |

A third fewer bytes gave 10 to 20 % less time. None of 5000 products in a row differed in a bit, at 256^2,
192^2 and 48 x 128^2 with 32 coils.

A first version left the fences out, with a release and loads past the first cache. These need text
for Volta and later, and one such instruction makes a driver refuse the whole file:
images of zeros. With the maps in shared memory a fence does no harm.

## The image, read once

The image came again for every coil, 64 of the 144 bytes a voxel at 256^2 with 8 coils. Now a
thread keeps its places of it in registers, 8 at most (`held`, `held_tile` in `plane.cuh`), and
asks for a coil's maps alone. By count that leaves 88 bytes, and 80 at 192^2, where 80 are the least; what goes
through the cache stays the same. Lengths whose transform takes all registers (factors of 11, 13
and more) and those whose lines go straight (128, 320, 384) read it as before.
`MRLANG_PLANES_HELD=0` turns it off. Not timed yet: part of those readings may have come from the
card's cache, and then less is won than the count says.

## Cine: the frames have to arrive together

Frames that share their maps and have a pattern each, 20 of them, 8 coils, ms:

| frames | one operator a frame (before) | together, by lines | together, planes |
|---|---|---|---|
| 384^2 | 5.40 (4.94 by lines) | 3.47 | 4.49 with columns of 8 (one frame at once), 3.11 with 6 (two) |
| 256^2 | 1.31 | 1.37 | 0.78 |
| 192^2 | 1.25 | 0.77 | 0.44 |

The planner made an operator of each frame, as it counted a launch for every image, so no
kernel saw two frames. With the launches counted right (`counts.h`) it joins them.

### Where the readout is fully sampled: no plane at all

A cine acquires whole lines, so a frame's pattern is alike along the readout, and in the
normal operator the transform along the readout and the one back undo each other. The
kernel above did both. `_layout.series` (the rule is `VolumeIntoPlanes` in
`NormalRules.cpp`) leaves them out, for frames that share their maps and for slices with
maps of their own, and `runtime/cuda/lines/series.cuh` does what is left in one pass: a
block has 1 to 16 places of the readout of one frame, takes all coils of them in turn and keeps
image, map and sum of them in its threads' registers. Nothing waits outside a block, and of
the pattern one number a line is kept. Blocks next to each other along the
readout are launched side by side (the frames side by side are as fast, within 3 %).

A40, 20 frames, 8 coils, ms (`bench/plane_in_cache/generated.py cine`):

| frames | a plane in the cache | one pass |
|---|---|---|
| 128^2 | 0.20 | 0.08 |
| 192^2 | 0.43 | 0.16 |
| 256^2 | 0.75 | 0.26 |
| 320^2 | 1.22 | 0.59 |
| 384^2 | 2.29, and 12 MiB held | 0.78, nothing held |
| 512^2 | 4.73 | 1.21 |

Slices with maps of their own, 8 coils (the first table is another problem: random points,
which need both transforms): 256 x 256^2 2.9 ms, 192 x 192^2 1.3, 96 x 384^2 3.6. They hold
nothing beside the answer. Ten steps of CG on 20 x 256^2 take 5.4 ms.

What the tries said:

- **The sum in shared memory**, image and maps read again where they are used: strips half as
  wide, 20 x 512^2 1.58 ms, 96 x 384^2 with maps of their own 13.8. With strips of 4 places
  every size with maps of its own took 105 to 125 ps a point and coil, with 8 some 60, with 16
  and the maps read once 22: few values at a time make poor use of the slow memory.
- **A question at every place a thread keeps** (whether it exists) in the unrolled loops: 1.4 to
  1.7 times as slow. The number of threads is now such that all have as many.

On a processor the rule holds from the size on that `_cost.columned` asks for: 20 x 256^2 with
32 coils 60 to 51 ms (4 cores), but 30 x 192^2 with 8 coils 11.3 to 12.7.

#### With a temporal basis

The matrix across the coefficients of a basis is alike along the readout as well: of a mask of
whole lines it is one small matrix a line. So the same rule holds for a slice in its
coefficients, for several contrasts of it, and for slices with maps of their own. A block has
the same places of all coefficients side by side in one tile, reads the maps once for all of
them, and multiplies by the matrix between the two transforms (`across.cuh`, which the
kernel for volumes, `columns.cuh`, uses too).

A40, 8 coils, ms and MiB held beside the operands (`generated.py basis` and `stacked`):

| images | coefficients | both transforms | one pass |
|---|---|---|---|
| a slice, 256^2 | 4 | 0.28 / 2.5 | 0.09 / 0 |
| a slice, 384^2 | 4 | 0.88 / 6.5 | 0.24 / 0 |
| 8 contrasts, 256^2 | 4 | 7.73 / 100 | 0.41 / 0 |
| 32 slices, 128^2 | 4 | 1.69 / 20 | 0.32 / 0 |
| 32 slices, 256^2 | 2 | 3.83 / 24 | 0.72 / 0 |
| 32 slices, 256^2 | 3 | 5.80 / 48 | 1.08 / 0 |
| 32 slices, 256^2 | 4 | 7.35 / 80 | 1.45 / 0 |
| 24 slices, 256^2 | 5 | 7.00 / 90 | 1.58 / 0 |
| 16 slices, 256^2 | 8 | 8.14 / 143 | 1.87 / 1 |
| 24 slices, 320^2 | 4 | 9.44 / 94 | 3.20 / 0 |
| 16 slices, 384^2 | 4 | 10.39 / 90 | 2.81 / 0 |

A complex basis takes as long as a real one (1.49 for 1.45 ms). Ten steps of CG for 8 contrasts of
256^2 went from 82 to 8.5 ms and from 176 to 100 MiB; the images are 2e-7 apart. That is some
22 ps a point, coil and coefficient, as for slices without a basis.

- **Narrow strips cost nothing if their neighbours run at the same time.** With 4 coefficients
  a block's shared memory holds strips of 2 or 4 places. Launched with the images side by side,
  2 places took 2.84 ms where 4 took 1.56; with the strips side by side 1.48 and 1.45. One place
  is 10 to 60 % slower.
- **More than 256 threads a block** do not start: the registers of a processor do not hold them.
  From 192 on there is room for one block at a time, and half as wide a strip is as fast or
  faster (3 coefficients: 1.33 to 1.08 ms).

On a processor (4 cores, 8 coils, 4 coefficients) 8 contrasts of 256^2 went from 250 to 28 ms and one slice of
384^2 from 9.4 to 7.1; `_cost.columned_with_basis` says from which size on.

#### Slices excited together

Phases of the slices' own (`slice_phase`) make one matrix a line across slices and
coefficients, `sets * coefficients` in a row, so this kernel takes them too, for up to 8
images. The coefficients of a slice share its map: `each` of `mri.multiply` says so, and the
kernel reads a map once for all of them (`Series.sets`). Frames and contrasts of the slices
are images beside each other (`_encodings._slices_in_one_pass`). Two cases stay out of it:

- **Regular lines without a basis**, whose transforms are shorter (`_lattice`).
- **Phases that move slices by whole places** (CAIPIRINHA): maps and images are moved instead, and
  the slices add up before the transform (`_encodings._moved`).

A40, before and now, ms; ten steps of CG and FISTA (wavelets), five of ADMM with two steps
of CG each (total variation); MiB beside the operands of the CG:

| | product | CG | FISTA | ADMM | MiB |
|---|---|---|---|---|---|
| 256^2, 16 coils, 2 slices, 64 frames | 23.2 / 3.5 | 294 / 55 | 258 / 53 | 313 / 65 | 68 / 448 |
| the same, 4 slices | 43.7 / 9.7 | 509 / 137 | 455 / 131 | 543 / 159 | 136 / 896 |
| 2 slices, 3 coefficients, 8 contrasts | 11.1 / 2.2 | 123 / 30 | 111 / 29 | 136 / 34 | 78 / 168 |
| 192^2, 32 coils, 3 slices, 2 coefficients, 8 contrasts | 15.6 / 1.7 | 167 / 21 | 150 / 20 | 180 / 24 | 60 / 98 |
| 256^2, 16 coils, 4 slices, 2 coefficients | 1.97 / 0.49 | 20.4 / 5.7 | 18.7 / 5.6 | 22.0 / 6.9 | 56 / 16 |

These solves held the solver's arrays for all frames, where they went frame by frame before.
Now they go some frames at a time (`_items.py`, `items_at_once` in cost.h: until the arrays
are 256 MiB on a card, or fill a processor's threads).  The parts have the kernel's order of
the axes, slices and coefficients in front of the frames, so the loop in C++ copies them so
once (`near` in runtime/parts.h) and the products copy nothing.  On a processor, 2 slices of
192^2, 8 coils, 64 frames, all at once and 11 at a time, MiB: CG 216 / 74, FISTA 180 / 89,
ADMM 252 / 39; 24 frames, all and 8 at a time on one thread, ms: 1280 / 1405, 1183 / 1173,
2033 / 1957.  Not timed on the A40 yet.

Maps kept as k-space kernels have no kernel of their own here: those of a slice are made once
and handed to this one, as wherever an operator runs whole. For 8 coils of 384^2 they are 9 MiB.

#### Wave with slices and a basis

A wave encoding whose readouts are acquired whole has one matrix a readout as well, across
slices and coefficients (`_wave._line_normal`); `middle.cuh` does the last transform there,
the matrix and the transform back in one pass. A40, before and now, ms; ten steps of CG
(FISTA and ADMM gain alike):

| | product | CG |
|---|---|---|
| 256^2, 16 coils, 2 slices | 2.00 / 0.99 | |
| the same, 3 slices, 8 frames | 24.8 / 11.9 | |
| the same, 2 slices, 3 coefficients | 8.05 / 3.31 | |
| 256^2, 32 coils, 3 slices, 2 coefficients | 16.1 / 6.55 | 160 / 66 |
| 64 x 256^2, 8 coils, 4 coefficients | 71.2 / 44.6 | 743 / 475 |
| 2 slabs of 32 x 256^2 | 69.5 / 11.5 | 703 / 122 |
| 2 slabs of 32 x 192^2, 2 coefficients | 71.9 / 13.3 | 730 / 141 |

#### Several sets of maps with a basis

One matrix from sets to coils serves all coefficients. A kernel with it inside takes a coil at
a time. A40, 2 sets, 4 coefficients, ms and, where measured, MiB:

| | maps apart | maps inside |
|---|---|---|
| random points, 256^2, 16 coils | 1.29 | 2.48 |
| spokes, 256^2 | 1.11, 64 | 3.01, 4 |
| spokes, 128^3, 8 coils | 38.1, 1024 | 42.2, 128 |
| spokes, 192^3 | 131, 3456 | 157, 432 |
| the same, streamed from the processor's memory | 396, 3456 | 540, 3888 |
| random points, 192^3 | 84.9 | 80.5 |

So the maps stay apart while the coils' images take up to 256 MiB (`cost::sets_apart`), and
in a sum that is streamed; larger volumes take the one kernel.

## Volumes undersampled along one phase encode

Where the other phase encode is sampled fully, the transforms along it cancel as those
along the readout do: `VolumeIntoPlanes` names every such axis, and one transform is left.
The volume is then slices with maps of their own for `series.cuh` (`_layout.one_axis`):
undersampled along the second axis, the places of the first are the slices; along the first,
there is one slice whose readout is the rest.  Nothing is turned over or copied.

Solves of a few places at a time take them along the fully sampled phase encode
(`_layout.places`) and not along the readout.  With a basis these places lie in front of the
coefficients, which has forms of its own.  Where so many places with their maps would take
as much memory as the solve of the whole volume, that one runs.

A40, ms / MiB beside the operands; ten steps of CG, results within 3e-7 of `torch.fft`:

| | product before | now | CG before | now |
|---|---|---|---|---|
| 256^3, 8 coils | 16.8 | 3.0 | 142 / 320 | 75 / 320 |
| the same, maps as k-space kernels | 23.7 | (as before) | 75 / 327 | 40 / 327 |
| 192x240x256, 32 coils | 58.6 | 12.3 | 414 / 638 | 145 / 360 |
| 192^3, 8 coils, 4 coefficients | 37 | 5.0 | 337 / 320 | 114 / 318 |
| 192^3, 8 coils, 6 coefficients | 57 | 6.8 | 551 / 418 | 167 / 414 |
| 256^3, 12 coils, 4 coefficients | 108 | 17 | 1156 / 627 | 328 / 624 |

The whole volume at once is faster still (256^3 58 ms, 192^3 99) but holds the solver's arrays
for all of it (512 and 864 MiB): `MRLANG_PLACES=0`.

## What the tries said

- **All coils in one call.** The planner gave the kernel one coil at a time. The image was
  then read and written for every coil, 40 bytes a point where 24 are enough. This was
  the largest part of the gap to the kernel by hand.
- **Slices at once.** By hand, 256^2: 2 slices 15.2 ms, 3 12.5, 5 9.7. A slice needs all its
  blocks, so where one or two slices fit and leave processors idle, passes win. The rule: no
  planes with more than a fifth of the processors idle.
- **Narrower columns** fill the processors better and are slower: 7 for 8 at 192^2 5.4 ms for
  4.6, zero-filled 256^2 28.7 for 25.4. Eight values are one line of the cache.
- **Several coils between two meetings** save meetings and are slower: 192^2 5.4, 5.8 and 6.2 ms
  with 1, 2 and 3 (columns of 7), 256^2 11.2 and 13.1 with 1 and 2. Half-done planes of 2.5 MiB
  stay in the cache beside the maps read meanwhile, 3.4 MiB and more do not.
- **Without the transforms** 192^2 takes 4.0 of 4.6 ms and 256^2 10.2 of 10.9. The time is moving
  data. Making the arithmetic faster gains nothing here.
- **Lines straight between the cache and a thread's registers** (`straight.h`), without the trip
  through shared memory at either end, are slower by themselves: 256^2 17.3 ms for 10.8. With the
  **length known to the compiler** alone 0.5 to 4 % are gained. Both together, 8 coils, ms:

  | slices | before | both |
  |---|---|---|
  | 256 x 128^2 | 2.64 | 2.06 |
  | 192 x 192^2 | 4.41 | 4.16 |
  | 256 x 256^2 | 10.80 | 11.20 |
  | 128 x 320^2 | 9.86 | 8.02 |
  | 96 x 384^2 | 14.65 | 12.61 |
  | 128 x 192^2, zero-filled, 384 points | 6.36 | 5.27 |

  The memory is the same. So 128, 320 and 384 have kernels of their own. More lengths cost more than
  they gain: with 192 and with a matrix across coefficients the library grew by 5 MB, packed.
- **Factors 9, 15, 21 and 25 as two stages** (`MRLANG_LINES_ONCE`). Done at once they need the
  kernel for all factors, which keeps values in memory for want of registers. 8 coils, ms, the same
  memory; the volumes are zero-filled, rank 4, 2 coils:

  | slices | planes, at once | passes, at once | planes, two stages | passes, two stages |
  |---|---|---|---|---|
  | 256 x 144^2 | 12.2 | 7.3 | 4.6 | 6.7 |
  | 256 x 200^2 | 30.2 | 18.7 | 8.9 | 12.5 |
  | 256 x 240^2 | 33.8 | 20.0 | 11.8 | 18.6 |
  | 128 x 288^2 | 21.5 | 14.2 | 9.5 | 13.0 |
  | 96 x 336^2 | 25.9 | 16.0 | 8.4 | 14.3 |
  | 64 x 400^2 | 33.3 | 18.0 | 10.4 | 14.1 |
  | volume 120^3 | | 11.2 | | 9.4 |
  | volume 144^3 | | 17.5 | | 15.8 |

  27, 45, 63 and their like are three stages of at most 7. The best way with 9 as one of two stages,
  and with three, ms, the volumes again of rank 4 with 2 coils:

  | | 9 and another | three stages |
  |---|---|---|
  | 256 x 180^2 | 13.0 | 9.1 |
  | 256 x 216^2 | 17.3 | 10.9 |
  | 128 x 252^2 | 12.2 | 8.3 |
  | 96 x 360^2 | 18.8 | 15.7 |
  | 64 x 432^2 | 17.7 | 13.3 |
  | volume 180 x 108^2 | 15.5 | 12.1 |
  | volume 108 x 180^2 | 25.5 | 19.0 |

  240^2 and 128^2 take the time they took. Planes do not fit at 360^2.

  11 and 13 have code of their own in a third kernel, `Wide`, at 64 registers; before, they
  went through the general stage of `Heavy`. The better of planes and passes:

  | | `Heavy` | `Wide` |
  |---|---|---|
  | 256 x 176^2 | 10.5 (passes) | 6.2 |
  | 192 x 208^2 | 10.9 (passes) | 6.4 |
  | 192 x 220^2 | 15.3 (passes) | 8.6 |
  | 96 x 352^2 | 17.1 | 15.9 |
  | 64 x 416^2 | 17.7 (passes) | 11.5 |
  | volume 88 x 104^2 | 7.2 | 5.8 |

  Inside `Light` they gave the same times, but volumes of 96^3 and 128^3 then took 4 % longer;
  inside `Heavy` they saved only 5 to 12 %.
- **The y and x axes of a 3-D volume** in one trip, plane after plane between the passes along z:
  by hand, one coil, ms, for today's three passes: rank 4 192^3 16.0 for 11.4 and 256^3 39.8 for 25.4,
  rank 1 192^3 2.13 for 2.62 and 256^3 6.37 for 5.67. At rank 4 it is slower even without the
  transforms, as only one plane fits the card at a time. The traffic alone had promised a gain of
  1.8 to 2. Not built.
- **`__builtin_assume(__isShared(p))`** made the compiler delete half of the arithmetic, and the
  kernel never ended. Tables go to functions as plain pointers instead.

- **The width of the columns** decides whether a processor holds two blocks, and a processor
  with one idles while it waits. 16 are better at 64^2 and 128^2 (2.0 ms for 2.4, 2.7 for 3.1),
  8 from 96^2 to 320^2, 6 at 384^2 (64 slices 9.9 ms, by passes 12.4) and 4 at 512^2 (20 frames
  5.6, by passes 6.5). `planes.h` takes the widest that lets two blocks in.

- **Volumes with their readout last** (`N` on Cartesian lines, FISTA with a prior over the whole
  volume): the same kernel reading across memory took 31 to 71 ms at 256^3 where the passes of
  `columns.cuh` take 19, though the values of neighbouring planes shared their lines of memory in
  the cache: each piece of 64 bytes lies 2 KiB from the next, and the card's memory is
  slow at that. Places have to be brought into order first, and there are two ways:
  - *A few places at a time in every product* (`columned_ahead`, no more memory): 19.0 to 17.9 ms
    at 256^3, 10.3 to 7.4 at 192^3, 8 coils. Most of what is left is turning the maps.
  - *Once for a whole solve* (`_layout.plan`): image, priors and maps in slice order from the
    first step to the last. FISTA with wavelets at 256^3 18.2 to 13.7 ms an iteration, ADMM with
    total variation at 192^3 53.5 to 39.0, the same images. The maps are there twice then, 402 to
    1682 MiB and 298 to 784, so it is done only where it is asked for, by
    `mr.memory(copies=True)`, and the copy is an eighth at most of what is free for speed
    (`arrange.h`, `turned_on_card`). Low memory comes first: four times as much for a quarter of
    the time is no default.

  - *A few places at a time, the maps in 32 bits* (`_layout.rounded`, no more memory). Turned in
    every product, maps are 128 of the 160 bytes a voxel that the turning moves (8 coils), so
    `turned.cuh` packs each number on the way: one exponent of 8 bits, two parts of 12. A40,
    8 coils, five steps, whole solves, ms and MiB at the peak:

    | | maps as they are | in 32 bits | turned once, a second copy |
    |---|---|---|---|
    | product 256^3 | 18.0 | 15.6 | |
    | product 192^3 | 7.1 | 5.8 | |
    | FISTA, wavelets, 256^3 | 92.4, 1938 | 81.3, 1939 | 69.1, 3219 |
    | ADMM, total variation, 192^3 | 257.7, 945 | 223.7, 945 | 185.4, 1432 |

    The product is off by 1.9e-4 (1.4e-3 with maps in bfloat16). The images are 3.1e-4 and 4.2e-4
    from those with exact maps after 5 steps, 1.2e-4 and 3.9e-4 after 40; their distance to the
    known image after 40 steps is 0.001903 for 0.001899 and 0.00185 for 0.00180. Two things do not
    get it. Plain conjugate gradients drift with the steps, as nothing settles what the samples
    leave open: 1e-2 after 40 (48^3, simulated on a processor). And gradients through a solve were
    0.6 % (FISTA) and 7 % (ADMM) from the exact ones, so a solve that records one keeps the maps
    as they are. `storage=torch.complex64` keeps them so everywhere.

  - *Once for a whole solve, where they lie* (`_layout.Lending`, no more memory, the
    default): each coil is turned into the place of the one before, which has left it, and
    the first goes by way of the memory of one coil to the last place; the data by the same
    function. The end of the solve, or a failure, turns them back to the bit. Nobody may
    look meanwhile, so not with a monitor, a function of the caller as a prior, or another
    thread that the program would wait for; then the maps are rounded as above. A40, the
    same images (2e-6 for FISTA, 9e-6 for ADMM, as far as the other ways are from each
    other), ms an iteration and MiB at the peak:

    | | in every product | where they lie | a second copy |
    |---|---|---|---|
    | FISTA 128^3, 8 coils, 10 steps | 2.62, 52 | 2.06, 52 | 1.94, 212 |
    | FISTA 192^3, 8 coils, 5 steps | 7.53, 170 | 6.46, 170 | 5.76, 710 |
    | FISTA 256^3, 8 coils, 5 steps | 17.21, 402 | 13.95, 402 | 12.69, 1682 |
    | FISTA 256^3, 8 coils, 30 steps | 19.98, 402 | 13.47, 402 | 13.26, 1682 |
    | FISTA 256^3, 24 coils, 5 steps | 48.25, 402 | 32.07, 402 | 29.06, 3730 |
    | FISTA 320^3, 8 coils, 5 steps | 30.81, 777 | 27.64, 777 | 25.20, 3277 |
    | ADMM 192^3, 8 coils, 5 steps | 51.30, 298 | 37.47, 298 | 36.72, 784 |
    | ADMM 256^3, 8 coils, 5 steps | 121.23, 704 | 87.29, 704 | 86.12, 1856 |

Open: maps in shared memory where there is room (by hand 3.9 to 3.4 ms at 192^2). Not run
on any card but the A40.
