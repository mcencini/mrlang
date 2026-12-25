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
compiler's reads them twice.

## Cine: the frames have to arrive together

Frames that share their maps and have a pattern each, 20 of them, 8 coils, ms:

| frames | one operator a frame (before) | together, by lines | together, planes |
|---|---|---|---|
| 384^2 | 5.40 (4.94 by lines) | 3.47 | 4.49 with columns of 8 (one frame at once), 3.11 with 6 (two) |
| 256^2 | 1.31 | 1.37 | 0.78 |
| 192^2 | 1.25 | 0.77 | 0.44 |

The planner made an operator of each frame, as it counted a launch for every image, so no
kernel saw two frames. With the launches counted right (`counts.h`) it joins them.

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
  slow at that. Places have to be brought into order first.

Open: maps in shared memory where there is room (by hand 3.9 to 3.4 ms at 192^2). Not run
on any card but the A40.
