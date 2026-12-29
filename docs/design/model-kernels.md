# Kernels of the signal models: written by hand, or by the compiler

What a fit of a signal model runs, and which of it the compiler makes (2026-12-25).
Kernels leave once a generated one gives the same numbers in no more time and memory.

| By hand | What it does | By the compiler |
| --- | --- | --- |
| between the maps and the images around the encoding, in volumes and in 2-D | what BART's `moba` and `nlinv` do there | **only by the compiler** since 2026-12-26: `mri-share-places`, below |
| `series.*`, few samples an image | the encoding of a spoke, without a grid of two dimensions | the model's part since 2026-12-26, [below](#few-samples-an-image); by hand stays the encoding, which knows no model |
| `epg_adjoint*` | gradients by the sequence and the tissue, one sweep back | **written** (2026-12-26): `mri.epg` with `back`, below; by hand until it is timed on the A40 |
| `pools.h` | what an interval does to exchanging pools | made once for a train, small; held-by-formula kernels are `mri.epg`'s |
| `repeats.*` | balanced trains that repeat: a matrix a period | **written** (2026-12-26): `mri.epg` with `repeated`, [below](#a-train-that-repeats-mriepg-with-repeated); by hand until it is timed on the A40 |
| `pulse.*`, `trains.*` | design of pulses and trains | no; a solve on the host |
| `varpro.h` | the steps of a fit voxel by voxel, between two calls of the model | stays, as the steps of the other solvers: the model's kernels, which are the compiler's, take 99.4 to 99.8 % of such a fit, 97 % where it hands over images (16384 voxels, one core, 60 and 500 pulses) |

## The way back through a train (`mri.epg` with `back`)

The simulation is written as ever and keeps the states now and then.  From the last pulse
to the first the compiler then writes each step once more on a tape (`Tape` in
Arithmetic.h): of every product, sum and choice it notes how the result moves with what
it was made of.  `Cotangents` walks the tape backwards.  So no effect has a second set of
formulas: shims, array pulses, exchanging pools, flow and derivatives by any of them came
with the forward pass, and a new effect of `mri.epg` brings its gradient with it.  Three
things are noted by hand, as their loops or tables are not on the tape: damping and turns
of all orders with the interval (`atOrder`), and the pools' operators with its length
(`growing`: rates times operators).

The gradient of the signal's derivatives, which a design for precision needs, is the same
kernel with `wrt`: all derivatives in one sweep, where the handmade one, in dual numbers,
takes one for each.  From BlochSim's `_layout_real_vjp.hpp` is how the states are kept: every
so many pulses, and replayed from there.

On a processor the states go from one buffer to the other.  On a card they are dephased in
place, and 72 numbers of them stay in registers, their cotangents too (12 orders, or 24 on
one axis); more lie on the thread's stack.  ptxas for an A40, 12 orders:

| | registers | stack | spilled, written / read |
| --- | --- | --- | --- |
| phases, by hand | 255 | 352 bytes | 128 / 224 |
| phases, compiler | 255 | 48 | 56 / 92 |
| one axis, by hand | 211 | 288 | 0 |
| one axis, compiler | 196 | 0 | 0 |

Against the handmade sweep: the same numbers to 2e-6 for the train and the tissue in all
classes.  One processor core, 500 pulses, 10 orders, time by the compiler / by hand at 4096
voxels: one axis 0.92, phases 0.76, diffusion 0.82; at 512 voxels 0.99, 0.85 and 0.84.  Two
things did it: exponentials and sines of a row are kept for the next one where the interval
is the same, and the cotangents' rows are fetched eight samples ahead.  Before these two,
field took 0.83 of the time, flow 0.95, two pools 0.90, a bound pool 0.87, both 0.94, five
pools with flow 1.00.  Tests: `test_gradients_by_the_sequence` in
test_models.py against finite differences, `test_the_way_back_agrees` in
compiler/test/test_epg.py for the card's version run on a processor.  Times on a card:
`bench/way_back.py`.

## A train that repeats (`mri.epg` with `repeated`)

A balanced train has one order, which is a magnetization M.  Whatever pulses, parts of
pulses and waits a period is made of, it takes M to A M + c, and the samples in it are
linear in M as well.  The compiler does not form A by formulas of its own: it plays the
period once more for each axis, of which nothing recovers, and for none, which gives c
(`Emitter::repeated`).  What an interval and a pulse do is worked out once for all four.
Derivatives go along, as (A M)' = A M' + A' M.  Then the matrix is applied as often as the
period comes, and the train ends pulse by pulse.  So a new effect on one order comes
with it, and hard pulses on one axis or with any phase do too, which `repeats.*` leaves
to the train pulse by pulse.  Where the period lies is found in the tables (`_period` in
_repeats.py).

Samples of one output that follow each other, as the spokes of an image, are added up in
the kernel.  Two samples a period have registers on a card, the third and fourth lie on
its stack.  `MRLANG_REPEATS=1` takes these kernels while both exist.

Numbers agree with the train pulse by pulse to 3e-6.  One processor core, 1000 pulses of
three parts, 5 positions, 96 x 96, by hand / by the compiler, in ms:

| derivatives by | 4 coefficients | 40 coefficients |
| --- | --- | --- |
| T1 | 93 / 119 | 420 / 505 |
| T1, T2 | 116 / 118 | 570 / 500 |
| T1, T2, B1 | 147 / 146 | 727 / 663 |

(T1 alone takes the kernel for T1 and T2.)  Registers on an A40 with T1 and T2: 240 for
198 by hand, nothing spilled but the far samples.

## One place at a time (`SharePlaces.cpp`)

A function marked `mri.places` has no transform in it: every place of the grid is worked
out alone.  The pass starts at the outputs and works out each number from those it is
made of, in one loop over the places.  Arrays given are read once a place and entry,
before the loop over the images if they are the same for all.  Arrays made on the way
are never held: `mri.decays` writes a model's derivative as its formula,
`mri.echo_signals` what is left of it at an echo, `mri.weigh` their product, `mri.series`
its images as the derivative times the maps in which the model is linear.  Axes of known
size are written out, so sums stay in registers.  A card's thread takes one place, a
processor as many as its registers have lanes.  The number of images is read when the
kernel runs; that of the coils is one of a few, and their sums stay in registers.  Of
all coils of a voxel, `mri.joint` first makes one image without coils, for fewer products.

Four images share most of what they read: at 192^3, 480 of 700 MB.  This is also why the
passes are not joined with the first and last pass of the transform, which takes an image
at a time: it would read those 480 MB for every image to save 230.

The passes by hand were in runtime/series.h until 2026-12-26 (8789f1d0 has them); models of
more than six maps, for which there are no kernels, take the general operators.  They were
checked against them: the same numbers to 1.2e-7, for 1 to 6 maps, 1 to 7
coils and four kinds of derivative.  Registers of a card's thread for one coil and three
maps 34 to 40, by hand 40 to 56; for four coils 40 to 56, with six maps 48 to 63.  On a
processor, against those by hand (four threads, three maps):

| | one image | four images | 16 images |
| --- | --- | --- | --- |
| 96^3, one coil | 0.86 to 1.17 of the time, mostly 1.02 | 0.49 to 0.77 | |
| 256^2, 8 coils | 1.05 to 1.23 | 0.78 to 0.96 | 0.69 to 0.92 |

Echo trains after an inversion (`mr.InversionMultiEcho`: water, fat, R2* and the field,
eight maps) on two threads: from the images 0.33 to 0.82 of the time by hand, to them 0.74
to 1.17.  By hand the images at every echo are held, seven a voxel in BART's example, and
the decays while they are small; here both are worked out from the maps.  A card's thread
takes 40 to 94 registers.  (All other numbers here are from before these kernels.)

One small image is up to 0.05 ms slower, which is little beside its transforms.

On an A40, against those by hand (volumes and fits at 962bc50f, 2-D at 8090b0bd):

| | one image | four images | 16 images |
| --- | --- | --- | --- |
| 192^3, one coil | 0.92 to 1.02 of the time | 0.94 to 1.01 | |
| 256^2, 8 coils | 1.05 to 1.19 (3 to 13 us, about what Python spends more on two calls) | 0.66 to 0.89 | 0.40 to 0.70 (962bc50f) |

| | by hand | by the compiler | memory added, both |
| --- | --- | --- | --- |
| one product, 192^3, 40 images, 8 coils | 1.33 s | 1.30 s | 922 MiB |
| T1 fit of that volume | 204.9 s | 202.7 s | 2852 MiB |
| BART's IR-FLASH, `fista` | 15.2 s | 15.3 s | card's peak 902 MiB |
| the same, `mr.Voxelwise` | 4.0 s | 4.1 s | card's peak 631 MiB |

The same with a budget of 8 GB, and the same T1 maps.

### Few samples an image

An image with a spoke or two is encoded by a transform along each row and a plain sum from
row to row (`runtime/series.h`, `Samples`), much like gridding, which is a building block of
the compiler's own kernels too.  Until 2026-12-26 (7f53d897 has it) the maps, the derivative
and its formulas were written into these kernels once more, by hand, for each kind of
derivative.  Now they take images, and the passes are those of the section before.

One pass after the other, the images of all coils go to the memory and back: a quarter more
time on a processor.  So there the compiler's kernels are called for 16 rows and 4 images at
a time, in the loop of the encoding: `Between.in_parts` gives each argument of a kernel as
a number and what one more voxel, image or address adds to it, and any code that works in
parts can call it so.  One core, a product with `J^H E^H E J`, by hand / by the compiler:

| T1 fit | by hand | by the compiler |
| --- | --- | --- |
| 192^2, 8 coils, 60 images of a spoke | 138 ms | 142 ms |
| 256^2, 16 coils, 20 images of a spoke | 197 ms | 189 ms |
| 320^2, 12 coils, 30 images of two spokes | 511 ms | 472 ms |

The memory is the same.

A card can not call one kernel from another.  With the passes one after the other, a few
images at a time, fits took 12 to 39 % more time than by hand, and the images of the coils
up to 24 MiB (A40, 192^2 to 320^2): many launches, each too small for the card.  So there
the compiler writes the model into the encoding's kernel, and the images of the coils are
never there:

- `spoke_form` in `_between.py` says in the compiler's language what the model is for a
  voxel and an image: what the image is, what the changes of the coil maps are multiplied
  by, and what a number of the image says of each map.
- `mri-share-places` turns that into scalar arithmetic, as in the section before, with
  what is the same for all images outside the loop over them.
- `mri-emit-spokes` (`EmitSpokes.cpp`) prints it as a C++ type of three functions.
  What prints arithmetic is apart (`PrintScalars.cpp`) and knows no kernel.
- `runtime/cuda/lines/spokes.cuh` is the encoding, a template over that type.  A block
  takes up to 16 rows of an image, makes it once, and then goes from coil to coil.  All
  images are one launch there and one back.

A model without a kernel of its own is a new form, not a new kernel.  A thread has 64
registers and moves at most eight bytes to slow memory, 24 in the kernels that take a single
row, of the largest images.  `bench/few_samples.py` times it.

What the images say of a voxel's maps together, the matrix that `mr.Voxelwise` divides by
(`coupled_form` in `_between.py`), is the compiler's too.  60 images, three maps, 96^3, four
threads, the same numbers as by hand (785bdd98 has it):

| derivative | by hand | by the compiler |
| --- | --- | --- |
| half precision, the signals its last column | 0.22 s | 0.032 s |
| half precision | 0.24 s | 0.043 s |
| complex | 0.31 s | 0.063 s |
| a decay, worked out on the way | 0.48 s | 0.015 s |

A loop over the voxels by hand takes them one by one, the compiler's as many as a register
has lanes.  A card's thread takes 35 to 48 registers.  With a smooth map its products with the
others are made too, and not read: two volumes more for a moment.

On an A40 (20a21f2b, `bench/voxel_matrices.py`, 60 images, three maps, 192^3); a call holds
190 MiB at its peak, of which 189 are the result:

| derivative | read | time | rate |
| --- | --- | --- | --- |
| half precision, the signals its last column | 2.4 GiB | 4.8 ms | 544 GB/s |
| half precision | 5.5 GiB | 11.1 ms | 535 GB/s |
| complex | 12.7 GiB | 23.3 ms | 583 GB/s |
| a decay, worked out on the way | 0.2 GiB | 3.2 ms | bound by arithmetic |

The first three are as fast as the card's memory (some 550 GB/s): no kernel could be faster
without reading less.  The errors against double precision are 1e-7.  `factor` takes 0.6 ms
(82 MiB, its result) and `within` 1.0 ms (162 MiB, its result).

By hand stay its next steps, `factor` and `within` in `runtime/series.h`: a Cholesky factor
and its inverse in each voxel.  They see no images and take little of a fit; written as one
place's arithmetic they could become `mri-share-places`' as well.

## The product of a volume's fit

`J^H E^H E J` at 192^3 (40 images, 8 coils unknown, 400 radial spokes an image, gridded on
240^3) takes 1.13 s on an A40 (eleventh round), 4.9 times the least.  What one image of one coil moves through the card's slow
memory, counted on paper in volumes of 57 MB:

| | volumes | why |
| --- | --- | --- |
| transforms, there and back | 25 | six passes over the grid, twice the image's points |
| from the maps to the images and back | 7 | four images share the maps and the coil |
| gridding | about 4 | the grid is cleared, added to and read (a rough count) |

Transforms take 63 % of the time and run at the memory's speed.  The least of
[limits.md](limits.md), 0.23 s, would have a transform in two trips, which no kernel does
for a volume.  Reading the maps inside the first pass, and leaving out the lines outside
the ball of the samples, would save about a third of the bytes, but only in line kernels
of our own in place of cuFFT's.  These take 2.4 ms there and back on this grid at d5b99081,
coil maps included, about what cuFFT takes inside the product (2.4 ms); what is left to win
is a pass over each image, written and read again, twice: 0.4 of 3.8 ms, and perhaps 0.25
by the ball.  With `tools.coarse_to_fine` a fit has five such products at full size, so it
would gain a few of its 38 seconds.  Not built.

### Where a whole fit's time goes

A40, eleventh round, `bench/volume_fit.py`, five steps on 96^3 and one on 192^3.  The card
is busy more than 98 % of the time.

| | 96^3 | 192^3 |
| --- | --- | --- |
| a product | 0.196 s | 1.13 s |
| of it the plain transforms | 51 % (cuFFT) | 62 % (`nufft_lines.cuh`) |
| from the maps to the images and back | 21 % | 19 % |
| gridding, clearing the grid | 26 % | 18 % |
| right-hand side, T1 / Bloch | 0.32 / 0.47 s | 1.15 / 2.73 s |

27 of the 36 seconds were products on the *small* grid.  So a third, still smaller one is
what makes a fit faster (`GRIDS`, `INNER` of the two benches; added memory 3366 MiB for T1 and
4959 MiB for Bloch in every row; median error of the largest T1 and T2):

| steps on 1/4, 1/2 and the full side | T1 | T1 of 1.6 s | Bloch | T1 of 1.6 s | T2 of 200 ms |
| --- | --- | --- | --- | --- | --- |
| 0, 5, 1 | 35.0 s | -2.8 % | 37.5 s | -2.6 % | +1.8 % |
| 5, 1, 1 (`...,20x3,1x4`) | 26.2 s | -1.7 % | 28.3 s | -0.9 % | +5.3 % |
| 5, 1, 1 (`...,8x3,1x4`) | 18.8 s | -2.6 % | 21.1 s | -1.7 % | +4.7 % |

With 20x3 the root mean square errors are as low as before or lower, within 3 %, but for
the T2 of 200 ms: 9.0 instead of 7.3 %.  With 8x3 they are up to 13 % higher in the longer
T1, and 9.2 % in that T2.

What moves the long T1 and T2, which lie in small spots, by a few per cent (192^3, A40):

| | time | T1 of 1.6 s | T2 of 200 ms |
| --- | --- | --- | --- |
| 5, 1, 1 (`...,8x3,1x4`) | 21.0 s | -1.8 % | +4.7 % |
| the same with `mr.Voxelwise(density=True)` in the last two steps | 21.3 s | -3.7 % | -0.7 % |
| either with a third of the prior's last weight | | the same | the same |
| 0, 5, 1 (`...,1x4`) | 37.5 s | -2.6 % | +1.8 % |
| 60 products at full size instead of 4 (`...,20x3`) | 104 s | -0.9 % | +3.8 % |
| these with `density=True` | 105 s | -2.6 % | +1.4 % |

So it is not the prior's weight.  The last two rows solve the same problem and end 2 points
apart.  At 64^3 on a processor two such ends differ by 0.3 % in the data's misfit and by
0.01 % in all that is minimized, but by 6 points in that T2: the data hardly tell it, and
where a solver stops decides.  `density=True` therefore stays an option, off by default,
and the settings above stay as they are.

The right-hand side takes the data off at the samples, where the normal operator goes there
and back: two transforms an image instead of three, 2.34 to 1.15 s for T1 at 192^3.
