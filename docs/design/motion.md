# A pose per shot

```python
E = mr.ShotSense(maps, masks, voxel_size)       # masks (shots, z, y)
A = E.posed(rotations, shifts)                  # samples = A(image)
image = mr.cg(A.N, A.H(samples), lam=1e-3)

F = E.joint(like=image)                                   # the poses are unknown as well
x = mr.gauss_newton(F, samples, F.join(image))
image, rotations, shifts = F.split(x)
```

Shot `s` of a segmented 3-D scan reads `M_s F S T_s x`: the head is moved (`T_s`), seen
by coils that stay (`S`), and transformed onto that shot's lines. `mr.RigidTransform` is
`T_s` alone. From bartorch: `linop/_rigid.py`, `linop/_shot_sense.py`, `tools/_motion/`
and `src/csrc/ops/rows.cu`.

## The transform

A rotation is five shears, along x, y, z, y, x. A shear moves every line along one axis by
its own distance, which is a transform of the line, a phase and the transform back, so
nothing is interpolated: `T.H` is exactly the inverse and `T.N` the identity. The shift
goes into the last shear along each axis. A half turn has no such shears and is refused.

## One volume, however many shots and coils

- **No image per coil.** A tile of x is multiplied by a coil's map, taken to the shot's
  lines, and brought back before the next coil. A transform along y onto 27 of 432 lines is
  a small matrix; folding the line first (rows that are equal modulo `g` read a line of
  `432 / g` numbers) makes it `g` times smaller.
- **No samples in the normal operator.** `A.N` goes from lines to lines: the transform along
  x cancels, and along z only partitions that the sampling couples are worked on together.
- **Shears together.** On the CPU neighbouring shears along y and z run on one tile in one
  trip through memory.

What a line reads across z is a sparse matrix, so simultaneous slices (`slice_phase`) are
the same code. A basis over the shots, weights a line, the priors and the solvers go with
it.

## Coil maps as kernels

`kernels=True` takes the k-space kernels that NLINV computes, `kernels=24` makes them from
maps, as in `mr.Sense`; full maps never exist. On the CPU a tile's map is made in the
processor's cache each time a coil is read; positions `w` and `-w` share their sums, a
quarter of the products of the plain matrix. On a card
they are made in registers, inside the loops that use them. The kernels are taken to the partitions once, which
is small: 32 x 24 x 24 numbers a coil here.

## Coils that move with the head

`coil_frame="object"`: the samples are those of `S x` at turned positions of k-space with a
phase for the shift. That is `mr.Sense` with a trajectory, and its Toeplitz normal operator.
A basis and simultaneous slices are not supported there.

## Derivatives by the poses

A shear is unitary. So the way back finds the volume in front of every shear again, and the
derivative by its three numbers is one sum there: two volumes, nothing kept a shot.
Several sets of shears make one rotation. The derivative takes the nearest, as bartorch
does; against finite differences of the pose itself it is off by about 1e-3 on a smooth
image, against those of the shears by less than 1e-3 in float32.

`E.joint()` has the image and, for every shot but the first, a turn and a shift as unknowns.
The image is in the pose of the first shot. A regular lattice shared by three shots does not
determine both: in a small simulation (5 coils, a sixth of the lines) the data were fitted
and the poses were wrong. With three fifths of the lines, random, the image came back to
5e-5. Check on your own sampling.

What a solve holds and does, in `mr.gauss_newton`:

- The data as the acquired lines in front of the transform along x, which is unitary: no
  grid of samples per coil.
- The normal operator of the derivative goes a shot at a time from the image to the image,
  with two volumes and no samples, at a bit more than twice the time of the one with known
  poses.
- Its part by the poses is six columns, volumes, for every shot but the first. Held, they
  leave the normal of known poses and two products with a small matrix: that saves half of
  the passes that move the image. The coils' part is the same either way, and making the
  columns costs about six normals. So whether they pay is timed once on a shot, and they are
  held where they do and fit an eighth of the free memory (or budget);
  `E.joint(hold=True)` and `hold=False` decide by hand. The normal is the same to 1e-6.

Tried and left out: the derivative by the poses through the gradient of the image, which
would need one volume a shot in place of two. It is 0.6 % (smooth image) to 2.3 % (sharp
edges) off, and Gauss-Newton stopped at three times the misfit of the exact one.

## Shots that are not Cartesian

`mr.ShotSense(maps, traj=k, voxel_size=v)` with `k` of `(shots, *samples, 3)`:

- Coils that stay: every shot has a NUFFT of its own, made once for all poses, in the place
  of the read of the lines. The rest is the Cartesian encoding's: a posed volume at a time,
  the same derivatives, the same joint fit. Its time grows with the number of shots, so give
  everything acquired in one pose as one shot.
- Coils that move: one NUFFT for all shots, at turned positions, with its usual normal. It
  does not get slower with more shots, but it is an approximation for coils that stay.

A basis over the shots works with both, a phase that moves with the object with coils that
stay. Frames are a basis of zeros and ones, `one_hot(frame_of_each_shot).T`: a shot then reads
the frames it belongs to and no others, still one posed volume at a time.

With coils that stay a normal operator of a shot is a convolution with a function on the grid of
twice the size, or it goes by the samples. Every shot would hold such a function, and with few
samples a shot it is no faster. So it is timed on one shot, and only where the functions fit an
eighth of the free memory (`toeplitz=True/False` decides by hand). 48 x 128 x 128, 8 coils, 8192
spokes, cloud CPU:

| shots | | normal | first one, with what it makes |
|---|---|---|---|
| 8 | functions | 1.1 s | 2.4 s, 303 MiB |
| 32 | functions | 4.1 s | 7.9 s, 879 MiB |
| 32 | samples, as chosen | 3.9 s | 4.7 s, 95 MiB |
| 32 | coils move, one function | 0.11 s | 0.4 s, 305 MiB |

The joint fit with coils that move (`_SampledJacobian`): a sample changes with the image, with
the image times each coordinate (the position turns) and with the image itself (its phase). The
last four do not change during a linear solve and are held if they fit an eighth of the free
memory. Then the normal operator is one transform there and one back, a coil at a time. The
same grid, 8 shots, 3 Gauss-Newton steps of 20 iterations: 41 s and 486 MiB, against 153 s and
1024 MiB with PyTorch's derivative before, and the same misfit.

## Measured

32 x 432 x 496, 3 shots, Ry 4, Rz 2, partial Fourier 0.75 (col32 of pulserver-experiments),
12 coils, a nod of 2 degrees with a drift. Cloud CPU, 4 cores, bartorch 0.0.63; time, and
memory added at the peak (`src/tests/bench_motion.py`):

| | normal | encoding | adjoint |
|---|---|---|---|
| bartorch | 2566 ms, 1974 MiB | 1333 ms, 1347 MiB | 1558 ms, 1974 MiB |
| mrlang | 597 ms, 104 MiB | 532 ms, 686 MiB | 580 ms, 163 MiB |
| bartorch, coils move | 2899 ms, 332 MiB | 1448 ms, 1314 MiB | 1902 ms, 339 MiB |
| mrlang, coils move | 1141 ms, 52 MiB | 938 ms, 1108 MiB | 1609 ms, 227 MiB |

The encoding's memory is mostly the full grid of samples it returns (628 MiB); with
`positions` the samples are the acquired lines only. The answers differ by at most 5e-7 with
coils that stay. With coils that move they differ by 1e-6, and the normal operator by 8e-4:
it is a Toeplitz one, whose NUFFT has a tolerance of 1e-3.

The coil maps themselves are not in these numbers: 628 MiB. As kernels of 24 they are
1.3 MiB, and it is faster, as the maps need not be fetched from memory: in two alternating
runs a normal operator took 485 and 418 ms against 890 and 609 with full maps, with the same
104 MiB added. Against the maps those kernels stand for the answers differ by 4e-7 (4 coils).
Kernels of 24 are not these simulated maps, which do not fade at the edges of the grid: 16 %
off. Kernels from NLINV have no such step.

Kernels are now used without making any map. A coil with `my` frequencies along y turns the
image's spectrum into its own row by a sum over `my` of its values, so the image goes to its
spectrum once a shot, whatever the number of coils, and a coil takes `rows x my` products
each way: 648 in place of the 10368 (col32, kernels of 24) that its map alone takes, before
the transform onto the rows. On the CPU, where positions w and -w had shared those products
already, a normal operator of one shot without its passes went from 34 to 29 ms and from 43 to
35 (two alternating runs, 12 coils), the whole one from 491 to 489 and from 778 to 610 ms: there
the passes take most of the time. On the card it has not been timed yet; the rows for kernels
in the table below are from before.

## On a card

The five shears are the general passes ([passes.md](passes.md)), also with a basis or a phase,
and for the change with a pose or the gradient by it (`runtime/cuda/lines/pair.cuh`). Until
December 2026 a kernel of their own ran them (`turns.cuh`), whose times stand below. A shear reads and writes the volume once: transform, phase and transform
back are together. The first reads the image and the last adds to the result.

Those with a basis, a phase or a derivative were by hand before (`rigid.cu`). NVIDIA A40, 12
coils, by hand to the compiler's, ms; the memory
added is the same in every row, and the answers agree to 1e-6:

| | 32 x 432 x 496 | 192^3 |
|---|---|---|
| a rotation, 52 MiB added | 1.98 to 2.03 | 1.42 to 1.47 |
| its change with the pose, 157 MiB | 13.9 to 11.0 | 13.2 to 9.5 |
| the gradient by the pose, 209 MiB | 19.1 to 10.4 | 17.5 to 8.8 |
| three shots, normal, 157 MiB | 20.3 to 20.4 | 17.1 to 17.2 |
| with a basis, 315 MiB | 115 to 92 | 113 to 79 |
| with a phase, 157 MiB | 28.9 to 23.3 | 28.4 to 20.2 |
| with both, 315 MiB | 128 to 103 | 127 to 91 |
| with the gradient by the poses, 1518 MiB | 107 to 74 | 154 to 118 |
| the joint fit's normal, 209 MiB | 53.2 to 32.4 | 50.6 to 26.5 |
| the same with a basis, 367 MiB | 230 to 142 | 218 to 115 |

A whole joint fit went from 10.6 to 9.7 s, with 2435 MiB added and the same misfit
(`src/tests/bench_pose_kernels.py`).

What reads the lines is a kernel that the compiler writes too (`mri.lines`:
`runtime/cuda/lines/lined.cuh` on a processor, `acquired.cu` beside it on a card;
[rules-in-mlir.md](rules-in-mlir.md), "The lines themselves"). Until 2026-12-28 a card had
kernels by hand for them (`runtime/cuda/shots.cu`, after bartorch's `rows.cu`). They went when
the compiler's had their times and less memory. NVIDIA A40, the case below turned about all
axes, ms and the arrays added in MiB, by hand to the compiler's:

| coils | lines | normal | encoding | adjoint |
|---|---|---|---|---|
| 12 | regular | 25.3, 131 to 19.8, 105 | 14.2, 687 to 13.0, 687 | 18.4, 210 to 12.6, 163 |
| 32 | regular | 45.7, 131 to 33.0, 105 | 27.6, 1831 to 24.7, 1831 | 37.2, 340 to 23.3, 262 |
| 12 | random | 63.4, 243 to 51.5, 157 | 32.7 to 21.7 | 35.1 to 27.4 |
| 32 | random | 148, 243 to 117, 157 | 77.6 to 48.3 | 82.9 to 63.3 |
| 12, kernels of 24 | regular | 22.0, 131 to 17.8, 105 | 12.4 to 10.6 | 17.1 to 11.4 |
| 32, kernels of 24 | regular | 32.6, 131 to 28.3, 105 | 22.1 to 18.1 | 32.8 to 19.6 |
| 12, kernels of 24 | random | 103, 262 to 53.8, 105 | 32.9 to 23.0 | 36.3 to 36.4 |
| 32, kernels of 24 | random | 251, 262 to 123, 105 | 73.8 to 51.9 | 83.0, 524 to 87.8, 262 |

The last adjoint is 6 % slower, with half the memory. The arrays do not hold the work space
of the compiler's kernels, which the driver counts: 30 MiB in all for the normal of regular
lines with full maps, 198 and 204 for that of random lines with kernels. The answers agree
to 1.1e-6.

Against bartorch 0.0.55, on the A40, with the kernels by hand of that time; time, and memory
added at the peak:

| coils | | normal | encoding | adjoint |
|---|---|---|---|---|
| 12 | bartorch | 32.8 ms, 249 MiB | 25.4 ms, 1495 MiB | 21.5 ms, 344 MiB |
| 12 | mrlang | 24.0 ms, 131 MiB | 13.4 ms, 687 MiB | 18.5 ms, 210 MiB |
| 12 | bartorch, turned about all axes | 32.9 ms, 249 MiB | 25.4 ms, 1495 MiB | 21.6 ms, 344 MiB |
| 12 | mrlang, turned about all axes | 30.4 ms, 131 MiB | 16.6 ms, 687 MiB | 21.5 ms, 210 MiB |
| 32 | bartorch | 51.2 ms, 366 MiB | 49.7 ms, 3976 MiB | 38.1 ms, 732 MiB |
| 32 | mrlang | 44.6 ms, 131 MiB | 26.7 ms, 1831 MiB | 38.5 ms, 340 MiB |
| 12 | mrlang, kernels of 24 | 20.5 ms, 131 MiB | 11.5 ms, 687 MiB | 16.9 ms, 262 MiB |
| 32 | mrlang, kernels of 24 | 30.4 ms, 131 MiB | 20.7 ms, 1831 MiB | 33.2 ms, 392 MiB |
| 12 | mrlang, coils move | 47.7 ms, 52 MiB | 41.8 ms, 685 MiB | 73.3 ms, 110 MiB |

- A nod turns about one axis only, and mrlang leaves out the shears that do nothing.
  bartorch does not, which is why the rows turned about all axes are there.
- Full maps, not counted above, are 628 MiB for 12 coils and 1674 MiB for 32. Kernels of 24
  are 1.3 and 3.4 MiB. The normal is faster with them, because the image's spectrum along y
  is made once for all coils. Encoding and adjoint work in one and a half volumes there, and
  so do random lines with full maps; with half a volume the coils waited for one another
  (32 coils: 35.1 ms and 53.9 with 340 MiB). Random lines, 32 coils, full maps: 195 ms to 154
  and 188 to 146 for 24 MiB more; with kernels and four volumes 800 to 179 and 286 to 193.
  Regular lines with full maps gain at most 6 % and keep half a volume
  (measured with the kernels by hand).
- With 8 GB free on the card times and memory are the same.
- These times are for lines on a lattice, 27 rows a shot. Up to 32 rows come from one pass
  over the maps. Lines without order can need every row, and then the transform goes in two
  halves, with the coils' folded lines in memory between them. Before that a normal operator
  took 834 ms with three fifths of all lines at random (12 coils): the maps were read once for
  every 32 rows.
- The answers differ from bartorch's by at most 7e-7.

The joint fit as a whole solve on the A40, 3 Gauss-Newton steps of 40 iterations, 12 coils,
turned about all axes (`src/tests/bench_joint.py`):

| lines | | time | memory added | misfit |
|---|---|---|---|---|
| the scan's lattice | bartorch | 6.5 s | 2739 MiB | 0.0337 |
| the scan's lattice | mrlang | 5.0 s | 1322 MiB | 0.0327 |
| random | bartorch | 53.3 s | 10452 MiB | 0.0948 |
| random | mrlang | 12.4 s | 2411 MiB | 0.0948 |
| random | mrlang, `hold=False` | 13.8 s | 1783 MiB | |
| random, 8 GB free | bartorch | out of memory | | |
| random, 8 GB free | mrlang | 13.8 s | 1783 MiB | |
| random, 32 coils | bartorch | 140.2 s | 26977 MiB | 0.1002 |
| random, 32 coils | mrlang | 27.3 s | 3881 MiB | 0.1002 |

One normal of the joint fit on random lines takes 107 ms, 76 with known poses; before the
rewrite for many rows it took 865 and 834, and the fit 107 s.

What made the first version twice as slow as bartorch, for whoever writes such a kernel:
divisions of 64-bit indices and shifts in double precision in the phase; values of an odd
factor's transform in a thread's local memory (`Odd` has them in registers); one value of a
map at a time, so that every thread waited for each; and blocks whose threads did not share
the rows they had read.

## Inside a whole reconstruction

`src/tests/bench_motion_solves.py`, seconds and memory added at the peak, four cores, 12
coils, 16 x 216 x 248 (an image is 6.5 MiB), three fifths of the lines at random, 4 iterations
(ADMM: of 5 conjugate-gradient steps). "At rest" is the same `ShotSense` without motion:

| | at rest | known poses | poses learned too |
|---|---|---|---|
| conjugate gradients | 0.75 s, 34 MiB | 0.97 s, 36 MiB | |
| FISTA, l1 | 0.68 s, 28 MiB | 0.85 s, 30 MiB | |
| FISTA, wavelets | 0.70 s, 30 MiB | 0.81 s, 31 MiB | |
| FISTA, low rank | 0.70 s, 28 MiB | 0.92 s, 28 MiB | |
| ADMM, total variation | 3.19 s, 54 MiB | 4.29 s, 55 MiB | |
| ADMM, low rank | 2.06 s, 47 MiB | 3.16 s, 48 MiB | |
| unrolled proximal gradient and its gradient | 1.10 s, 79 MiB | 1.62 s, 88 MiB | 3.24 s, 131 MiB |
| unrolled ADMM, total variation | 6.92 s, 224 MiB | 8.79 s, 188 MiB | 14.34 s, 344 MiB |
| unrolled ADMM, a small network | 9.83 s, 205 MiB | 10.67 s, 212 MiB | 13.82 s, 234 MiB |

Motion costs its passes in every normal operator and next to no memory. What it does take
away: with poses, no axis is alike for all lines, so that a solve cannot be taken apart into
places along the readout as in `_places.py`.

On an A40, `bench_motion_solves.py --device cuda`: 12 coils, 32 x 432 x 496 (an image is 52
MiB), three fifths of the lines at random, 8 iterations:

| | at rest | known poses | poses learned too |
|---|---|---|---|
| conjugate gradients | 0.54 s, 419 MiB | 0.62 s, 419 MiB | |
| FISTA, l1 | 0.53 s, 366 MiB | 0.62 s, 366 MiB | |
| FISTA, wavelets | 0.54 s, 378 MiB | 0.63 s, 378 MiB | |
| FISTA, low rank | 0.57 s, 366 MiB | 0.65 s, 366 MiB | |
| ADMM, total variation | 2.71 s, 497 MiB | 3.11 s, 497 MiB | |
| ADMM, low rank | 1.80 s, 523 MiB | 2.15 s, 523 MiB | |
| unrolled proximal gradient and its gradient | 1.01 s, 575 MiB | 1.17 s, 575 MiB | 2.32 s, 1046 MiB |
| unrolled ADMM, total variation | 5.97 s, 1360 MiB | 6.83 s, 1360 MiB | 10.01 s, 1517 MiB |
| unrolled ADMM, a small network | 6.62 s, 666 MiB | 7.33 s, 666 MiB | 10.83 s, 1107 MiB |

The same volume from 8 shots of spokes (`--radial 8`), 8192 spokes in all:

| | at rest | known poses | poses learned too |
|---|---|---|---|
| FISTA, wavelets, coils stay | 2.79 s, 426 MiB | 3.00 s, 426 MiB | |
| unrolled proximal gradient, coils stay | 5.44 s, 623 MiB | 5.83 s, 623 MiB | 10.59 s, 1094 MiB |
| FISTA, wavelets, coils move | 0.65 s, 169 MiB | 0.64 s, 169 MiB | |
| unrolled proximal gradient, coils move | 1.16 s, 340 MiB | 1.16 s, 340 MiB | 3.32 s, 17380 MiB |
| unrolled ADMM, total variation, coils move | 6.55 s, 1073 MiB | 6.52 s, 1073 MiB | 10.77 s, 17301 MiB |
| unrolled ADMM, a small network, coils move | 8.56 s, 608 MiB | 8.50 s, 608 MiB | 12.76 s, 17309 MiB |

The 17 GB were a mistake: the gradient kept the samples of all coils in every iteration, as
the normal operator was written out as `A^H A`. Repaired, the three take 4.63 s and 2711 MiB,
11.84 and 3105, 13.83 and 2746; on four cores the first at a quarter of the size went from
7.1 s and 1173 MiB to 0.7 s and 244. Then a card began to take the correlation through its
NUFFT in four pieces of the image's size (`_TurnedNormal.HALVES`): 1852 MiB instead of 2695
for the first, 2246 instead of 3105 for the second, in the same time.

The gradient by the poses through `A.N` holds no lines either. A shot is `T^H M T` with only
`T` posed, so `Re <dN x, g> = Re <dT x, M T g> + Re <dT g, M T x>`, each with two volumes.
Before, a normal operator with poses to learn went through all lines and kept them for the
gradient: 8 steps of proximal gradient with 8 coils took 7.1 s and 739 MiB, now 5.5 s and 144.

With coils that move, the poses are in the positions of a NUFFT. There `Re <N x, g>` is
`sum_c conj((A x)_c) (A g)_c` over the samples, one smooth function of k: the spectrum of the
correlation of the coils' images, on a grid of twice the size. Its derivative by the positions
is three transforms onto the samples, however many coils there are; where that grid does not fit
an eighth of the free memory or there is a basis, it goes a coil at a time. The 3776 MiB above
were this grid. The function is real, so half of the grid says it all, and its spectrum is now made
in eight shifted grids of the image's size: 16 x 216 x 248 with 6 coils on four cores went from
0.70 s and 268 MiB to 0.55 and 112. Three unrolled steps
and their gradient, 10 x 144 x 165, 8 coils, 8 shots of 1024 spokes: 7.5 to 1.1 s.

In FISTA, ADMM and unrolled steps with spokes, motion adds no memory in either frame
(`bench_motion_solves.py --radial 8 --frame object`).

## Not done

- Poses from navigators.
