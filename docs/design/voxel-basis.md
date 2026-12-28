# A phase, or known time courses, of every voxel beside a basis

With a temporal basis `B` the image of frame `t` is `sum_k B_tk c_k(r)`. A field turns it
by `exp(2 pi i f(r) t)`, a breath or a drift multiplies it by a course of its own: then
every voxel has a basis `B_tk(r)`. Without a form of its own this ran as one encoding for
every segment of the field, or for every frame. Code: `src/mrlang/_voxel_basis.py`; the
matrix of a voxel is a `Blend` (`_linop.py`), which the compiler's passes take
([passes.md](passes.md)). Tests: `src/tests/test_voxel_basis.py`.

## One basis for all voxels, and a matrix for each

The bases of all voxels lie close to a few functions of time `U_tj`, so that

    B_tk(r) = sum_j U_tj D_jk(r),    A = Sense(..., basis=U) @ D

and `A.N = D.H @ Sense(..., basis=U).N @ D`. The middle is the normal operator that the
language has for any basis, sampling, trajectory and kind of maps: it never forms the
frames, and there are `J` images where `K` coefficients times `L` segments would be `K L`.

`U` holds the fewest functions that keep every number of the signals within the tolerance:
eigenvectors of the covariance of `exp(2 pi i f t) B_tk` over the fields between the
extremes. For a real `B` and fields as far above the middle as below, that covariance is
real, so `U` is real but for the phase of the middle, which cancels in the normal operator.
Its functions stay real, half the memory of complex ones.

Where `J` would be three quarters of the frames or more, the frames are encoded as they
are.

## Memory

`D` is `J K` complex images. It is not stored. For a field it is a function of one real
number, and the passes have it at a few hundred fields and takes a cubic through the four
nearest: a real image and some 100 KiB. The distance between them follows from the error of
a cubic, `0.0234 (turn)^4`, for a tenth of the tolerance. For courses that are a sum
`sum_l b_l(t) c_l(r)` it is the sum of `L` matrices times the images `c_l`, which are the
ones that were given.

## What it serves

- `mr.FieldCorrected(E, field, times)` where `E` has a basis over the frames and the times
  are those of the frames, `(frames, 1, ...)`: a field over echoes, for T2* or a
  spectrum in a subspace (SPICE).
- `mr.Segmented(E, b, c)` with `b` over the frames alone: known courses, as a drift or a
  breath in a functional series. A full series of phases becomes `b` and `c` by its
  singular vectors.
- A course that is the same everywhere needs none of this: it is one more row of the
  basis.

Times that change within a readout are segments as before.

## Processor

Normal operator, four threads with AVX-512, 8 coils, field between about -60 and 100 Hz, 48
echoes 1 ms apart and 4 coefficients, or 8 echoes 3 ms apart and 3. Memory is the peak
beside maps, field and image, with what the operator keeps
(`src/tests/bench_voxel_basis.py`).

| | without the field | a matrix a voxel | before |
|---|---|---|---|
| spokes, 256², 48 echoes, J 16 | 16 ms, 50 MiB | 134 ms, 187 MiB | 1.12 s, 118 MiB |
| lines, 256², 48 echoes, J 16 | 5 ms, 10 MiB | 34 ms, 181 MiB | 2.30 s, 689 MiB |
| samples on the grid, 128 x 160 x 160, 48 echoes, J 16 | 0.55 s, 309 MiB | 3.4 s, 1857 MiB | 28 s, 3064 MiB |
| the same, 8 echoes, J 8 | 0.41 s, 835 MiB | 1.35 s, 778 MiB | 15 s, 1391 MiB |

Spokes take more memory than their segments one by one: the normal operator holds a
function for each of 136 pairs. The `J` images in front of and behind the middle are
written out; a kernel that made them inside the loop over the coils would save them.

The matrices were first made by a kernel of their own. With the compiler's passes in its
place, between the kernels of the encoding, the times and the memory above stay, within what
the machine varies from run to run.

## Card

An A40:

| | without the field | a matrix a voxel | before |
|---|---|---|---|
| spokes, 256², 48 echoes | 0.7 ms, 18 MiB | 18.0 ms, 145 MiB | 34.0 ms, 85 MiB |
| lines, 256², 48 echoes | 0.2 ms, 2 MiB | 4.4 ms, 86 MiB | 79 ms, 450 MiB |
| samples on the grid, 48 echoes | 22 ms, 163 MiB | 196 ms, 1499 MiB | 944 ms, 3051 MiB |
| the same, 8 echoes | 18 ms, 117 MiB | 48 ms, 607 MiB | 407 ms, 1396 MiB |

Spokes gain least. For them the compiler takes passes for the whole normal operator, for the
others the kernels of its parts. Forced to passes, the grid's samples need half the memory,
799 MiB in 230 ms and 282 MiB in 50 ms, and the lines 2.4 MiB in 6.3 ms.

The matrices alone, 4 to 16 images of 128 x 160 x 160: 9.7 ms, and 20.0 with the kernel of
their own that was there first; back 10.3 and 11.2 ms.
