# An image as a small network of the place

`mr.INR(shape)` is a nonlinear operator from the numbers of a small network to an image:
an implicit neural representation.  A reconstruction finds those numbers from the samples,

    G = mr.INR((128, 128, 128), scale=...)
    theta = mr.adam(mr.Misfit(A @ G, y), G.start(), step=3e-2, iters=200)
    x = G(theta)

and nothing is trained beforehand.  For MRI it is a prior: the network makes smooth parts
and sharp edges sooner than noise and streaks.

## What it computes

The network is that of Mueller et al. (hash encoding, 2022).  Numbers ("features") sit at
the nodes of eight grids, of 4 cells along an axis to one cell a voxel.  At a voxel each
grid is interpolated from its eight nodes nearby, and the results go through two layers of
32 units to the real and the imaginary part.  A grid with more nodes than the table is long
shares its entries between nodes by a hash.

`runtime/inr.h` and `runtime/cpu/inr.cpp` make the image and its gradient in C++.  They
use that a reconstruction asks for every voxel, where the usual code takes places at random:

- **An axis at a time.**  The nodes around a slice are read and interpolated along z once,
  those around a line then along y, and only then its voxels along x.  It is the same sum as
  over eight nodes a voxel, as a separable interpolation in a gridding is.
- **Eight nodes in a cache line.**  Neighbours along x share a hash, so a line of memory
  serves eight of them.
- **Nothing is kept.**  The gradient makes the activations of 64 voxels again and goes
  straight back through them.  PyTorch keeps those of all voxels, and where each of their
  nodes was.
- **One matrix product** serves the layers, their gradients and those of their weights.

The encoding stays apart: a step makes the image `x`, takes `A.N x - A^H y` with whatever
kernel is best for the scan, and gives that to the gradient.  No step transforms to the
samples.  Threads add to the shared tables atomically, so the last digits of a gradient
depend on their order; the image's do not.

### On a card

`runtime/cuda/inr.cu`: a block takes 8 x 8 x 4 voxels, a thread a voxel.

- The nodes around the tile are read once into shared memory; a thread interpolates its
  own from there.
- A voxel's values in all layers stay in its thread's registers, 187 of them.  The weights
  lie in constant memory, where a multiply-add takes its factor without a load, and the
  loops over units are written out so that it can.  One network's weights are there at a
  time; the next launch waits on the card, not the program, for the last that reads them.
- The gradient of a layer's weights is a sum over voxels: inputs and slopes go through
  shared memory, 64 KiB, and each thread sums four weights at a time over the tile.
- Compiled for up to 16 and up to 32 inputs, one or two layers of 32 and 1 to 4 channels.

## Against PyTorch

`bench/inr.py`, 3-D radial, 6 coils, one volume, 4 cores.  In PyTorch the network is written
as one would there (`src/tests/inr_torch.py`), and the encoding's normal operator is a
multiplication on the doubled grid, a coil at a time.  Image and gradient agree to 1e-5.

| 128^3, a step of Adam | mrlang | PyTorch |
|---|---|---|
| time | 0.44 s | 5.08 s |
| of that, the network there and back | 0.25 s | 3.9 s |
| memory added at the peak | 98 MiB | 4310 MiB |

## The image

`bench/inr.py image 128`: Shepp and Logan's head with small balls in it and a smooth phase,
n^2/4 = 4096 spokes (about an eighth of what the sphere asks for), complex noise of 1 % of
the samples' size.  Every method at the best of the weights tried, 200 iterations, or 40
of 5 for total variation; error against the known image, 4 cores.

| | error | time |
|---|---|---|
| conjugate gradients, l2 | 22.0 % | 43 s |
| wavelets, FISTA | 25.5 % | 40 s |
| wavelets, samples weighted | 14.3 % | 44 s |
| total variation, ADMM, samples weighted | 7.6 % | 45 s |
| `mr.INR`, samples weighted | 8.9 % | 91 s |

- "Weighted": the misfit counts a sample by its distance from the centre of k-space squared,
  the part of k-space it stands for.  Descent needs it: without, at 64^3 the network was at
  20 % after 400 steps, with it at 10 % after 200.
- The step falls to a thirtieth of 3e-2 by the end, as Adam's do not get smaller by
  themselves.
- The object is flat between edges, which is just what total variation assumes.  That the
  network comes near it without being told so is a good sign and no more: the network's
  settings are those tried first, one object and one noise were used, and no measured data.

## Not done

- Times on a card.  `runtime/cuda/inr.cu` is written and tested on a processor with a
  thread a lane, not yet run on a card.  By count, 256^3, two layers of 32: 9.6e3 operations
  a voxel for a step, 1.6e11 in all, 8 ms at an A40's best rate, some 13 with the sums over
  voxels that go through shared memory, and about 20 bytes a voxel of the tables each way.
- The image made inside the encoding's first pass, and the gradient taken in its last, so
  that neither lies in memory.
- Losses other than least squares, and coefficients of a subspace on real cases (`channels`
  makes them, tests cover it).
- The derivative along the unknowns (`J`, for Gauss-Newton): only `J.H` exists.
