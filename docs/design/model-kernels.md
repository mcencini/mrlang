# Kernels of the signal models: written by hand, or by the compiler

What a fit of a signal model runs, and which of it the compiler makes (2026-12-25).
Kernels leave once a generated one gives the same numbers in no more time and memory.

| By hand | What it does | By the compiler |
| --- | --- | --- |
| `series.*`, several images of one coil (`k_together`) | volumes: between the maps and the images around the encoding | **yes**, `mri-share-places`, below; in use where the models' library has it |
| `series.*`, all coils of an image (`k_images`, `k_gather`) | the same in 2-D | not yet: the pass needs a second axis of unknown size, the coils |
| `series.*`, few samples an image (`k_there`, `k_back`) | the same with the encoding of a spoke in the kernel | no: a transform along one axis and a sum along the other; on a card they take 0.5 to 0.7 of a convolution's time |
| `epg_adjoint*` | gradients by the sequence and the tissue, one sweep back | forward and derivatives are `mri.epg`; the sweep back would win no time (measured in rules-in-mlir.md), only code |
| `pools.h` | what an interval does to exchanging pools | made once for a train, small; held-by-formula kernels are `mri.epg`'s |
| `repeats.*` | balanced trains that repeat: a matrix a period | no; `mri.epg` plays every pulse |
| `pulse.*`, `trains.*` | design of pulses and trains | no; a solve on the host |
| `varpro.h` | fits voxel by voxel, between two calls of the model | no; a candidate for `mri-share-places`, as it is one pass over the voxels |

## One place at a time (`SharePlaces.cpp`)

A function marked `mri.places` has no transform in it: every place of the grid is worked
out alone.  The pass starts at the outputs and works out each number from those it is
made of, in one loop over the places.  Arrays given are read once a place and entry,
before the loop over the images if they are the same for all.  Arrays made on the way
are never held: `mri.decays` writes a model's derivative as its formula, `mri.series`
its images as the derivative times the maps in which the model is linear.  Axes of known
size are written out, so sums stay in registers.  A card's thread takes one place, a
processor as many as its registers have lanes.

Four images share most of what they read: at 192^3, 480 of 700 MB.  This is also why the
passes are not joined with the first and last pass of the transform, which takes an image
at a time: it would read those 480 MB for every image to save 230.

Checked against the kernels by hand: the same numbers to 1e-7, for 1 to 6 maps and four
kinds of derivative.  Registers of a card's thread 36 to 40, by hand 40 to 56.  On a
processor, 96^3, one thread, one image: 2.2 to 2.9 ms against 2.1 to 2.8, and with the
decay made in the pass 2.9 to 3.1 against 3.2 to 3.5.  Times on a card are to come.
