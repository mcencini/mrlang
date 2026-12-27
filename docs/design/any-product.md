# Kernels for any product, without a list of products

Written 2026-12-26.  What was built of it: the last section.  The trial of table kernels
is on claude/project-thread-pt3gmc (commit 30889241), nothing uses it.

## What is missing today

Of 200 random encodings, the normal operator of 115 is one kernel. The other 85:

| Why it is several kernels | encodings |
|---|---|
| frames or segments run one after another on purpose, or gridding was chosen | 40 |
| a real part at the image, run beside the kernel | 12 |
| `mri-emit-lines` has no rule for what stands beside the transform (alone or with the above) | 29 |
| the product is only not on the list of `tools/build_kernels.py` | 4 |

These products, with 35 protocols and with A and its adjoint, lack 60 different kernels:

- 40 have the transforms and zero-filling, in the same order, of a kernel that exists. The
  weights beside them differ (maps, phases, patterns, real parts), or an axis.
- 19 have no transform at all, such as a phase times the maps.
- 1 needs passes that no kernel has (zero-filling around a centred 2-D transform with a basis
  on both sides).

The list holds 891 line kernels of 316 kinds of product. Without weights and real parts
131 kinds are left. So the list grows with the weights, not with the transforms.

## The trial: factors read from a table

One kernel for each way to go through the transforms. What it multiplies by in its first,
middle and last pass is a table that is read at run time: up to four factors in each place.
The passes are those of `lines.cuh`, unchanged. A real part is one more kind of factor, so
products that have no rule today run as well.

Four cores, AVX-512, smallest of several runs in ms. "Today" is what mrlang picks now,
"compiled" a kernel written for that product, "table" the one kernel for all. The images
agree to 4e-7.

| | today | compiled | table |
|---|---|---|---|
| 256^2, 12 coils, normal operator | 1.38 | 1.31 | 1.39 |
| with a phase | 1.36 | 1.32 | 1.39 |
| with a weight at the samples | 3.78 | 1.95 | 2.02 |
| 192^3, 8 coils, normal operator | 215 | 222 | 257 |
| with a phase | 244 | 268 | 280 |
| with a real part and a phase | 239 | no rule | 328 |
| with a weight at the samples | 362 | 260 | 280 |
| with a phase and a weight there | 347 | 284 | 295 |

Memory that a call adds to its operands, 192^3, 8 coils: 58 MiB for "compiled" and "table"
alike. Today 280 MiB for the normal operator and 660 to 710 MiB with a weight at the
samples, as the images of all coils are written out between two kernels.

So on a processor:

- A product that is cut BETWEEN the coils' images costs 1.2 to 2.4 times the time and 12
  times the memory. This is what a missing kernel really costs, and the table repairs it.
- A product that is cut at the IMAGE (a phase, a real part) loses nothing. It is better left
  as three kernels: the table was up to half slower there (two weights on 192^3: 253 against 381 ms).
- The table is 0 to 13 % behind a compiled kernel on flat images and 4 to 17 % on volumes.

On an A40 (run any-product-3, commit 30889241, one round of 15 runs, smallest in ms; images
agree to 5e-7):

| | today | compiled | table |
|---|---|---|---|
| 256^2, 12 coils, normal operator | 0.15 | 0.21 | 0.32 |
| 320^2, 32 coils, normal operator | 0.68 | 0.63 | 0.80 |
| with a weight at the samples | 0.93 | 0.64 | 0.83 |
| 192^3, 8 coils, normal operator | 13.5 | 13.7 | 16.1 |
| with a phase | 14.2 | 15.7 | 18.5 |
| with two weights at the image | 14.9 | 18.2 | 20.9 |
| with a real part and a phase | 14.5 | no rule | 18.6 |
| with a phase, pattern of whole lines | 7.9 | 15.8 | 19.1 |
| with a weight at the samples | 20.6 | 14.5 | 16.4 |
| with a phase and a weight there | 21.0 | 16.3 | 19.5 |

PyTorch's peak of "today" at 192^3 goes from 54 MiB (normal operator) to 162 and 216 MiB with
a weight at the samples. What "compiled" and "table" hold there was not measured. The same
picture as on a processor, and clearer:

- The table costs 13 to 39 % against a compiled kernel (more on 256^2): it is no general
  replacement for the compiled kernels.
- Weights at the image are better in kernels of their own than in the product's kernel.
- Only a cut between the coils' images is worth a repair.

## The cheaper repair: multiply neighbouring weights once

Three weights that stand side by side at the samples (pattern, weight, pattern) are one
weight. Multiplied before the first call, the product is one that the list has. Four cores,
a real weight at the samples, smallest in ms, same images bit for bit:

| | today | multiplied before |
|---|---|---|
| 256^2, 12 coils | 1.65 | 1.19 |
| 128^3, 8 coils | 88.9 | 47.8 |
| 192^3, 8 coils | 322 | 206 |
| 192^3 with a phase | 334 | 211 |

It costs one array of the image's size (27 MiB at 192^3) and 27 ms once, and saves the
images of all coils. It must not be done for weights that are learned, or it has to be
done again after each change. A complex weight needs one more entry in the list.

## Size

Packed as in the wheel (PTX, xz): a table kernel for volumes 145 KB against 68 KB for one
compiled kernel, for flat images 606 against 180 KB. Kernels share much of their code once
packed together (891 take 17.6 MiB, 20 KB each). With the same sharing 131 table kernels
would take 6 to 22 MB, an estimate. On a processor one is 640 KB before packing against
40 to 57 KB.

## Compiling once on the user's machine

- Card. NVIDIA's run-time compiler and linker come with PyTorch's CUDA wheels (torch 2.6
  to 2.16 require `nvrtc` and `nvjitlink` from PyPI). A kernel's code for one kind of length takes 3.5
  to 5.5 s to compile for an A40 (cudafe++, cicc and ptxas of nvcc 12.6 on one cloud core).
  mrlang's sources do not compile with it as they are: it has no standard headers and
  takes no host code. It works on NVIDIA alone.
- Processor. The compiler's plain kernels (no passes in cache) take 0.2 to 0.5 s each, and
  all 60 missing products compile that way. LLVM and MLIR would have to be shipped: 187 MB,
  39 MB packed, for every platform. The fast line kernels are C++ and would need a C++
  compiler as well.

## What the 41 missing products with a transform need

| | products |
|---|---|
| weights and real parts at the outer ends in kernels of their own; the rest is on the list | 30 |
| a kernel with the same factors in the same places, other types or axes | 4 |
| wave encoding with a basis: on the list as well once a phase at the outer end is apart | 6 |
| new passes: zero-filling with bases on both sides | 1 |

At the image such an end costs one short pass (5 % on the A40 at 192^3). At the samples of A
or its adjoint it runs over the coils' data, which are in memory anyway there.

## Proposal

1. A rule in `NormalRules.cpp`: fixed weights side by side become one weight.
2. A rule or the planner: weights and real parts at the image's end stay outside the
   kernel. After both, a product is one of a finite set, whatever the user writes: a way
   through the transforms (131 today) with at most one weight in each place.
3. The list of `tools/build_kernels.py` is made from that set, not written by hand: every
   way with every type of weight in each place. The 11 products of the last two rows
   are the first to add.
4. The random encodings test it: none may be cut between the coils' images, unless the
   cost model chose so. New ones each time.
5. The table kernels only as a net below that, if the random encodings still find gaps.
6. No compiler on the user's machine.

## What was built

`tools/every_weight.py` completes the list (points 1 and 3; the rules are
`NormalRules.cpp`'s). `tools/build_kernels.py` writes each way through the transforms once,
and `completed` adds maps as complex64 and bfloat16 pairs, shared or one an image, a pattern
or function for all images or one each, a complex weight between plain transforms, real and
complex matrices. From 2022 products to 2449, none lost; 895 line kernels to 1177.

The 282 new line kernels do not make the wheel larger: `tools/pack_library.py` lets xz look
back 128 MiB in place of 8, as kernels repeat each other's code far apart. Today's
lines_cuda.so goes from 19.5 to 14.8 MB; old and new kernels one after the other take 23.7 MB
(36.1 before), less when they are built into one library, which was not done here.

`bench/any_product/weights.py` times four products that the older list cut. A40, 8 coils,
128 along each axis, smallest of 15 runs and PyTorch's peak over the operands (what a kernel
keeps for itself is not in it); two rounds agree within 0.03 ms, images to 4e-7:

| | older list | generated list |
|---|---|---|
| volume, complex weight | 5.73 ms, 48 MiB | 2.86 ms, 16 MiB |
| 4 volumes, maps each, one pattern | 29.0 ms, 192 MiB | 10.4 ms, 64 MiB |
| 4 volumes, maps each, a pattern each | 29.0 ms, 192 MiB | 10.4 ms, 64 MiB |
| 32 planes, maps each, complex weight | 0.93 ms, 64 MiB | 0.37 ms, 4 MiB |

The elementary catalogue also completes the real and complex shape-preserving
pointwise forms whose singleton axes stay in their weights (the small arrays
made by `_wave._along`, for example). It enumerates the broadcast layouts at
the ranks already supported by the elementary kernels, including the adjoints.
This closes missing forms when singleton spatial dimensions make a wave's
phase or mask sparse along several axes (random seeds 410290 and 450175),
without expanding the weights into a full image or asking the user to compile.
It does not yet fuse those split products: that is the work of the passes.

## Diagonal weights along acquired Cartesian readouts

`CarryWeights` also applies when a real, coil-independent sample diagonal
varies along the readout. For each reached place and readout point the
function on the grid is the upper triangle of
`K[i,j] = sum(e at p) |w[e]|^2 d[e,x] conj(B[e,i]) B[e,j]`.
The shared processor/card implementation in `runtime/sampled.h` reads
the original weights by strides and sums the existing CSR entries, including
repeated samples but not padded entries. It never writes a coil-sized
intermediate nor a broadcast array of sample weights. The processor cost
function in `runtime/cpu/sampled.cpp` compares dense storage, packed
storage with an index per voxel, conversion scratch and the memory of
the explicit coil grid. It declines the rewrite if its construction
would exceed the working-memory budget or the explicit grid's size.
Coil-dependent weights still stay outside this rule. The existing
readout-invariant function stays compact; it need not store the same
matrix at every readout point.

`bench/readout_weights.py` compares the original (explicit) and carried
normal, including setup, normal and CG, with peak memory. This rule
removes one cause of Cartesian cuts, not the general cross-term problem
of a multi-segment normal.

### A size-one spatial extent versus a series axis

The encoding interface knows which axes make up the spatial grid and passes
that fact to the coil-map descriptor. The shared-map ABI has a static `1`
along a series axis, even for one frame, but an ordinary dynamic extent along
a spatial axis, even for one plane. Inferring the distinction from a size of
one alone misses kernels in both directions. The original catalogs handle
these shapes without a new product entry: no maps need to be copied or
expanded where the geometry and weight layout are unchanged.


## Native NUFFT: maps as a contraction, not a catalog of products

The existing FINUFFT image/grid passes (`runtime/cpu/nufft.cpp`) and cuFFT
load/store callbacks (`runtime/cuda/nufft_fine.cuh`) can consume a voxelwise
matrix with a coil stride, an input-set stride, and the input image's set
stride. Selecting a basis coefficient changes only the base pointers. The
forward loads the sum over input sets, and the adjoint stores the conjugate
contraction into each set. `runtime/common/nufft_maps.h` also reads the stored
bfloat16 pairs directly, as `lines/lines.cuh::pair_of` does, without widening
an array. No extra coil image or expanded coefficient map bank is needed.

Only dense spatial tails are admitted. The legacy shared-map route (including
the compiled 3-D grid where supported) remains available; the general native
route keeps the existing fine-grid batching/workspace model. Several coils
in one adjoint batch use the voxel-owned store pass instead of racing in the
cuFFT store callback; a single coil can still write through the callback.
Recorded derivatives of the new map layouts follow the original factors, not
the specialized shared-map gradient. This is coverage of the native map
boundary, not a claim that every remaining transform-product cut or gradient
is fused. The changed NUFFT ABI requires rebuilding the native module before
running full-reference tests. The A40 must establish whether the new native
route pays relative to the prior path (time, memory, and accuracy), including
under a tight memory budget.
