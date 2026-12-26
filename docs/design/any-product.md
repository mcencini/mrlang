# Kernels for any product, without a list of products

Written 2026-12-26; a trial (`bench/any_product/`), nothing in the library uses it yet.

## What is missing today

Of 200 random encodings, the normal operator of 115 is one kernel. The other 85:

| Why it is several kernels | encodings |
|---|---|
| frames or segments run one after another on purpose, or gridding was chosen | 40 |
| a real part at the image, run beside the kernel | 12 |
| `mri-emit-lines` has no rule for what stands beside the transform (alone or with the above) | 29 |
| the product is only not on the list of `tools/build_kernels.py` | 4 |

These products, with 35 protocols and with A and its adjoint, lack 60 different kernels:

- 40 have the transforms, axes and zero-filling of a kernel that exists. Only the weights
  beside them differ (maps, phases, patterns, real parts).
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

On a card: CARD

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

## Proposal

1. `mri-emit-lines` writes one table kernel for each of the 131 ways through the transforms
   instead of one kernel for each product. The run time fills the table from the product
   that the rules leave.
2. The planner takes it wherever a product would otherwise be cut between the coils' images.
   Factors at the image alone stay kernels of their own on a processor.
3. The kernels compiled for the most common products stay, where they are faster.
4. One more table kernel without a transform, for products of weights alone.
5. No compiler on the user's machine.

## Not done

Matrices (a basis, segments) as entries of the table: they are part of the 131 ways here.
Wavelets, wave encoding and shears beside new weights are counted but were not timed.
