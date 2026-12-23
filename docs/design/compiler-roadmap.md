# Compiler roadmap

Where the compiler stands on 23 December 2026, read from the code, and what
would make it the centre of mrlang instead of one of its parts. Libraries
for the building blocks (FINUFFT and cuFINUFFT, oneMKL, cuFFT, DUCC0) stay.

## What decides the code that runs today

| Decision | Where it is taken | How |
| --- | --- | --- |
| Algebra: flattening products, adjoints of products, double adjoints | compiler, `MRIDialect.cpp` (3 rewrite patterns) | small rules |
| Fusing element-wise factors into the passes beside a transform | compiler, `LowerToLinalg.cpp` | general over any product |
| Reusing buffers, device placement, threads | compiler, `ReuseBuffers.cpp`, `DevicePasses.cpp` | general |
| Normal operator `A.H @ A` and its simplifications (mask times mask, mask and basis into one matrix per sample, Toeplitz, sets, shared coil loop) | Python, `_linop._product`, `_linop._subspace_kernel`, `NUFFT._toeplitz`, `_encodings._items_normal`, `_with_sets`, `_slices` | hand-written per case, before the compiler sees anything |
| Transforms fused through (line kernels) | compiler, `EmitLines.cpp` | one fixed shape: `left* [pad^H] fft^H middle fft [pad] right*` |
| Coil maps inside the gridding | Python, `_SenseNUFFT.match` in `_apply._plan`, and `runtime/cuda/nufft_sense.cu` | one fixed pair, card only |
| Which kernel a product maps to | Python, `_apply._plan` | exact text of the product, then longest runs the catalog holds |
| Sets or doubled grid, pairs, octet, lines, slabs, streams, segments together or apart | Python | fixed thresholds, below |

So the compiler proper is general for one transform at a time and for
element-wise work. Everything that makes MRI fast beyond that is decided in
Python by recognising a whole operator, or in a pass that recognises a whole
product.

## Still fused by hand, and why

| Code | Why it is by hand | Could the compiler write it |
| --- | --- | --- |
| Pair and octet kernels (`runtime/cuda/paired`, from bartorch) | the compiler could not fuse through a transform or share passes between sets | yes: `mri-emit-lines` writes the same five passes; never timed on a card |
| Coil maps in cuFINUFFT's deconvolution (`nufft_sense.cu`) | gridding is a library; its last pass is patched | only with gridding as an operator of the dialect; keep |
| Solver loops (`runtime/*/solvers`) | a loop over operators, not a kernel | fusing the vector updates of an iteration with the operator's last pass is a compiler job; later |
| Wavelet, low rank, EPG, pools | written as lowerings of their own ops (`mri.dwt`, `mri.epg`) or as C++ modules | they are building blocks; fusing neighbours into their first and last pass is the open part |
| Gather and scatter of `mr.Sampled` (`runtime/sampled.h`) | index tables | an `mri.gather` op would let masks and bases fuse into it; small |

## Whole shapes that should become rules that combine

1. **`mri-emit-lines` matches one product.** It should be three rules:
   `mri.fft` over several axes becomes one line transform per axis; an
   element-wise or per-line factor is absorbed by the line transform next to
   it (load, store, or middle); two line transforms along the same axis with
   only absorbed factors between them become one kernel. The fixed shape
   then falls out, and so do the cases it refuses today: forward or adjoint
   alone (`Sampling @ FFT @ Coils`, 124 catalog forms with one transform),
   transforms along inner axes (28), an unpacked matrix in the middle (14),
   wave encoding (a transform, a multiplication, a transform along other
   axes), and sums of such products sharing their outer passes.
2. **The normal operator is built in Python.** `A.H @ A` should reach the
   compiler as written, with rewrite rules there: `Sampling.H @ Sampling`
   is a diagonal; `Mix.H @ Diagonal @ Mix` is a packed matrix per sample;
   `NUFFT.H @ NUFFT` is a convolution on the zero-filled grid, or a sum of
   frequency sets; a sum of products that share factors on both ends is one
   loop over the shared part (sets inside the coil loop, items in one coil
   loop, segments in one coil loop). Today each of these is a Python
   function, some keyed on the names of an operator's factors
   (`mr.Segmented` over wave encoding looks for
   `["FFT", "Diagonal", "FFT", "Pad", "Coils"]`).
3. **Catalog lookup is by exact text.** Canonical forms exist, but a
   product outside the catalog falls back to pieces. With rules instead of
   whole shapes the catalog can hold fused *passes* (a load with these
   factors, a middle with those) and a product is assembled from them, so
   the number of kernels stops growing with every acquisition (1,556 per
   device now, 35.6 MiB for the card).
4. **Slabs are planned in Python around a finished kernel.** The split axis
   and the loop over coils or items should be an op (`mri.each`) so the
   compiler can hoist what does not depend on the loop (shared passes,
   functions) and choose the loop order.

## Thresholds that should be a cost model

Each of these is a constant set from one or two measurements, most on the
RTX 4060 or on a 4-core cloud CPU:

| Choice | Constant today |
| --- | --- |
| whole or in slabs; slab size | `_stream.WHOLE_UP_TO` 32 MiB, `SLAB_TARGET` 16 MiB |
| doubled grid or frequency sets | `NUFFT._by_sets`: card and 1-D or 2-D and a tenth of the budget |
| pairs, octet | function fits a quarter or half of the budget; fixed lengths |
| line kernels or cuFFT kernels | `MRLANG_LINES=1`, off by default |
| segments in one coil loop | `SEGMENTS_TOGETHER` 1 MiB, `SEGMENTS_FROM` (0.9, 0.2) |
| items in one coil loop | `_ITEMS_TOGETHER`: 2-D only |
| Cartesian normal over varying axes only | `SKIP_CONSTANT_AXES` off |
| zero-filled length | 2^k or 3 2^k within an eighth, else an odd factor |
| compressing the function to where samples reach | follows `low_memory` |

One model can replace them. For each candidate schedule it counts what
the measurements keep pointing at: passes over a volume and the bytes each
moves (the CPU results follow this almost alone: sets at image size beat
the zero-filled grid), transform stages and their length, kernel launches
(what bounds 2-D on a card), and peak bytes against the budget. A device
is four numbers: memory bandwidth, cache or shared-memory size, launch
cost, transform throughput. They are measured once per machine by a
one-second probe and cached, with the present constants as the fallback.
`plan()` then prints the candidates and their estimated costs, so a wrong
choice is visible.

## Order

1. **Line transforms as rules (item 1).** It is the largest speed lever
   found so far (3 to 4 times on the card for 3-D), it is where the
   compiler is least general, and the host emulation checks it without a
   card. First step: forward and adjoint alone, through the same passes.
2. **The cost model with pass and byte counts**, first only reporting
   beside the present thresholds, so the two can be compared on every
   machine a tester runs before the model decides anything.
3. **Normal-operator rules in the compiler (item 2)**, starting with the
   sums that share both ends, which removes the Python special cases of
   segments, items and sets.
4. **Catalog of passes (item 3)**, once 1 and 3 make it possible.
5. `mri.each` and loop hoisting; fusing solver updates.

What needs the card before it can be trusted: every default that picks a
line kernel, and the device numbers of the cost model.
