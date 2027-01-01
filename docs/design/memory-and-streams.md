# Memory, slabs and streams

## Principle

mrlang is built as if hardware were scarce (Matteo, 2026-12-22: "optimize like
we're in the 60s ... something that is built to run in hardware scarcity will
likely perform extremely well even when powerful hardware is available").
Three rules follow.

1. **Efficient use of memory and streams is the default, not an option.** The
   planner decides slabs, streams and placement from what is free when an
   operator is applied. Manual control exists for those who want it
   (`mr.memory`), and `plan()` always says what was chosen and why.
2. **All hardware keeps headroom.** The planner never plans for more than a
   share of what the program can have (80% by default; `headroom=0.2`). This holds for
   device memory, page-locked host memory and, later, threads.
3. **Every operator form declares how it splits.** Whatever is added (sums,
   stacks, signal models, denoisers, the NUFFT) says along which axis it can
   be applied piecewise, or it runs whole and the plan says so.

## What exists (`src/mrlang/_stream.py`)

- **Split.** An operator is `post @ core @ pre` where `core` never mixes one
  leading axis (the coils). A factor declares this in `_restrict` (built-in
  classes) or with a `_split(present)` method. The slab operator is the same
  form as the whole one on sliced weights, so it is the same precompiled
  kernel: nothing is compiled per slab size.
- **Four shapes of core.** Shared input and summed output (a normal operator:
  the bank of coil maps is walked, the image stays), shared input and stacked
  output (forward), sliced input and summed output (adjoint), sliced both ways
  (k-space to k-space).
- **Placement.** Weights that carry the axis may stay in host memory; so may
  inputs and outputs that carry it, with `mr.memory(device="cuda")`. Results
  return to where the input is.
- **Dual stream.** Host arrays cross a slab at a time into two staging buffers
  on a second stream. The copy of slab `k + 1` is issued before the kernel of
  slab `k` and ordered against it with events, not synchronisation: the main
  stream waits for the copy's event, the copy stream waits for the event that
  frees its buffer. This needs page-locked host memory (`mr.pin`); with
  pageable memory the transfers are in order but do not overlap, and the plan
  says so.
- **Budget.** `free - headroom x (free + own)`, capped by `budget=` or
  `MRLANG_MEMORY_BUDGET`, with `own` what PyTorch has handed out on the card. It
  was `free x (1 - headroom)`: plans that follow one another (a Toeplitz function, a
  solver's arrays, the operator, a denoiser) then each left 20 % of a rest, and 5 to
  17 % of an 8 GB card in the end. Where the arrays there leave less than the
  headroom, half of the rest is planned with. Expected working memory per slab entry is two
  arrays of the largest intermediate plus the staging buffers; the largest
  slab that fits is used. On a card, an operator whose largest intermediate
  is above 64 MiB runs in slabs of about 16 MiB even when it would fit whole:
  on an RTX 4060 that was 1.4 to 1.8 times faster at 48 coils of 512 x 512,
  with 32 MiB of working memory in place of 192.
- **Page-locking in place.** `mr.pin(t)` registers the memory of `t` with the
  driver where it is (the way bartorch does) and releases it when `t` is
  collected; a page-locked copy is the fallback. On the RTX 4060 laptop:
  6 to 19 ms for 96 MiB against 108 ms for the copy, and transfers at the
  same 11 GB/s.
  Weights an operator streams from the host are page-locked this way
  without being asked (bartorch does the same for the function it streams,
  `src/csrc/substitute/nufft_finufft.c`); `streams=1` leaves them alone.
- **Solvers share the budget.** Each solver declares its vectors
  (`mr.reserve(like, vectors)`: four for conjugate gradients); they come out
  of the budget of every operator applied inside, `budget=` included. Free
  memory is read once when the outermost solver starts and each operator is
  planned once for the iteration, so the plan cannot drift between
  iterations and planning costs nothing per application.
- **Lending a solver's working memory.** The list of operations marks the
  places that hold nothing while a prior is called back to Python
  (`runtime/common/list.h`). Since a prior's scratch can lie over the solver's
  vectors, `Pool.lent` in `_native.py` lends the backing allocation only when
  every view of it is idle, makes its memory once again at the end, and
  refreshes all the current pointers, including offsets into that allocation.
  Resizing separate views would resize the same allocation multiple times.
- **The NUFFT splits over coils.** A slab is a transform of fewer coils with
  the same trajectory; the slab size divides the coil count so that the
  library's plan is made once.

### A series, an image after the other

Slabs are of coils. Where every image of a series has a pattern of its own, a slab holds the
images of its coils for the whole series: four coils of 9 volumes are 36 of them. On a
processor the normal operator and the adjoint of such a series therefore go an image at a
time (`_items.apart`), from 2^21 points of one image on, counted over all coils
(`cost::series_apart`). Smaller images, and maps made from k-space kernels, stay together. The
encoding itself does too: its samples are most of what it takes.

Four cores, 9 volumes of 96 x 128 x 128, 8 coils, medians of three; the images are the same to
the last bit:

| | together | an image at a time |
| --- | --- | --- |
| normal operator | 600 ms, 701 MiB | 381 ms, 107 MiB |
| adjoint | 390 ms, 701 MiB | 435 ms, 203 MiB |
| `fista`, wavelets joint over the series, 5 iterations | 2.7 s, 942 MiB | 1.9 s, 348 MiB |
| `admm`, total variation along the series, 3 x 4 iterations | 9.3 s, 1079 MiB | 6.6 s, 533 MiB |

### A product on its own, a few places at a time

Where the pattern is alike along the readout, a solve has all its arrays with that axis in
front, and its products are planes that stay in a core's cache (`_layout.py`). A product that
a step of a network or a loop in PyTorch asks for has no such solve around it. On a processor
it goes a few places after others all the same (`_places.alone`; the loop is `each` in
`runtime/solvers.h`): the maps and the image of these places are brought into arrays that all
operators share, 16 MiB of maps at most but a place for each thread (`cost::alone_at_once`),
and the answer is written, or added, where it belongs. A solver whose arrays stay as they
lie, as with a prior of one's own, takes its products so where there are coefficients.
One encoding goes this way by the general passes (`places` in [passes.md](passes.md)), which
need no such arrays: 128 x 256^2 with maps from kernels of 16^3 took 119 ms and works in 2 MiB,
148 ms and 20 MiB before. The loop here is for sums of several encodings.

Four cores, 8 coils, first the volume as it lies:

| | as it lies | a few places at a time |
| --- | --- | --- |
| 160^3 | 89 ms | 47 ms |
| rank 4, 48 x 96^2 | 46 ms, 14 MiB | 16 ms, under 1 MiB |
| rank 4, 64 x 192^2, bfloat16 maps | 301 ms, 322 MiB | 112 ms, under 1 MiB |
| the same, maps as k-space kernels | 315 ms, 564 MiB | 125 ms, under 1 MiB |
| two shots with a phase each, 96 x 128^2 | 66 ms, 95 MiB | 38 ms, 16 MiB |
| rank 4, 48 x 96^2, `fista`, a prior of one's own, 8 iterations | 463 ms | 173 ms |

`MRLANG_PLACES=0` leaves every product as it lies.

### Which of a solver's arrays wait on the host

Conjugate gradients hold x, r, p and q on the card, and x, then r, wait in page-locked host
memory where the four do not fit beside what the operator needs.  That need was taken to be
two arrays of the solver.  It is far less where samples are gridded back and forth: one
fine grid, a coil's samples and a coil map, whatever the rank (`_stream.needed`; other
operators still count as two).  A40, `cg-radial-192x192x192-c6-r4-k24-in1G`, round b8d3a81f,
arrays of 216 MiB; for the operator 162 MiB were measured, 215 are counted and 432 were:

| arrays on the host | ms an iteration | peak, MiB |
|---|---|---|
| 2, as before | 157.9 | 594 |
| 1, as now | 138.3 | 810 |
| 0, over the budget of 1024 | 127.9 | 1026 |

Gridding is the right choice there: the convolution, its function in parts, takes 390 ms.
Of the 158 ms, spreading and gathering take 63, the transforms 51, the solver's passes 31
(4 where nothing waits on the host).  Spreading all coefficients of a coil together would
evaluate the kernel once and not four times, a fifth of the arithmetic at most, but needs
four grids in memory and four boxes in a block's shared memory: not tried.

## Where each part comes from

Checked against bartorch (`pulserver/bartorch` at f1f90a5) on 2026-12-22,
after a two-stream ordering bug that bartorch's code already guarded against.

| Part | Reference | State here |
|---|---|---|
| Copy stream of the operator's own, two slots, "filled" and "freed" events | `struct bartorch_stage`, `bartorch_cuda_stage_*` in `src/csrc/abi/cuda.c` | Same design. First written without reading it: stream and events were made anew for each application. Now kept per operator, as there. |
| Own streams wait for what the caller has queued | `bartorch_cuda_wait_for_stream`, `_cuda.ordered` | Was missing (wrong results). Adopted. |
| Slab walk in alternate directions, reusing the slab the walk before left | `struct slab_walk`, `drive_slabs` in `src/csrc/ops/sense.c` | Adopted. |
| Slab size is a divisor of the coil count | `slab_size` in `sense.c` | Same rule, for the NUFFT. |
| Page-locking memory that exists | `bartorch_cuda_host_register` | Adopted through PyTorch's handle to the same call. |
| Sensitivities folded into the transform | `fold_maps` in `sense.c` | Present (fused kernels; the callbacks of cuFFT, `runtime/cuda/nufft_fine.cuh`, driven by `nufft_sense.cu`). |
| Bounce buffers for pageable host memory | `bartorch_cuda_copy_pageable` | Missing: pageable arrays cross without overlap. |
| Pages of a host result faulted in while the card works | `bartorch_host_prefault_begin` | Missing. |
| Budget from free memory with headroom, planner, plan report | none found in bartorch (slab size is a setting there) | Written here. |
| Toeplitz by frequency sets, the doubled grid never made | `coset_shift`, `coset_normal` in `src/csrc/substitute/nufft_finufft.c`; BART's linear phases in `src/noncart/nufft.c` | Present (`NUFFT._toeplitz`); the doubled grid is kept as a second variant for 1-D and 2-D on a card, where it measured twice as fast. |
| A set's phase computed where it is applied | `apply_phase`, same file | Present as one ramp per axis (`_Ramp`), fused into the set's kernel. |
| Coil maps inside each set | `fused_coset`, same file | Present (`_linop._product`). |
| Upper triangle of a subspace function | `upper_triag` in the same file, `square_basis` in `psf.c`, BART's `upper_triag_idx` | Present: `mri.mix` with `packed`, one pass that fetches the entry. bartorch contracts with dedicated kernels; MLIR's affine maps cannot index a triangle, so the entry is fetched inside the pass. |
| Real function for a real basis, also after one turn | `basis_is_real`, same file | Present, same test and threshold (`_basis_is_real`). |
| bfloat16 function | `bf16_enabled`, `to_bf16`, same file | Present as `storage=torch.bfloat16`, default with `low_memory`, and on a card and a processor where the function goes across coefficients and is larger than 16 MiB (what that does to solves and gradients: `storage` in the docstring of `NUFFT`); `torch.float32` rules it out. bartorch turns it on with its paired kernels. |
| Function in page-locked host memory, a set at a time into two slots | `psf_host`, `psf_slot`, `issue_coset`, `fetch_coset`, same file | Present (`_SetWalk`), default on a card. |
| Only the places the samples reach | `compress_psf`, `spread_mask`, same file | Missing. |
| Two and eight sets in one kernel | `ops/paired.cu`, `paired_rank.cu`, `octet.cu` | Present as generated line kernels, all sets or a few at a time (`rules-in-mlir.md`, "Pairs and octet"). |

On a processor nothing can wait outside the memory, so the frequency sets hold their
whole function there, as the shared passes do, and take longer.  A subspace volume takes
the shared passes with a bfloat16 function, or, where that is more than half of the
budget, gridding.  `bench/noncartesian.py llr radial 96x128x160 --rank 4`, 6 coils, 0.5
samples a voxel, 4 cores, `A.N` in ms and MiB with its plan:

| budget | before | now |
|---|---|---|
| none | 773, 697 | 739, 397 |
| 1 GiB, `toeplitz=True` | 3400 to 3600, 690 | 733, 429 |
| 500 MiB | 1189, 75 (gridded) | 1144, 75 (gridded) |

Against a transform with tolerance 1e-6 at 48 x 56 x 64, `A.N` of the image is 6 to 8e-4
off (float32: 0.7 to 3e-4), and the image after 40 steps of FISTA with wavelets 2 to 4e-4
(0.7 to 1.6e-4), where 1e-3 was asked for.  With `psf_tolerance` below that the function
stays in float32.

iGROG is the other route bartorch studied: gridded data make the operator
Cartesian, which cuts the transforms by eight in 3-D.  Matteo's finding on real
data with mri2qmap-bartorch is that it usually needs ROVir beforehand to avoid
artifacts.  So the frequency sets are the default, and iGROG is the faster
option for data prepared with ROVir, which the caller asks for: it is a tool
(`mrlang.tools.igrog`, see "Samples that lie on the grid"), and nothing in the
core imports it or picks it.

The solvers (`runtime/solvers.h`, see [solvers.md](solvers.md)), compared with BART's `src/iter/italgos.c` and
`src/iter/admm.c` (2026-12-22):

- `cg` is `conjgrad`: the same recurrences, the same three vectors beside
  `x`, the same exits on a zero residual and a zero curvature (here as a
  guarded division on the device, so that no value is read back per
  iteration). The residual test runs after the step, as in BART, but only
  every `check` iterations.
- `max_eig` is `power`.
- `fista` has BART's residual stop, continuation, momentum constants (`pqr`),
  step halving (`hogwild`) and monitor. The default step is 0.95 over the
  largest eigenvalue, as in BART. The loop is cut at another point, so a zero
  start costs no prox.
- `admm` has the over-relaxation, the primal and dual residual stop, the
  dynamic `rho` and `tau`, `hogwild` and the warm start of BART's `admm`, and
  the `rho` schedule of bartorch's `ADMMBlock`. Two differences: `iters` counts
  outer iterations, not conjugate-gradient steps, and the inner tolerance is
  1e-4, not 1e-3 (see the docstring). BART's `fast` is the default here:
  residuals are computed only when something needs them. Not ported: biases.
- `src/tests/test_against_bartorch.py` compares the results of both solvers
  with bartorch's.

## Not done yet

- PyTorch operators (`TorchOp`) are not split.
- The memory FINUFFT and cuFINUFFT take for their own grids is not in the
  estimate of a slab.
- The two thresholds for small slabs on a card come from one card; they
  should be measured per device.
- The fixed cost of a slab was about 0.15 ms on the RTX 4060 when the loop was Python. The loop is now
  C++ (`runtime/python/walk.h`): copies, events, the order of the slabs, sums. Python plans, makes a slab's
  operator the first time, and is asked again only for coil maps made anew from kernels and for NUFFTs. On
  4 cores 64 slabs of one 64 x 64 coil take 2.1 ms for 3.3; on an A40 2.55 for 9.1, and 32 slabs of
  256 x 256 2.2 for 6.5, with the same memory. `src/tests/test_walk.py` gives it a driver
  that puts off all work and does it in random order within what the events allow.
  A Toeplitz function on the host goes through the same loop, a frequency set at a time, and there a line
  kernel waits for its set and lets go of it between two of its passes (`Walk::within`).
- The smaller, unsliced weights moved to a different device for the slabs
  obey the same mutation contract. After a PyTorch write their copies, every
  slab operator on that device, and its saved native launches are rebound;
  the staging buffers for sliced weights remain. Without a version counter
  (inference tensors), the moved copy is rebound at each application.
- Bounce buffers for pageable host memory and prefaulting of host results
  (both in bartorch, see the table above).
- A staged slab of weights is reused only while PyTorch's version counter
  of the host array is unchanged. An inference tensor has no such counter,
  so its slabs cross again at every application. After a write PyTorch
  cannot see (through NumPy), call `mr.release(op)`.
- Several splittable axes (frames and coils), and choosing between them.
- A second device stream for arithmetic, and more than one card.

## Samples that lie on the grid

`mr.Sampled` (`src/mrlang/_sampled.py`) reads k-space at a table of positions:
phase encodes with their whole readouts, or single samples on the grid, which
is what non-Cartesian samples are after iGROG.  It is a port of bartorch's
`_CartesianSampled` (`src/bartorch/linop/_mri.py`) and of `grid_kernel`,
`grid_compress` and `points_host_normal` in `src/csrc/ops/grid.c`.  Its normal
is one function on the image's own grid, summed from the samples once (their
count at each place, or with a basis the packed upper triangle across the
coefficients, real when the basis is): one set, where a NUFFT's Toeplitz
normal has eight in 3-D.  `mr.Sense(maps, positions=...)` builds it.

The gather and scatter are compiled (`runtime/sampled.h`), over tables of
32-bit numbers; the positions themselves are not kept. The function is made by
the same scatter, of the weights themselves, on a grid of the places reached:
on the card, a pair of coefficients at a time, with no array of the whole grid.
It is stored at the places reached and read through a table where that is
smaller (`grid_compress`).

`tools.igrog` moves non-Cartesian samples there (`src/mrlang/_igrog.py`,
`runtime/igrog.h`).  It is bartorch's gridder (`src/bartorch/tools/_igrog.py`,
`src/csrc/ops/grog.c` and `grog.cu`), with the same kernels and less held:

- Grid points and sources are found inside the kernel.  bartorch lists the
  targets first, 48 bytes of indices each, and mri2qmap-bartorch sorts them by
  frame.  Here the results lie as the samples do, with -1 at the places off the
  grid, which is the layout `mr.Sampled` reads (`places=`).
- `Q(-d)` is the adjoint of `Q(d)`, so half of the correlation's table is made:
  41 MB for 6 coils, one group's at a time.
- On the host, as many samples are solved side by side as a vector register has
  lanes.  A readout is copied before it is overwritten, so `out=y` works.
- Reading the correlation's table, 64 nodes for each of its entries, is most of the time.
  A cubic along each axis in turn with a line along the others is right to the same fourth
  order from 32.  It is 10 to 15 % further from the correlation itself, which neither the
  samples nor the images show: on an A40, with 6, 16 and 32 coils, spirals and spokes, with
  and without noise, converged images are as far from the truth as from all 64 nodes, 0.17
  to 0.23, within 5e-6.  The two images are 0.8 to 1.3e-4 apart; rounding alone makes 0.7 to
  1.0e-4, a table twice as fine 1.3 to 2.7e-4.  It takes 10 to 31 % less time in the same
  memory (`bench/gridding_accuracy.py`).
- A card gets `batch` samples at a time.  Its kernel takes 36 coils with 3
  sources, where bartorch stops at 16.

5,034,000 samples (500 frames of 6 spirals), 6 coils, a grid of 256^3, four
calibrations of 24^3, on 4 threads of a 2.1 GHz Xeon (`bench/gridding.py`,
bartorch 0.0.63):

| | time | host memory added |
|---|---|---|
| bartorch | 36.5 s | 1826 MiB |
| mrlang | 3.8 s | 348 MiB, 230 of them the result |
| mrlang, `out=y` | 3.8 s | 174 MiB |

From all nodes the two differ by 8e-5 on samples that are pure noise and by 3e-6 on those
of an object; mrlang is the nearer of the two to the kernels in double precision.

The same on an A40, from samples in host memory (556ed67, bartorch 0.0.55;
2026-12-24):

| coils | | time | card memory | host memory added |
|---|---|---|---|---|
| 6 | bartorch | 1.97 s | 727 MiB | 1879 MiB |
| 6 | mrlang | 1.09 s | 240 MiB | 445 MiB |
| 16 | bartorch | 11.1 s | 1432 MiB | 4125 MiB |
| 16 | mrlang | 8.4 s | 876 MiB | 1166 MiB |
| 32 | mrlang | 88 s | 3083 MiB | 3169 MiB |

The samples differ by 7e-5 on noise. The systems grow with the coils, so 32
are possible and slow: compress them first.

A subspace solve on the gridded samples, `bench/gridded_normal.py` (rank 4,
coils as kernels of 24, 34 steps), on the A40:

| gridding, solve | preparation | normal | 34 steps |
|---|---|---|---|
| bartorch, bartorch | 6.15 s, 2950 MiB | 112.7 ms | 5.31 s, 6057 MiB |
| bartorch, mrlang | 7.76 s, 3874 MiB | 99.2 ms | 4.66 s, 7134 MiB |
| mrlang, mrlang | 2.56 s, 3662 MiB | 99.3 ms | 4.67 s, 5864 MiB |
| the same with 8 GB free | 1.77 s, 3662 MiB | 99.3 ms | 4.67 s, 6131 MiB |

The images of the first and the third differ by 1.2e-4. Of the preparation's
memory the gridding takes 482 MiB; the adjoint is the highest step.

### Lifetime of whole weights in a streamed product (#257)

A split may reuse an unsliced cross-device copy while its source version
is unchanged. An inference tensor has no version, so each application
stages it again. A change discards the device's dependent slab products,
their recorded launch addresses and the arrays that own those addresses.
A solve also drops its choice and the host tensors in that choice when the
split dies. Mutate inputs only between completed applications.

Run `python -m pytest -q src/tests/test_moved_weights.py` on CUDA to
check the actual copy and refresh against an orthonormal PyTorch FFT.
The CPU tests exercise cache invalidation and object lifetimes only.
