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
   share of what is free (80% by default; `headroom=0.2`). This holds for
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
- **Budget.** `free memory x (1 - headroom)`, capped by `budget=` or
  `MRLANG_MEMORY_BUDGET`. Expected working memory per slab entry is two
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
- **Solvers share the budget.** Each solver declares its vectors
  (`mr.reserve(like, vectors)`: four for conjugate gradients); they come out
  of the budget of every operator applied inside, `budget=` included. Free
  memory is read once when the outermost solver starts and each operator is
  planned once for the iteration, so the plan cannot drift between
  iterations and planning costs nothing per application.
- **The NUFFT splits over coils.** A slab is a transform of fewer coils with
  the same trajectory; the slab size divides the coil count so that the
  library's plan is made once.

## Not done yet

- PyTorch operators (`TorchOp`) are not split.
- The memory FINUFFT and cuFINUFFT take for their own grids is not in the
  estimate of a slab.
- The two thresholds for small slabs on a card come from one card; they
  should be measured per device.
- The fixed cost of a slab (about 0.15 ms on the RTX 4060) is mostly Python.
- Several splittable axes (frames and coils), and choosing between them.
- A second device stream for arithmetic, and more than one card.
