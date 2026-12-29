# Which plane adjoint boundary matters?

The [single-plane experiment](cpu-layout.md) materialized a short coil grid
on each side of the inverse FFT. **Keeping only the boundary after the FFT**
was faster than the whole call in all eight rounds at each size and faster
than keeping both boundaries in seven of eight. This choice halves the
explicit intermediate storage of the three-stage calculation.

## Timing the same input

Start with the same width-1 adjoint, eight coils, complex64 and explicit
2×2 sampling. Compare the whole product with cuts immediately before the
short inverse FFT, after it, or both. Each cut passes a preallocated
contiguous tensor to the next call. The after-only variant computes the
sampling fold and inverse FFT together, then calls the expansion and
conjugate coil sum together.

[Raw observations](data/cpu-staging.jsonl) use CPU library `038259dbae682f83`
from 4b62956a on the shared Xeon Platinum 8573C VM, one worker and seed 404.
All calls use the native general passes directly. After one warmup of each
route, rotate the starting route each round. The timer includes all dispatches
in a route. Counter checks and the centered PyTorch reference run outside it.
Maximum relative error was below 2e-7. The table gives medians of eight
paired rounds in ms and total preallocated intermediate storage in MiB.

| Boundary | 256² ms | 512² ms | 256² grids | 512² grids |
|---|---:|---:|---:|---:|
| Whole | 14.101 | 66.792 | 0 | 0 |
| Before | 15.689 | 76.257 | 1 | 4 |
| After | 7.487 | 32.111 | 1 | 4 |
| Both | 8.285 | 34.634 | 2 | 8 |

Before and after both report 25 grouped launches across two calls. The
grouping differs. Before combines the sampling operation into one launch,
leaving 24 for the rest. After leaves 24 for sampling and the FFT but
groups the final eight parts into one launch. In
`runtime/cuda/lines/any.cu` at 4b62956a, lines 4032–4039 allow grouping
across CPU parts when plan work is zero. Lines 2094–2133 pass the group
size to the fold routine. The isolated final stage reports zero work.
These counts describe planner groups. Establishing actual cache behavior
would require separate measurements. A search based only on launch count
and storage would miss this difference.

## What the memory numbers cover

Each intermediate holds eight coils times a quarter plane times eight
bytes per complex sample. All routes have the same maximum reported native
workspace per stage, 0.125 MiB at 256² and 0.5 MiB at 512². Output, maps,
input, fold tables and allocator overhead are separate. The benchmark reuses
buffers across invocations. It gives the FFT distinct input and output
storage because the passes interface supplies no general aliasing guarantee.

For each cell below a fresh process recorded its high-water RSS in MiB
before binding, then after a warmup and one timed call, before computing
the independent reference.

| Boundary | 256² before → through run | 512² before → through run |
|---|---:|---:|
| Whole | 312.40 → 317.12 | 368.26 → 373.07 |
| Before | 312.52 → 317.25 | 365.75 → 370.45 |
| After | 312.16 → 316.88 | 365.78 → 370.59 |
| Both | 312.37 → 317.08 | 363.69 → 369.48 |

Setup can establish an earlier peak. At 512² the starting high-water marks
already differ by more than one short grid. Subtracting these marks cannot
recover live memory or establish memory parity. Budget the extra grid for
the after-only candidate. This diagnostic leaves the automatic selector
and handwritten comparison open.

## Reproduction

Use the matching native build with its `src` first on PYTHONPATH.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 256 512; do python -m bench.schedule_staging "$n" paired; done
for n in 256 512; do
    for cut in whole before after both; do
        python -m bench.schedule_staging "$n" "$cut" --repeat 1
    done
done
MRLANG_SHORT=1 MRLANG_TEST_LAYOUT=1 python -m unittest bench.test_schedule_staging
```
