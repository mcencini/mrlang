# Does one adjoint cut still help with more workers?

The [single-worker comparison](cpu-staging.md) favored materializing just
the short grid after the inverse FFT. On two more development sizes this
cut beat the whole call in **95 of 96 paired rounds**. Its lead over
materializing both grids was less consistent. Keep both options in a search
when memory permits, especially at four workers.

## Paired observations

[Raw rounds](data/cpu-stage-workers.jsonl) cover the same explicit 2×2
plane adjoint with eight coils, seed 404 and complex64. Before and after
refer to the short inverse FFT. Each fresh process binds all four native
routes to the same input and preallocates each intermediate. After one
warmup per route, time 16 rounds including dispatch. Rotate the first route
each round and reverse the order every four rounds. Each route occupies
each position four times. Compare each final output to a centered PyTorch
reference outside timing. Maximum relative error was below 2.12e-7.

Times are medians in ms. The two ratios are medians of the per-round
ratios. Wins count rounds in which after alone was faster.

| Plane | Workers | Whole | Before | After | Both | After / whole | Wins | After / both | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 192² | 1 | 8.475 | 8.688 | 3.994 | 4.469 | 0.474 | 16 | 0.862 | 15 |
| 192² | 2 | 4.336 | 4.630 | 2.282 | 2.592 | 0.504 | 15 | 0.893 | 12 |
| 192² | 4 | 5.075 | 5.563 | 2.390 | 2.453 | 0.446 | 16 | 0.960 | 9 |
| 384² | 1 | 38.485 | 39.934 | 17.885 | 20.157 | 0.460 | 16 | 0.897 | 13 |
| 384² | 2 | 20.557 | 21.903 | 10.143 | 11.107 | 0.496 | 16 | 0.905 | 11 |
| 384² | 4 | 16.727 | 17.632 | 7.514 | 7.227 | 0.480 | 16 | 1.059 | 6 |

The median after / whole ratio stayed below 0.53 in both orders for every
cell. At four workers, the median after / both ratio crossed one between
the two orders at **both** sizes. It moved from 0.631 to 1.069 at 192²
and from 1.059 to 0.989 at 384². Shared VM load can vary between rounds.
These observations do not identify a reliable four-worker winner between
the two cuts.

## Memory

A single cut stores one short coil grid, 576 KiB at 192² and 2304 KiB
at 384². Both cuts require twice those amounts. The whole call has no
external grid. These are exact buffer sizes, independent of worker count.

The maximum native workspace **reported** by any stage was 72 KiB at
192² and 288 KiB at 384² for the after-only case with every worker count.
For the other three routes the reported values were those amounts times
the worker count. Avoid inferring actual scratch savings from this difference.
At 4b62956a, `runtime/cuda/lines/any.cu` lines 4049–4051 scale the reported
work for specific threaded paths. The separate parallel parts path at
3888–3920 can also take per-worker scratch in `lines.cuh` lines 2353–2377.
The trace does not identify which branch ran. All routes share a process
in each cell, so peak RSS cannot establish per-route memory parity.

## Reproduction

Use the CPU build of 4b62956a with its `src` first on PYTHONPATH. This run
used library `038259dbae682f83`, PyTorch 2.16.0+cpu and a shared Xeon
Platinum 8573C VM with four CPUs of quota. The driver checks the configured
PyTorch worker count and verifies pool attachment for multiple workers.

```sh
export OPENBLAS_NUM_THREADS=1
for n in 192 384; do
    for t in 1 2 4; do
        python -m bench.schedule_staging "$n" paired --repeat 16 --threads "$t" --counterbalance
    done
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MRLANG_SHORT=1 MRLANG_TEST_LAYOUT=1 python -m unittest bench.test_schedule_staging
```
