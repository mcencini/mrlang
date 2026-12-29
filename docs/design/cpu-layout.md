# The plane adjoint with a trailing batch

The [plane traces](cpu-boundaries.md) show that the CPU fold routine accounts
for most of the time on a single thread. Two experiments separate the effect
of grouping from the time spent in the transforms. Both use the native
general passes at 4b62956a, CPU library identity `038259dbae682f83`,
x86-64-v4 on a shared Xeon Platinum 8573C VM, PyTorch 2.16.0+cpu, oneMKL,
complex64, eight coils and one worker. These direct calls bypass the
automatic selector. There is no new kernel or tuning rule.

## Interleaving independent planes

Begin with the adjoint of the 2×2 explicit sampling pattern, shortened by
MRLang to a sampling fold, a two-dimensional inverse FFT on the short
grid, the adjoint image fold and the conjugate coil sum. Width 1 uses the
original factors. For widths 7 and 8, carry a trailing dimension through
the same fold tables and FFT axes. Each plane has its own input and maps.
Only the two original spatial axes transform. Each output plane is checked
against an independent centered PyTorch FFT reference. Across both the
whole call and the staged calculation, maximum relative error was 2.18e-7
or less.

[Raw batch times](data/cpu-layout.jsonl) are in milliseconds. Each cell below
is the median of five calls divided by batch width. Setup, interleaving and
unpacking are excluded. The stages are separately bound native calls with
materialized outputs. They change grouping and cannot be added to attribute
time within the whole call.

| Plane | Width | Whole per plane | Sample | Short inverse FFT | Expand and sum |
|---|---:|---:|---:|---:|---:|
| 256² | 1 | 16.115 | 4.780 | 0.416 | 3.162 |
| 256² | 7 | 15.553 | 1.292 | 1.331 | 2.622 |
| 256² | 8 | 5.641 | 0.482 | 0.855 | 1.703 |
| 512² | 1 | 65.234 | 18.572 | 2.297 | 13.542 |
| 512² | 7 | 75.186 | 5.238 | 5.851 | 10.993 |
| 512² | 8 | 20.704 | 1.854 | 3.882 | 6.698 |

The full plan reports eight parts and 32 passes at all widths. Width 8
crosses the row length guard in `runtime/cuda/lines/any.cu` (1108–1142)
when the trailing extent reaches the fold unchanged. That path processes
a run of adjacent values. The width comparison is consistent with the
guard, though FFT strides, working sets and alignment also change.
The experiment observes the bound route and results, without instrumenting
the internal branch. Width 8 measures **throughput given eight independent
planes already interleaved**. It needs eight times the input and map data.
It cannot provide that latency for a single plane. Process peak bytes
include original and packed inputs and all diagnostic buffers.

## Same input and layout, different grouping

[Paired follow-up](data/cpu-layout-chain.jsonl) uses width 1 only. Compare a
whole invocation against three back-to-back calls on the very same data.
The chain timer includes Python dispatch and counter checks for all three
calls. The whole timer covers its single dispatch and native execution.
Each round alternates which route starts. Medians use eight paired rounds.

| Plane | Whole ms | Chain ms | Faster chain |
|---|---:|---:|---:|
| 256² | 15.634 | 8.371 | 8/8 |
| 512² | 120.657 | 58.669 | 8/8 |

The 512² whole-call median varied substantially between runs. Compare
the paired observations within this run. Absolute times changed across runs.

The split writes two additional preallocated short coil grids between stages,
2 MiB together at 256² and 8 MiB at 512². Their storage and traffic must enter
a candidate comparison. Both routes were live in one process, so the recorded
high-water mark cannot establish the peak memory of either in isolation.
The whole plan reports 32 passes over eight parts. The separate sampling
step has one part, while the final expansion and sum groups eight parts
into one reported launch. This count describes the plan, not physical CPU
tasks. A useful search question is whether the same sharing across coils
can be retained without materializing both grids. These timings do not
establish parity with the listed plain kernel.

## Reproduction

Use the matching native build with its `src` first on PYTHONPATH. Each
invocation starts fresh. The benchmark warms every bound function, reverses
the timing order each round and checks the fused counter and output buffer
after each call. The same seed supplies the common prefix of planes.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for w in 1 7 8; do python -m bench.schedule_layout 256 "$w"; done
for w in 8 7 1; do python -m bench.schedule_layout 512 "$w"; done
for n in 256 512; do python -m bench.schedule_layout "$n" 1 --chain --repeat 8; done
MRLANG_SHORT=1 MRLANG_TEST_LAYOUT=1 python -m unittest bench.test_schedule_layout
```
