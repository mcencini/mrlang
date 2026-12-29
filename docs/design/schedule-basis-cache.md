# Separating direct reads and prefetch before a basis (#412, #595)

The CPU matrix pass starts copying input at eight frames. At that same
boundary it starts asking for the next chunk in advance. The
[probe](../../bench/schedule_basis_cache.py) changes those decisions
independently in a temporary build. **On this processor, a multiple of
the page size between frames did not suffice to predict a penalty for
direct reads.** Keep the current threshold pending evidence across hosts.

## Twenty unweighted frames

Each entry gives the median of 15 within-round ratios of direct to copied
read times for the complete adjoint, then the fourth and twelfth ordered
ratios in brackets. Both arms use the same prefetch setting. Lower than
one favors reading directly. The two processes used different order seeds.

| Grid | Workers / coils | Prefetch | Seed 497 | Seed 979 |
|---|---|---|---|---|
| 192² | 1 / 4 | off | 0.77 [0.68, 0.96] | 0.72 [0.56, 0.91] |
| 192² | 1 / 4 | on | 0.95 [0.83, 1.04] | 0.87 [0.68, 1.05] |
| 192×194 | 1 / 4 | off | 0.84 [0.76, 0.99] | 0.84 [0.71, 0.96] |
| 192×194 | 1 / 4 | on | 0.85 [0.81, 0.89] | 0.80 [0.66, 0.96] |
| 192² | 4 / 8 | off | 0.86 [0.74, 1.05] | 0.90 [0.76, 1.26] |
| 192² | 4 / 8 | on | 0.90 [0.80, 1.02] | 1.05 [0.84, 1.48] |
| 192×194 | 4 / 8 | off | 1.04 [0.75, 1.57] | 0.91 [0.85, 1.03] |
| 192×194 | 4 / 8 | on | 0.90 [0.83, 1.14] | 0.92 [0.80, 1.04] |

At 192² each complex64 frame spans 72 pages of 4 KiB. At 192×194,
consecutive frames start 3,072 bytes farther into a page modulo 4 KiB.
Changing the width also changes the FFT and work, so compare read modes
within each grid. Workers and coils change together. These measurements
do not establish cache misses or isolate threading. At four workers the
two identical copy-with-prefetch settings themselves differed by up to
12% in paired median on the square grid. That scatter makes a change
based on the two four-worker medians hard to justify.

## Controls

Use five coefficients and the unique named `coils` plan. A temporary copy
of any.cu gets two variable cutoffs and records which branches ran during
accuracy checks. Only the count limits change. A nontrivial weight still
requires the copy. A mask at 32×34 confirms it for both seven and eight
frames, including when direct reads are requested. For the unweighted
one-worker grids the default took the direct branch without prefetch at
seven frames and copied with prefetch at eight and twenty. Bit 1 means
direct, 2 copied and 4 prefetch requested. Zero for stock means unobserved.
The flags do not measure hardware prefetch traffic.

The [archive](data/schedule-basis-cache.jsonl) includes all four settings,
the instrumented default and a separate unmodified build as a control.
Both libraries reported identical schedule metadata. Temporary work
reported by the plan was five complex64 planes per worker, excluding
other allocations. For every mode, check overwrite and addition to
nonzero output against an independent complex128 PyTorch inverse FFT,
coil reduction and basis contraction. Input had to remain unchanged.
Maximum relative image error across 240 checks was below 2.06e-7.
Timing then disables the counters and interleaves warm overwrite calls
in random order after two warmup rounds. The dynamic guards remain.
Only the within-probe comparisons isolate switches.

## Repeat

Linux Cloud Xeon Platinum 8573C, GCC 14.2, PyTorch 2.16 CPU and oneMKL.
Use a CPU build with the stock general passes from ad0c09bf. The run
used focused x86-64-v4 stock lines (any.cu and support.cu), cached runtime
and auxiliary libraries and a temporary -march=native probe. Set
MRLANG_KERNELS to the library directory. Select available cores locally.

```sh
export PYTHONPATH=.:src MRLANG_JIT=0 MRLANG_WISDOM=0 MRLANG_LINES_CPU=1
probe=$(mktemp -d)/probe.so
python -c 'from bench.schedule_basis_cache import build; import sys; build(sys.argv[1])' "$probe"
for seed in 497 979; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python -m bench.schedule_basis_cache "$probe" --seed "$seed"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 taskset -c 0-3 python -m bench.schedule_basis_cache "$probe" --seed "$seed" --multi
done
python -m unittest bench.test_schedule_basis_cache
```
