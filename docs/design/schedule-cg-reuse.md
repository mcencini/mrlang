# How much CG spends on its normal operator (#412)

A warm CPU SENSE solve binds one generated program per solve. In the
route check the bound arm called the cached choice function twice for
one, eight and sixteen steps alike. The ordinary Python callback took
the repeat shortcut on every step, with zero choice lookups. A slower
callback loop therefore needs a different explanation than repeated
schedule search.

## Timings in microseconds

Bound and Callback are median complete solve times. Positive paired
gaps mean Callback took longer than Bound in that interval. Brackets
show the middle half of the 15 paired differences.

| Grid | Steps | Bound | Callback | Paired solve gap | Paired loop gap |
|---|---:|---:|---:|---:|---:|
| 32² | 1 | 517 | 313 | -210 [-448, -25] | 40 [15, 89] |
| 32² | 8 | 1048 | 987 | -68 [-269, 763] | 180 [122, 780] |
| 32² | 16 | 1077 | 1199 | -1 [-69, 427] | 334 [194, 491] |
| 64² | 1 | 718 | 562 | -93 [-295, 56] | 77 [38, 127] |
| 64² | 8 | 1331 | 1510 | 70 [-297, 867] | 438 [231, 758] |
| 64² | 16 | 2346 | 2587 | 246 [-285, 626] | 476 [174, 710] |
| 128² | 1 | 1370 | 911 | -464 [-660, -82] | 108 [-29, 325] |
| 128² | 8 | 3457 | 4616 | 1006 [261, 1480] | 1440 [906, 1809] |
| 128² | 16 | 6880 | 8344 | 745 [37, 2103] | 1304 [783, 2319] |

For one step the median callback solve was faster in each grid even
though the bound loop was faster by paired median. At 128² and eight
steps the bound arm spent 878 µs outside the launch versus 461 µs for
the callback (medians of per-call differences). The 1,440 µs paired
loop advantage still left a 1,006 µs paired solve advantage. The smaller
grids have broad spreads across zero on longer solves. This argues
for measuring the cost of making a program and binding the solver's
arrays on short solves before changing search policy.

At 16 steps the paired median loop penalty of forcing the slower lookup
path versus Into was 1,318, 1,816 and 3,210 µs on increasing grids.
All three lower quartiles exceeded 950 µs. Normal callback use already
avoids this penalty. The measured relative image error against the
same-count double reference was at most 2.41e-7 across all arms.
After 16 steps the largest relative residual was 4.10e-6 or less.

## What runs

The [bench](../../bench/schedule_cg_reuse.py) constructs a four-coil
Cartesian SENSE problem with normalized random complex64 maps and a
seeded 50% Bernoulli mask. The data come from a complex two-rectangle
phantom through centered orthonormal PyTorch FFTs. It checks the MRLang
adjoint and runs CG from zero on the normal plus 0.05 I. A separate
complex128 CG recurrence uses explicit maps, FFTs and masking to check
each returned image at the same iteration count. The one-step comparison
checks a partial iterate. The relative residual measures convergence
separately.

All five arms use the C++ CG loop. The benchmark checks the actual
iteration counts using the native solver counters. A separate untimed
solve per arm checks the program step, counts successful repeat calls
and counts Python calls to `_composed.chosen`. These counts include
cache hits. They do not measure searches or empirical trials.

- **Bound** supplies the normal operator directly. The benchmark verifies
  the single native step's function pointer and pass handle against the
  chosen operator.
- **Callback** supplies an ordinary Python function calling that normal.
  Each step goes through the cached public launch and copies its result.
- **Copy** calls the internal repeat path and returns a fresh result.
- **Into** calls the internal repeat path with the solver's destination.
  The bench checks that the operator actually writes there. The callback
  also constructs shaped views, so subtracting Copy and Into cannot
  isolate a memory copy alone.
- **Lookup** removes just the repeat shortcut before each Into call.
  The deeper choices stay cached. The extra time includes eviction and
  eligibility checks. This is a diagnostic control.

All callback arms verify the identity of the cached launch after each
solve. The 12-pass normal reports 8, 32 and 128 KiB respectively between
passes. This excludes internal FFT scratch, the CG vectors and other
allocations. No process peak was measured.

## Timing protocol

Each case has two warmup rounds and 15 recorded rounds. Within every
round shuffle the five arms with a seeded RNG. The outer wall interval
includes the public CG call, vector allocation, program binding, loop
execution and return. It excludes data generation, adjoint, initial
choice, route diagnostics and numerical verification. The nested interval
wraps the single synchronous `_native._launch("layer", ...)` call,
including any host callbacks. The outer interval includes this timer's
overhead. The difference includes all setup and teardown outside that
launch, so attribution to binding alone would be unwarranted.

The [raw observations](data/schedule-cg-reuse.jsonl) include paired gaps
within each round. Summaries give the fourth, eighth and twelfth ordered
differences of 15, in microseconds. A difference of arm medians need not
equal the median of those differences. These are warm solves on one
Cloud CPU with shared host load. Other schedules and machines may differ.

## Reproduction

The Cloud run used a Xeon Platinum 8573C, Linux x86-64-v4, GCC 14.2
with -O3, Python 3.12 and PyTorch 2.16 CPU with oneMKL. The solver,
Python call module and general passes (any.cu and support.cu) were
compiled from 5c0a3eee. This was a focused native build with cached
runtime and auxiliary libraries. A full catalogue may select another
route. The benchmark stops unless the normal is a single bound set of
generated CPU passes. Select an available core and point MRLANG_KERNELS
at the CPU library directory.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MRLANG_JIT=0 MRLANG_WISDOM=0 MRLANG_LINES_CPU=1
taskset -c 3 python -m bench.schedule_cg_reuse
MRLANG_CG_REUSE_CHECK=1 taskset -c 3 python -m unittest bench.test_schedule_cg_reuse
```

## Short solves on planes

In the one-step 32² profile on 0ffcbc56, each bound solve checked the
write versions of operator weights twice while considering volume layouts.
The CPU layout and product paths can reject images with fewer than three
axes before those checks. The plane decomposition itself also checks rank
after looking for an explicitly supplied decomposition. A volume still
needs the version checks when its maps or sampling pattern change.

Paired one-step savings in µs on the same Cloud CPU setup (core 1).
Each cell gives the median of before minus after, with the middle half
of the differences in brackets.

| Grid | First run | Second run |
| --- | ---: | ---: |
| 32² | 112 [38, 159] | 161 [59, 405] |
| 64² | 110 [21, 184] | 148 [-34, 467] |
| 128² | 188 [45, 298] | 217 [46, 285] |

For each grid and step count from the benchmark above, use the same
operator and right-hand side for both versions. Alternate the old and new
implementations of `_layout.plan`, `_layout._flat` and `_places._alone`
in randomized order (seed 592), outside the timer. Measure five complete
bound solves per arm and divide by five. Discard four warmup pairs and
keep 31. Compare the last image of each batch against the independent
same-step reference. Maximum relative error was 2.41e-7 across both
runs. For eight and sixteen steps the middle half often spanned zero.
These measurements support a setup saving on this host. They do not
establish a change in per-iteration execution time.
