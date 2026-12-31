# CPU controls for #412

The general-pass source in #404 at c504bc1d uses 1 MiB for strips, 4 MiB
for ordinary planes and 5 MiB for a volume. Where in_boxes applies, the
volume cap is the larger of 5 MiB and 32 MiB divided by the smaller of
part and worker counts. With eight independent parts this is **8 MiB at
four workers** and **5 MiB at eight**. Clears, strip eligibility, the
asked/turns path and grouping can change which guard applies. Check the
executed path before attributing a timing to any of these thresholds.

At #404 revision 64d2a379, strip, plane and volume budgets are 1/2, 2 and
5/2 times `core_cache()` in runtime/common/caches.h. The aggregate cap
remains 32 MiB. On Linux the helper reads CPU 0's L2. It assumes at most two
sharers are siblings and divides by all sharers if there are more. Test the
budget separately from the hardware by setting `MRLANG_CORE_CACHE` in KiB
on the same input. A 2048 KiB budget reproduces the earlier cut sizes.

## Linux CPU facts for development controls

Run `python -m bench.schedule_cpu_target` to see the calling thread's
affinity, the widest common fixed-width floating-point ISA recognized in
`/proc/cpuinfo` and the L2 sharing domains reported by sysfs. Logical CPU
count is distinct from a container's CPU quota and from actual worker
placement. ISA support alone cannot establish that a kernel uses that
width. AArch64 reports fixed-width ASIMD where available, with no guess
about a scalable vector length.

`python -m bench.schedule_cpu_probe --host-l2 --rounds 2` uses the full
reported data or unified L2 capacity per domain for the size sweep.
This requires every CPU in the affinity mask to report a consistent
domain and all domains to have the same size. A shared cache is counted
once even if multiple CPUs in the mask use it. The sweep does not divide
capacity among workers, infer residency, or change the native planner.
On heterogeneous or incomplete hosts use the default fixed thresholds
or pass an explicit `--cache-kib`. Each result records the sizing source,
the value used when applicable, and the separately queried CPU facts.

### Requested workers and observed CPU time

The target includes `cpu_max` from the conventional Linux cgroup v2
mount. Entries start at the calling process's group and continue to
the visible root. A null entry means unknown. A null quota with a
known period denotes `max` at that level. Hidden ancestors may impose
further limits. Each traversal pair also records process CPU milliseconds
and the number of distinct pool threads that handled tasks in local,
sweep order. The latter does not measure simultaneous execution. Cgroup
throttling deltas bracket the timed rounds, exclude the warmups and
include unrelated work in each group. Missing or reset counters are
omitted. Ancestor counters can overlap, so do not sum them.

In a [shared-host control](data/cpu-worker-capacity.jsonl) with
`--host-l2 --rounds 4`, the affinity allowed five logical CPUs while the
visible quota was 400,000 µs per 100,000 µs period. Other CPU jobs ran
concurrently. All 24 groups of paired traversals agreed numerically in
warmup and all recorded some cgroup throttling. Four requested workers
participated in all 96 calls at that setting. For eight requested workers,
13 of 96 calls used fewer than eight threads. Across individual calls
the median ratio of process CPU time to elapsed time was 1.70 at four
workers and 1.92 at eight. The ratios include dispatch and waiting.
Use these records to flag an unreliable comparison. They cannot isolate
the cost of a schedule or establish an optimal worker count.

## Independent traversal control

Run from the root using NumPy 2.3.5. The commands below use the same case
order and seed. The second reverses the order of the dimensions.

```sh
python -m bench.schedule_cpu_probe --rounds 6
python -m bench.schedule_cpu_probe --rounds 6 --reverse
```

[Raw observations](data/cpu-traversals.jsonl) cover 48 runs of six pairs
each. Each run compares completing one weighted Fourier round trip per part
with doing each stage across the worker's parts before moving to the next.
The two traversals gave identical finite outputs in warmup. Ratios divide
time for the first by time for the second within a round. The table gives
the median of 12 case medians and the median within-case absolute deviation.
The host ran Windows and reported six 1,280 KiB and two 2,048 KiB L2 caches.
Worker placement was unconstrained. Cache residency was not measured.

| Layout | Workers | Parts per task | Median ratio | Median MAD |
| --- | ---: | ---: | ---: | ---: |
| Original | 4 | 2 | 0.999 | 0.028 |
| Reversed | 4 | 2 | 0.997 | 0.041 |
| Original | 8 | 1 | 0.991 | 0.023 |
| Reversed | 8 | 1 | 1.001 | 0.057 |

With one part per task both orders run the same sequence, giving a noise
control. At four workers the faster traversal stayed the same in just 6 of
12 cases after reversal. These observations give no basis for a threshold
change. FFT factorization varies with extent, the nominal size describes
one array, and NumPy does not execute the MRLang planner.

## Archived MRLang measurements

Run `python -m bench.schedule_threads` with timings-cpu.jsonl.gz at Git blob
bea12b807b386bb46149c67fc68f7cac4b459fcc. Among explicitly marked fit rows,
651 distinct draws on five CPU models have times for both plain and lines
at one, two and four threads at the same slab and all other recorded input
fields. Compare the winner at one or two threads with the winner at four.
Fractional loss is the time of the transferred choice on four threads divided
by the faster recorded four-thread time, minus one.

| Source to target | Winner changes | Mean loss | p95 loss |
| --- | ---: | ---: | ---: |
| 1 to 4 | 223/651 | 6.23% | 43.22% |
| 2 to 4 | 143/651 | 1.79% | 11.47% |

Even restricting both endpoints to gaps above 5%, 149 of 473 change from
one to four threads. For subspace problems 74 of 118 change before filtering.
This tests the cost of ignoring thread count. Existing wisdom already
includes the thread count. The comparison ignores memory preferences,
does not identify the cause of the change and does not measure new plans.

Only 20 configurations appear on multiple models after dropping draw and
device IDs. At four threads, 9 of 20 have opposite winners on different
models, 7 with gaps above 5% on both sides. Each CPU contributes its
median lines/plain ratio per configuration. Matching dimensions and other
recorded parameters cannot guarantee matching data, builds or libraries.
Use these as follow-up cases rather than a portability estimate.

## Native comparison

For a reusable Linux CPU environment use the toolchain and compiler build in
`.github/actions/compiler/action.yml` and the **host** library commands of
`.github/workflows/tests.yml`. Use a matching source tree and libraries for
each revision. Set PYTHONPATH to the repository's src directory. If running
on #404, bring over just the benchmark files and tests from this branch.
Rebuild when native sources change. No CUDA check or device is needed here.

```sh
export PYTHONPATH="$PWD/src"
python -m unittest bench.test_schedule_boundaries bench.test_schedule_cpu_routes
for pattern in explicit shifted; do
  for op in forward adjoint normal; do
    for case in pf48 pf96 regular48 3x2 3x2-control plane256 plane512; do
      python -m bench.schedule_cpu_routes "$case" --pattern "$pattern" --operator "$op" --repeat 7
    done
    python -m bench.schedule_cpu_routes 3x2 --effective --pattern "$pattern" --operator "$op" --repeat 7
  done
done
# Same inputs across worker counts, full-grid binary masks drawn with seed 404.
for case in $(python -c 'from bench.schedule_cpu_routes import BOUNDARIES; print(*BOUNDARIES)'); do
  for n in 4 8; do
    python -m bench.schedule_cpu_routes "$case" --threads "$n" --repeat 7
  done
done
```

Each route uses a fresh process. For partial Fourier the explicit mask keeps
the first three quarters of axis 2 and the shifted mask the last three
quarters. The planes and regular48 use 2×2 without this cut. Forward and
adjoint outputs are compared with centered unitary FFTs one coil at a time.
The normal reference applies both operations. The two directions of folding
must each match the effective acceleration, even if split into multiple
folds. The nominal 3x2 run records a coverage miss when only a fold of 2
exists. Only `--effective` accepts this particular control as a fold of 2.

The process peak includes Python, input and prefaulted output storage. The
first reading precedes lowering, the second includes binding, warmup and
timed runs, before the independent reference. Their difference describes
growth in the high-water mark. Allocators may reuse earlier storage. The
passes' `work` is a plan estimate in complex64 elements. Neither measure on
its own identifies a memory preference. `runtime_counts` includes the
warmup and records plans that fell back to the built-in FFT library.

Only compare verified records with matching
inputs, runtime, precision and thread count. The direct bound calls exclude
the automatic selector and slab policy. The explicit masks and the shifted
patterns from tools/patterns.py are candidate reproductions. The exact mask
used for the historical #404 timing has not been confirmed.

For every third partition and every second line, a 64 by 128 grid lacks
a factor of three. An unshifted mask samples 22 by 64 places both there
and on a 66 by 128 grid. The second grid supports an exact fold by six.
Inspect both orientations via _on_grid, then check the lowered fold pair
and the actual backend call. Record a missed route separately from a slow
route.

## Native Linux observations

The [main records](data/cpu-routes-main.jsonl) use [8a35ccca](data/cpu-main.json)
and the [#404 records](data/cpu-routes-404.jsonl) use [64d2a379](data/cpu-404.json).
Each manifest gives the source, symbol sets and loaded library sizes and SHA-256
hashes. The two clean worktrees had identical compiler sources. Both builds
used the same compiler executable. The runs used a virtualized Intel Xeon
Platinum 8573C, Linux, x86-64-v4, PyTorch 2.16.0+cpu, oneMKL through PyTorch
unless specified, and the attached OpenMP pool. Five virtual CPUs were visible
under a four-CPU quota. CPU 0 reported 2048 KiB L2 shared by two logical CPUs.
Thread placement was unconstrained. These are development cases only.

One operation per fresh process, run serially. The seven-repeat batches
forked a single-threaded Python process after imports, before loading MRLang
libraries or planning anything. Routes were shuffled with seed 412. Two
eleven-repeat checks used the CLI above with a new interpreter for each route.
Each verified record passed the direct call, fold and reference checks. The
largest relative error was below 5.1e-7. The driver accepts no time for a
coverage miss. The volumes use the first two spatial axes for the mask.
The folds in #423 at be936100 use the last two axes and keep 5/8 for partial
Fourier, so that comparison needs a different test.

### Explicit masks at four threads

Median milliseconds from seven calls after a warmup. Columns show passes,
listed lines, plain. A dash means no host line variant for this exact form.
Both builds submitted all 21 forms to line emission. Six survived host
filtering. For each missing line the matching plain symbol was among those
submitted. Times exclude lowering and binding. Outliers are substantial.
These single batches do not establish small differences or selector regret.

| Operator | Main | #404 |
| --- | ---: | ---: |
| Normal pf48 | 4.49 / 3.71 / 3.86 | 4.26 / 3.10 / 4.69 |
| Normal pf96 | 30.45 / 28.71 / 33.30 | 30.12 / 20.83 / 31.80 |
| Normal 64×128×128, fold 2 | 19.75 / 10.16 / 17.83 | 10.81 / 11.37 / 18.99 |
| Normal 66×128×128, fold 6 | 3.55 / 6.37 / 8.05 | 3.27 / 4.20 / 7.35 |
| Adjoint 256² | 7.92 / — / 1.07 | 9.89 / — / 1.17 |
| Adjoint 512² | 29.92 / — / 3.99 | 33.80 / — / 4.72 |
| Forward regular48 | 7.23 / — / 7.35 | 7.46 / — / 7.05 |
| Adjoint regular48 | 8.49 / — / 4.98 | 4.17 / — / 4.13 |

**The mask changes the scheduling problem.** Both 64×128 masks lowered to
one fold by two each way. They sampled 1408 explicit or 1366 shifted points.
On 66×128 both sampled 1408. The explicit control folded by six on axes 2,1
together. The shifted one split the folds into 3 then 2 and the reverse.
On #404 the shifted normal took 105.88 / 9.41 / 18.14 ms. Repeating with
the CLI gave 98.15 / 15.13 / 20.48 ms. In that repeat the process high-water
mark rose by 18.9 / 15.3 / 91.6 MiB. Listed lines beat the passes on both
measures. Plain traded extra memory for time. No automatic choice was timed.

**Plane adjoints need separate coverage.** In the 256² CLI repeat passes
and plain took 8.14 and 3.23 ms. With one thread they took 16.86 and 2.04 ms.
With four threads and `MRLANG_FFT_LIBRARY=built-in` they took 10.40 and
1.55 ms. Neither removing thread coordination nor switching FFT libraries
closed this gap. One candidate for profiling is the per-place loop in
`any.cu` at 64d2a379. In `folded`, covering the last axis sets its remaining
extent to one. In `fold`, rows shorter than eight bypass the longer row loops.
Stage timing would be needed to attribute the loss.

### Working set and budget

All twelve default boundary shapes used full-grid irregular masks on #404,
with all three direct routes at four threads. `launches` is the plan's group
count of pass launches for a card. It cannot identify a CPU strip, plane or
volume path. The most useful observable here is planned working memory.
At four threads the passes reported 31 / 32 / 8.25 MiB for first extents
62 / 64 / 66 with a 128×128 tail. Setting `MRLANG_CORE_CACHE=4096` changed
those to 31 / 32 / 33 MiB. At 66 the median fell from 52.30 to 29.75 ms and
the peak growth rose from 29.0 to 51.6 MiB. At 64 the median also changed
from 66.25 to 35.60 ms with unchanged work, so the first timing difference
cannot be assigned to extra workspace alone. Eight threads were oversubscribed.
For 78 / 80 / 82 by 64×128 they reported 39 / 40 / 5.125 MiB, showing the
other boundary. Treat those runs as coverage checks. FFT factorization varies
with grid size and the nominal caps do not measure hardware residency.

### Reproducing the focused build

Use a fresh Linux x86-64 worktree for each manifest, with AVX-512, GNU C++ 14,
Clang and LLVM/MLIR 18.1.8, Ninja, CMake 3.31, Python 3.12, PyTorch 2.16.0+cpu
and NumPy 2.3.5. Set `audit` to the absolute path of the checkout containing
the benchmark. From the worktree root at the manifest's `source` commit, run
the following, substituting `cpu-404.json` for the other revision.

```sh
export MRLANG_OBJECTS="$audit/build/schedule-objects"
mkdir -p "$MRLANG_OBJECTS"
cmake -G Ninja -S compiler -B build/compiler \
  -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir \
  -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm \
  -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
cmake --build build/compiler --parallel 4
cp build/compiler/lib/Rewriter/rewrite_cpu.so src/mrlang/_kernels/
python "$audit/bench/build_schedule_cpu.py" "$audit/docs/design/data/cpu-main.json"
```

The original run filtered the catalog by operator form before line emission.
This replay uses the same symbols to filter the standard build scripts.
It checks that the compiler saw all 21 forms and retained exactly six for CPU
lines. These are counts for this input set only. Each manifest identifies the
binaries measured. Build paths and toolchain differences may change hashes.
Use the worktree's `src` first on `PYTHONPATH` in a fresh benchmark process.

### Isolating two guards

[Partial Fourier sweep](data/cpu-pf-cache.jsonl) on 64d2a379, four workers,
normal, explicit mask, passes only. In fresh processes set
`MRLANG_CORE_CACHE` in KiB to 1599, 1600, 1600, 1599. For each value run
pf96 and then pf48, seven repeats each. The half-cache budget reaches
8 × 80 × 160 × 8 bytes at 1600 KiB. At pf96 planned workspace follows
1.25, 3.125, 3.125, 1.25 MiB, and median times are 32.35, 23.72, 22.07,
28.93 ms. At pf48 workspace stays at 1.125 MiB and medians range from
3.19 to 3.87 ms. The same inputs and physical cache expose a change
in the schedule. The override changes the planner's cache assumption.

[Plane adjoint traces](data/cpu-plane-folds.jsonl) use a separate GCC
-O2 test build on 64d2a379. Run `python -m bench.schedule_fold_trace
plane256 --threads 1` with the target src and src/tests on PYTHONPATH.
Repeat for plane512 and four threads. Match OMP_NUM_THREADS and
MKL_NUM_THREADS to each run. After warmup, each call entered the CPU
fold routine 16 times. Every row length was one, taking the per-place
branch. At one thread the union of those intervals accounted for
97.46–97.90% of the call across both sizes and all six observations.
This identifies where to profile the passes. It does not measure the
speedup of a replacement. Worker intervals can overlap and include
waiting. Four-thread timings also overlapped a separate experiment
and should be used only for route coverage.

### Did the local trial find the faster route?

The [selector trace](data/cpu-selector.json) records the first and second
calls to `_composed.chosen` on 4b62956a, reusing the matching #404 native
inputs. For each case, start a separate process with four threads, a fresh
temporary MRLANG_WISDOM path, MRLANG_SHORT=1 and MRLANG_JIT=0. Leave
MRLANG_LINES and MRLANG_COMPOSED unset. Construct the same seeded Sense
inputs as the route benchmark, call `_lattice.stand_in`, then ask for the
complex64 choice. Recreate the operator and repeat in the same process.
Observe the costs, held bytes and calls to the trial factory at
`_choices.pick`, and read the recorded winner. Zero held bytes for parts
means no estimated intermediate allocation, not zero process memory.

| Case | Passes trial, ms | Parts trial, ms | Pick |
| --- | ---: | ---: | --- |
| 256² explicit adjoint | 8.2983 | 1.2228 | parts |
| pf48 explicit normal | 3.4736 | 2.9491 | parts |
| 66×128×128 shifted normal | 82.9236 | 11.8867 | parts |

The formula favored passes in all three. The actual trial switched to
parts every time. Each second call reused the choice without invoking
the trial factory or incrementing the line counters. These are selection
samples. They must stay separate from independent evaluations.
