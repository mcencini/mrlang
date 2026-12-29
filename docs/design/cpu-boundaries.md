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
