# Where the shifted 3×2 normal spends time

The outer folds took **83.56–84.55%** of one-thread elapsed time in a
diagnostic build. Both used the row loop. The per-place branch seen in
the [plane adjoints](cpu-boundaries.md) was never entered. The two line
transforms together took 10.12–11.12%. Even eliminating those transforms
would leave the dominant work in place.

## Scope

The [release observations](data/cpu-routes-404.jsonl) for the shifted
66×128×128 normal on four threads gave median times of 105.88 ms for
passes and 9.41 ms for listed lines. An independent repeat gave 98.15 and
15.13 ms. This diagnostic profiles only the general passes. It neither
times the listed stages nor attributes the difference between builds to
any one routine.

The [diagnostic records](data/cpu-split.jsonl) use main 4b62956a, the
matching [CPU runtime](data/cpu-404.json) and a temporary copy of
`runtime/cuda/lines/any.cu` compiled with the test helper at -O2.
All runs used eight coils, complex64 and oneMKL on the virtual Xeon
Platinum 8573C. The explicit and shifted masks both acquire 1,408 points
and fold by six. They are different sampling operators. Each agreed with
its own independent FFT reference to relative error below 2.6e-7.

| Mask | Threads | Fold factorization | Width | Fold calls | Line calls | Median ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Explicit | 1 | 6 | 128 | 1 | 0 | 53.19 |
| Explicit | 4 | 6 | 128 | 1 | 0 | 23.66 |
| Shifted | 1 | 3 × 2 | 32 | 96 | 64 | 243.56 |
| Shifted | 4 | 3 × 2 | 16 | 192 | 128 | 89.51 |

Counts per application include all workers. The explicit control combines
both directions and all eight coils in one fold call. In the shifted case
each strip of each coil has five calls in order. The first fold reduces
by two, a line transform of length 64 precedes the combined fold by three,
and a second line transform precedes expansion by two. The operator's
factor list is stored in composition order, so its fold list reads
`[3, 2]` and its unfold list `[2, 3]`.

## Interpreting the intervals

The probe starts inside the CPU fold routine and, separately, after the
fold dispatch in the single-pass runner. These latter intervals include
the pass body and exclude earlier setup. For each category, take the
union of its intervals and divide by the measured wall time of that call.
The combined middle fold took 5.09–5.51% on one thread. All timed bodies
together covered at least 99.76% on that thread for the shifted pattern.
On four threads the line and fold intervals overlap, so adding their
percentages double counts elapsed time. The ordered fold wait counter
was zero throughout. This counter does not measure other waits.

For each outer call the table has 64 places, with up to two samples per
place. The recorded `each / row` is 66. At this revision `fold` calls
`fold_run` once per place and row when the width is between 8 and 256.
That implies 64 × 66 × 32 = 135,168 calls per direction on one thread
and twice as many at four threads. This is a useful quantity to compare
when forcing different strip widths and coil groupings. The trace alone
cannot separate indexing overhead, data movement and arithmetic or
establish which alternate schedules are legal.

## Reproduction

Use the matching native build and run each invocation in a fresh process.
The probe compiles a temporary translation unit and leaves the runtime
sources intact. Each process warms up once, then records three calls.
Keep these diagnostic times separate from production evaluations.

```sh
export PYTHONPATH="$target/src:$target/src/tests" OPENBLAS_NUM_THREADS=1
for n in 1 4; do
  for pattern in explicit shifted; do
    OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n python -m bench.schedule_fold_trace \
      3x2-control --threads "$n" --pattern "$pattern"
  done
done
python -m unittest bench.test_schedule_fold_trace
```
