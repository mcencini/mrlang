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

## What the two outer folds repeat

Count a sample once each time it contributes to a reduction or receives an
expanded value. For eight coils there are 8 × 66 × 128 × 128 = 8,650,752
complex samples per outer direction. The middle fold works on half that
grid in each direction. Thus the outer pair handles twice as many samples
as the middle pair, yet its measured time on one thread was 15.2–16.6
times as long. The outer pair also executes six times as many `fold_run`
bodies. The middle call handles both directions at 1,408 places per strip,
while each outer call visits 64 × 66 places in just one direction.

The shifted trace has one coil per item group. In `any.cu` at 4b62956a,
`strips` runs each group through the strip before moving to the next.
For each coil the outer passes read the input and update the output over
the same spatial region. In complex64 a whole image is 8.25 MiB. Across
coils the logical input reads and output writes are 66 MiB each, plus
57.75 MiB of output reads for seven additions when the first coil
overwrites. Map reads account for another 66 MiB each way. A 16-wide
strip touches 128 contiguous bytes of a 1,024-byte row at a time. The
two samples meeting at a short place lie 64 such rows apart. In
`fold_run`, looking eight samples ahead advances four items for a pair,
so the prefetch guard fails on these single-item calls. These counts
describe source accesses. Cache hits, write allocation and actual memory
bandwidth were not measured.

The [listed symbol](data/cpu-routes-404.jsonl) for this input,
`mrlang_k_00ea5ef12c91c15b7c19`, calls `fold_normal` in
`runtime/cuda/lines/fold.cuh`. Its CPU path `folded_host` partitions the
22 independent groups of three partitions, keeping the full length-64
transform within each task. For 3 × 2 × 64 = 384 places its 512 KiB
sizing formula gives chunks of 56, 56 and 16 readout positions, or 66
tasks. `FoldedPiece::take` loads and phases the input once into local
storage. The coil loop accumulates locally and `put_down` writes the
result once. This still moves data through scratch and reads the maps,
but it moves repeated input and output access into a compact tile. A
general search candidate is to tile independent groups identified from
the fold tables along with the untouched readout. Require disjoint
outputs, complete transform lines and the same coil reduction order.

### First counter to add

Check the expansion branch in `fold_run` before attributing the loss to
the FFT or choosing a tile size. The direct store requires an empty
`f.out.w` list. A phase in addition to the coil map can leave a weight
there after `shared`. On the scratch path the first item clears
`p.n * MRLANG_FOLD_RUN` complex entries, then uses only `some` entries
at each sample offset. With two samples and a capacity of 256 this
clears 4,096 bytes per run for 512 or 256 active bytes. **If every outer
expansion takes that path**, cumulative clears would total 528 MiB at
one thread and 1,056 MiB at four, for 66 MiB of active entries in either
case. The same small buffer can be reused many times.

The trace lacks the direct-store flag. Count scratch-path runs, cleared
bytes and active bytes separately. If confirmed, compare initializing
only the active spans with the current full clear while holding the plan
fixed. Check accumulation, conjugation, uneven final chunks and numerical
agreement before timing. This tests a general code generation change
independently of the search over group and strip layouts.
