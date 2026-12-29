# Do back-to-back calls stabilize CPU trials?

**Spreading 27 calls over nine rounds gave more repeatable choices than
timing nine batches of three calls.** With cyclic order on one worker,
12 of 67 products changed their choice between recordings over nine
rounds, against 23 with batches. On four workers the counts were 17 and
30 of 62. The extra calls did little for four-worker accuracy compared
with just nine calls.

## Design

These are the development products with more than three runnable names
from the [trial order study](cpu-trial-order.md). Keep the first named
plan and the two other names with lowest estimated traffic. Test six
blocks per product in a shuffled sequence, reversing the sequence in
the second process. Before each block, warm up with two rounds of one
call per name. Then time these alternatives.

- **Short** takes three rounds of one call per name, nine calls total.
- **Batch** takes three rounds with three consecutive calls under each
  timer, 27 calls total.
- **Long** takes nine rounds of one call per name, also 27 calls total.

Shuffle draws a permutation each round. Cycle takes the first shuffle
in each group of three rounds and rotates it one place per round. Each
name occurs in each position once per group. Short and batch use the
same orders as the first three long rounds. Pick the name with the
lowest median elapsed time, preserving shortlist order for ties.

The evaluation times come from separate processes in the earlier study.
Match recordings 0 and 1 by index and compare every pick to the lowest
eleven-round median across **all** eligible names. No evaluation times
enter selection. These repeated measurements reuse products and runtime
state within each trial process.

## Results

Changed counts products whose selected name differed between recordings.
All other cells give recording 0 then 1. Within counts products at most
5% slower than the fastest name. Harms count choices over 5% slower than
the first name. Worst is maximum loss relative to fastest. Cost is the
median sum of timed milliseconds per product, excluding setup and
warmups. Scatter is the median across product/name pairs of the median
absolute deviation divided by the median timed duration. Estimates from
three and nine samples have different small-sample behavior.

### One worker, 67 products

| Block | Changed | Within | Harms | Worst | Cost ms | Scatter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shuffle short | 21 | 61, 59 | 1, 2 | 9.2%, 13.0% | 0.690, 0.666 | 0.8%, 0.7% |
| shuffle batch | 24 | 60, 54 | 3, 7 | 19.4%, 21.6% | 2.188, 2.499 | 1.3%, 1.6% |
| shuffle long | 13 | 63, 62 | 0, 0 | 15.7%, 13.0% | 2.173, 2.384 | 1.3%, 1.1% |
| cycle short | 16 | 64, 60 | 1, 1 | 19.4%, 13.0% | 0.659, 0.738 | 0.7%, 0.9% |
| cycle batch | 23 | 59, 57 | 4, 4 | 18.5%, 20.8% | 2.251, 2.417 | 1.5%, 1.6% |
| cycle long | 12 | 65, 64 | 0, 0 | 8.3%, 13.0% | 2.312, 2.268 | 1.4%, 1.1% |

### Four workers, 62 products

| Block | Changed | Within | Harms | Worst | Cost ms | Scatter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shuffle short | 20 | 43, 42 | 13, 12 | 202.5%, 123.7% | 0.814, 0.866 | 5.0%, 5.3% |
| shuffle batch | 27 | 45, 38 | 11, 15 | 202.5%, 153.3% | 2.364, 2.370 | 6.1%, 5.3% |
| shuffle long | 15 | 45, 45 | 9, 9 | 202.5%, 88.6% | 2.516, 2.422 | 8.6%, 9.8% |
| cycle short | 18 | 47, 42 | 11, 10 | 202.5%, 119.4% | 0.835, 0.723 | 4.5%, 4.9% |
| cycle batch | 30 | 41, 35 | 16, 16 | 202.5%, 123.7% | 2.408, 2.135 | 5.0%, 7.5% |
| cycle long | 17 | 44, 42 | 12, 10 | 202.5%, 119.4% | 2.387, 2.255 | 8.4%, 8.3% |

At one worker the long cyclic block reached 95% within 5% with worst
loss below 20% twice. Swapping the two evaluation recordings gave
64 and 65 within 5%. This is a development subset. On four workers
swapping the evaluations gave 46 and 44 for long cyclic, against 43
and 43 for short cyclic. Small rankings between these blocks depend
on the evaluation recording.

The repeated 202.5% loss came from seed 43284. All six blocks in the
first four-worker process chose the version with two middle rounds
(`2*round0`). Its long cyclic trial median was 62.25 µs against 67.04 µs
for the first name. The independent evaluation gave 256.59 versus
84.82 µs. The other evaluation gave 83.54 versus 88.77 µs. A stable
trial winner can still have unstable evaluation times.

## Reproduction

Run `python -m bench.schedule_trial_batches` to read the four
`docs/design/data/cpu-trial-batches-*.jsonl` archives and their matched
trial-order evaluations. Run `python -m unittest bench.test_schedule_trial_batches`
to check balance, budgets and matching. Fresh trials require the same
[83757ef8 build and environment](cpu-fold-limits.md). The generator
checks candidate names and metadata against the archived enumeration
and each shortlisted output against a complex128 factor chain. The
largest relative maximum error was below 1.13e-6.

```sh
for n in 4 1; do
  cpus=4
  if [ "$n" = 4 ]; then cpus=0-3; fi
  export MKL_NUM_THREADS=$n OMP_NUM_THREADS=$n
  for i in 0 1; do
    taskset -c "$cpus" python -m bench.schedule_trial_batches \
      --library "$OUT/lines_cpu.so" --threads "$n" --repeat "$i" \
      > "$OUT/cpu-trial-batches-$n-$i.jsonl"
  done
done
```
