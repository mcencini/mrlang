# Do isolated three-name CPU trials reproduce full-pool choices?

**The lowest median picked a different name on 25–42% of products**
when the shortlist ran alone versus among all runnable names. Isolating
the three names helped four-worker coverage in both recordings. On one
worker the direction changed. A replay of interleaved times gives an
imperfect estimate of how an isolated trial will choose.

## Paired development comparison

Use the [same development generator and retention rule](cpu-reliable.md)
on seeds 43200–43327. Include only products with more than three
runnable names. On one worker 67 products qualified with 374 names in
total. On four workers 62 qualified with 319 names. Keep the first
listed name and two others with the least estimated traffic, breaking
ties in enumeration order. The first listed name is the baseline. This
experiment does not measure the unnamed handle.

On each product, shuffle the full list and project each permutation
onto the three retained names. Time two blocks using the same handles,
inputs and output. In the **isolated** block only the three retained
names run. In the **all** block all names run but only those same three
times per round enter the choice. Each block has two warmups and three
measured rounds. Run the isolated block first for even seeds in process
0 and odd seeds in process 1. Parity also selects the product family,
so the order reversal matters.

Evaluate both choices against the same eleven fresh full-pool rounds
in the opposite process, with a different shuffle seed and two more
warmups. The reverse comparison reuses the same two recordings.
The blocks share runtime state. Ordinary run-to-run noise contributes
to changes alongside order effects.

## Products within 5% of the fastest named median

Each pair gives isolated / all. Changed counts disagreements between
the two blocks on the same product. The agreement rule switches only
if the median and the paired median ratio plus one median absolute
deviation choose the same name. The oracle uses evaluation times to
pick among the three and shows the limit from pruning.

| Workers | Trial → evaluation | Products | Baseline | Median | Changed | Agreement | Changed | Oracle |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 → 1 | 67 | 52 | 62 / 61 | 17 | 61 / 60 | 13 | 66 |
| 1 | 1 → 0 | 67 | 52 | 56 / 61 | 26 | 57 / 59 | 19 | 66 |
| 4 | 0 → 1 | 62 | 42 | 45 / 43 | 26 | 46 / 44 | 19 | 60 |
| 4 | 1 → 0 | 62 | 45 | 50 / 42 | 20 | 49 / 47 | 18 | 60 |

A harmful switch was over 5% slower than the baseline in evaluation.
On four workers the isolated median made 11 and 8 harmful switches.
Agreement cut these to 6 and 4, yet its worst losses relative to the
fastest name were 88.6% and 143.8%. Even the three-name oracle missed
the 20% worst-loss target in the reverse direction (36.4%). Trial
stability and retention both matter.

The median sum of nine timed calls in isolation was 0.675 and 0.724 ms
with one worker, 1.125 and 0.809 ms with four. Full blocks took 1.296
and 1.476 ms, 1.777 and 1.629 ms respectively. These totals exclude
setup, numerical checks, warmups and choice overhead.

## Reproduction

Run `python -m bench.schedule_trial_order` for all five rules and the
oracle on the four archives under `docs/design/data/cpu-trial-order-*.jsonl`.
Run `python -m unittest bench.test_schedule_trial_order` for offline checks.
For fresh trials use the [83757ef8 processor build](cpu-fold-limits.md),
including its runtime and environment. Each overwrite returned the
provided buffer and agreed with the complex128 factor chain to relative
maximum error below 1.13e-6 in the preflight checks.

```sh
for n in 1 4; do
  cpus=4
  if [ "$n" = 4 ]; then cpus=0-3; fi
  export MKL_NUM_THREADS=$n OMP_NUM_THREADS=$n
  for i in 0 1; do
    taskset -c "$cpus" python -m bench.schedule_trial_order \
      --library "$OUT/lines_cpu.so" --threads "$n" --repeat "$i" \
      > "$OUT/cpu-trial-order-$n-$i.jsonl"
  done
done
```
