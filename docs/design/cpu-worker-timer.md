# How often should four workers switch plans?

Requiring a challenger’s median to beat the baseline’s minimum reduced
regressions in all four comparisons. Coverage still fell short of the
59/62 target and the worst loss reached 153%. Keep this diagnostic
out of the runtime. [Fixed choices](cpu-worker-replay.md) also face
a limit from changing winners across processes.

## Measurements

Use the [trial order](cpu-trial-order.md) shortlist and preallocated
output. Check each shortlisted image against a complex128 factor chain.
On four workers, give each of three names one adaptive CPU timer per
turn for three turns. Use the build's actual `_choices._best` with
`least=1e-3, times=1`. Either keep the order or rotate by one name
each turn. Alternate which block starts by seed and recording parity.
Evaluate on the opposite #449 process's eleven-round medians for all
eligible names. These are exploratory rules on reused development
products. No evaluation times enter the individual decisions.

Each cell gives the count within 5% of fastest, then the count over
5% slower than the first listed name. The median and minimum columns
choose the smallest such statistic. Other columns start with the
minimum winner and fall back to the first name unless it beats the
first by a factor over 1.05 (margin), also wins by median (consensus)
or has a median below the first name's minimum (clear).

| Run and order | Median | Minimum | Margin | Consensus | Clear | Clear worst loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 fixed | 41 / 14 | 44 / 12 | 46 / 10 | 46 / 6 | 49 / 4 | 93.1% |
| 0 rotating | 41 / 14 | 48 / 11 | 47 / 10 | 45 / 10 | 46 / 8 | 153.3% |
| 1 fixed | 40 / 18 | 47 / 8 | 47 / 8 | 48 / 4 | 46 / 3 | 47.0% |
| 1 rotating | 39 / 17 | 45 / 12 | 50 / 6 | 45 / 9 | 52 / 2 | 53.5% |

The best shortlisted name by evaluation reaches 60/62 in each run.
Block medians range from 159 to 183 calls and 13.96 to 14.57 ms per
product including timer overhead and warmups. This excludes planning
and validation. The methods share the same samples within each block.
This measures isolated named calls and cannot predict whole-solve cost.

## Reproduction

Run `python -m bench.schedule_worker_timer` for the archived comparison.
To collect new trials use the [83757ef8 environment](cpu-fold-limits.md)
with the original library and two fresh processes.

```sh
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
for i in 0 1; do
  taskset -c 0-3 python -m bench.schedule_worker_timer \
    --library "$OUT/lines_cpu.so" --repeat "$i" > "$OUT/cpu-worker-timer-$i.jsonl"
done
```
