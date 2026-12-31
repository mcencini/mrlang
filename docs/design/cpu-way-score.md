# Ranking named CPU executions (#412)

From the repository root, replay the two development runs with

```sh
python -m bench.schedule_way_score docs/design/data/cpu-named-{1,2}.jsonl --trials 3
python -m bench.schedule_way_score docs/design/data/cpu-four-{1,2}.jsonl --trials 3
```

Each alternative now has both a plan and an execution strategy. The
suffix after ` / ` distinguishes ways to execute the same sequence of
passes. This expands the comparison set relative to the earlier
[plan study](schedule-rank.md). The denominator for loss is the fastest
median of all numerically valid named executions of the same product.

The scorer requires complete, paired timings and numerical checks. It
rejects repeated seeds within a run, mixed execution contexts and changes
in product, enumeration, or first listed execution between runs.
The shuffle seed may
change. The two runs contain the same development products.

## Prediction and pruning

Use the eight base features and paired ridge fit in the plan study.
Add log2(part count), log2(sum of pass counts over group leaders) and
one indicator per execution suffix relative to `passes`. The group
leader count comes from the native `launches` field. On CPU it describes
grouping and does not measure launches. Check expanded pass and part
counts against the native metadata. A strategy absent in a training
fold gets zero weight on its indicator.

Group products by sorted spatial triples and assign groups to five folds
in lexicographic round-robin order. Fit only on the other four folds of
run 1 and reuse those same weights for the same group in both runs.
Run 2 checks repeatability. Products in these runs have also appeared in
plan-level development work, so neither run establishes transfer.

Compare the first listed execution (the JSON output calls this `native`),
minimum traffic estimate and minimum learned score. The automatic path
is timed separately. Its launch metadata differs from the first listed
entry on 43249 and 43303 with one worker. This comparison uses the named
set only. Break ties in enumeration order. For both rankings, retain the
first entry plus up to two other names in rank order. The oracle then picks
the fastest retained median using the evaluation rounds themselves.
This measures the best possible result after pruning. A practical
selector still has to identify the winner and pay for any trials.

## One worker

The 128 products span 92 spatial groups and 528 eligible names
(334 passes, 130 strips, 64 parts). Each run uses eleven rounds per
name on one CPU thread. Minimum estimated traffic always selects the
first listed entry. Each shortlist policy keeps 355 names across the
suite. Only 67 products have enough alternatives to prune.

| Run | Choice | Within 5% of 128 | Mean loss | p95 loss | Worst loss |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | First listed or traffic | 106 | 3.35% | 17.99% | 66.57% |
| 1 | Grouped score | 100 | 4.27% | 19.17% | 71.67% |
| 1 | Traffic shortlist oracle | 125 | 0.25% | 1.18% | 9.81% |
| 1 | Score shortlist oracle | 125 | 0.31% | 1.62% | 9.53% |
| 2 | First listed or traffic | 107 | 3.58% | 21.19% | 66.87% |
| 2 | Grouped score | 104 | 4.31% | 21.45% | 118.47% |
| 2 | Traffic shortlist oracle | 128 | 0.10% | 0.00% | 4.61% |
| 2 | Score shortlist oracle | 126 | 0.45% | 0.00% | 38.43% |

The learned score loses coverage in both runs. On product 43219 the
score shortlist keeps the LINE plan with `parts` but drops the same
plan with `strips`, the repeat winner. Even perfect selection would
lose 38.43% there. The traffic shortlist preserves enough alternatives
to allow 95% within 5% and at most 20% worst loss on both runs. No
tested prediction achieves those targets.

## Four workers

Fit again on four-worker run 1 with the same folds and features.
There are 475 eligible names (334 passes, 77 strips, 64 parts), with
342 retained across 128 products and 62 products subject to pruning.
Traffic again selects the first entry.

| Run | Choice | Within 5% of 128 | Mean loss | p95 loss | Worst loss |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | First listed or traffic | 101 | 5.24% | 38.80% | 63.31% |
| 1 | Grouped score | 105 | 4.28% | 31.19% | 63.31% |
| 1 | Traffic shortlist oracle | 127 | 0.15% | 0.00% | 19.25% |
| 1 | Score shortlist oracle | 128 | 0.04% | 0.00% | 4.69% |
| 2 | First listed or traffic | 93 | 8.41% | 49.05% | 114.91% |
| 2 | Grouped score | 100 | 5.88% | 40.66% | 97.30% |
| 2 | Traffic shortlist oracle | 126 | 0.43% | 0.00% | 39.21% |
| 2 | Score shortlist oracle | 126 | 0.38% | 0.00% | 39.21% |

The grouped score improves coverage in both four-worker runs. Both
shortlist policies still lose 39.21% on 43225 in the repeat. The
fastest execution over all eleven rounds uses LINE with `passes`.

## Three trial rounds

The split replay chooses the lowest median from the first three rounds
among at most three retained names. Evaluate on the remaining eight
rounds, including for the baseline and the fastest eligible denominator.
Each cell compares the first listed execution with traffic shortlist
trials. This replay excludes the cost of the trials themselves.

| Workers | Run | Within 5% of 128 | Mean loss | Worst loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 104 → 119 | 3.25% → 1.77% | 43.58% → 43.58% |
| 1 | 2 | 106 → 112 | 4.78% → 3.26% | 124.10% → 124.10% |
| 4 | 1 | 101 → 106 | 5.57% → 5.25% | 72.26% → 158.36% |
| 4 | 2 | 94 → 106 | 10.38% → 5.74% | 147.66% → 134.50% |

Trials improve coverage and mean loss on every split. They can still
misrank a retained winner. On 43218 with four workers in run 1 the
first three rounds favor the plan with two adjacent ROUND1 passes.
The first listed execution with one ROUND1 is fastest over the next
eight rounds and the trial pick takes 2.58 times as long. Neither
worker count meets both targets.
