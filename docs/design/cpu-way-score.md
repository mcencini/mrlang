# Ranking named CPU executions (#412)

From the repository root, replay the two development runs with

```sh
python -m bench.schedule_way_score docs/design/data/cpu-named-{1,2}.jsonl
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
entry on 43249 and 43303, so this comparison applies only to the named
set. Break ties in enumeration order. For both rankings, retain the
first entry plus up to two other names in rank order. The oracle then picks
the fastest retained median using the evaluation rounds themselves.
This measures the best possible result after pruning. A practical
selector still has to identify the winner and pay for any trials.

## Results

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
