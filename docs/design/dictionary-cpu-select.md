# Choosing a dictionary for repeated CPU fits (#254)

`mr.tune_dictionary(atoms, example, values, matches=2, projections=41,
max_value_rmse=0.02, budget=150_000)` returns a plan. Reuse
`plan.dictionary` with `match`, `project` or `mr.priors.InDictionary`.
Keep the table fixed. Calibrate with the same coefficient axis, image
layout, dtype, CPU and worker count as the workload. Use ordinary
`mr.Dictionary` directly for a one-off full-precision fit.

## What is allowed

* By default only ordinary matching is eligible. Supplying either limit
  explicitly allows rounded FP16 directions scored in FP32. Limits apply
  to the supplied image. If no representation qualifies, selection fails.
* `max_label_change` limits the fraction of voxel labels that may differ
  from ordinary matching. Zero still allows projection and scale differences.
  One explicitly accepts any label changes and permits skipping the ordinary
  reference when its minimum storage exceeds the budget.
* `max_value_rmse` limits each supplied real parameter map's RMS drift
  against ordinary matching, in its own units. The worst column decides.
  If supplying both limits, both must pass. These are calibration checks.
  For iterative use, verify the final image and maps separately.
* `budget` in bytes applies to retained tensor storage of the selected
  object after preparing the requested operations. Count unique storage
  including values, normalized rows, native formula tables and indices.
  Sharing existing formula tables can change the total. The budget excludes
  peak calibration storage, scratch, input images and outputs. A required
  accuracy comparison builds the ordinary reference even if it cannot be
  selected. New layouts or derivative paths can allocate further tables.

## Timing

Admit ordinary, [exhaustive compact](dictionary-cpu-large.md),
[ordered](dictionary-cpu-ordered.md) and [regrouped](dictionary-cpu-regroup.md)
search where supported. The last two need more than 512 rows, up to eight
coefficients and an updated CPU formula module. Skip candidates known to
exceed the budget and recheck actual retained bytes after first use.

For each eligible candidate, time construction and the first call of each
requested operation. Add the warm median for each remaining call. Use a
fresh copy of the input for every projection, excluding restoration from
timings. Ties keep the earlier method. A trial may stop when filling all
remaining timings with zeros would still lose. Rejected methods receive
no warm calls. Inspect `plan.trials`, `plan.rejected` and `plan.chosen`.
Zero warm times indicate unused or skipped measurements. The choice
estimates the requested mix. `plan.tuning_ns` measures actual calibration
including the prepared winner and discarded work.

## CPU development evidence

Run `MRLANG_WISDOM=0 taskset -c 2 python -m bench.dictionary_cpu_select`.
[Raw results](data/dictionary-cpu-select.jsonl) cover 4,096 atoms, four
coefficients, one thread and the same 24 × 24 SENSE fixtures at 40 dB.
After a separate warmup case, tune on the initial eight-step CG image for
two matches and 41 projections with five warm rounds, no storage cap and
a 0.02 per second rate RMSE limit. Compare with eight rotated full
reconstructions per method, including dictionary creation, initial match,
40 FISTA iterations and final fit. These fresh timings exclude calibration.
The CPU was shared. They do not predict other machines or thread counts.

| Seed | Atoms | Input | Selected | Calibration ms | Selected median ms | Fastest median ms |
|---:|---|---|---|---:|---:|---:|
| 254 | Real | Ordered | Ordered | 45.56 | 32.50 | 32.50 |
| 254 | Complex | Ordered | Regrouped | 220.83 | 37.80 | 37.80 |
| 254 | Real | Shuffled | Regrouped | 90.74 | 32.94 | 32.94 |
| 254 | Complex | Shuffled | Regrouped | 102.87 | 44.72 | 43.03 |
| 255 | Real | Ordered | Regrouped | 59.10 | 30.98 | 29.79 |
| 255 | Complex | Ordered | Ordered | 94.30 | 43.28 | 39.88 |
| 255 | Real | Shuffled | Regrouped | 69.75 | 33.61 | 33.61 |
| 255 | Complex | Shuffled | Regrouped | 140.24 | 42.62 | 42.62 |

Five choices were fastest, seven within 5%. The largest gap was 8.5%.
Calibration used 136 of 160 possible warm rounds. It cost more than an
individual selected reconstruction in every case. Reuse is essential.

On these densely spaced rows, rounded labels changed on 61–73% of
initial voxels and 78–89% of final voxels. Final rate drift ranged from
0.00463 to 0.00977 per second RMS and relative image differences from
0.079% to 0.106% versus ordinary matching. All three compact methods
produced identical final labels and images. A task needing stable IDs
should set the label limit explicitly.
