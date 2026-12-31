# Development reference tables for #412

Run from the repository root in Bash after fetching the development branch.

```bash
git fetch origin claude/project-thread-llp8l6
python -m bench.schedule_groups \
  <(git show 1be0ebf8:bench/schedule_data/groups-192.jsonl) \
  <(git show 1be0ebf8:bench/schedule_data/groups-256.jsonl)
```

The JSON report retains header provenance and matches cases by name and
direction. Each row gives median times in ms, both recorded peaks and the
passes minus hand peak in MiB when available. Divide passes by hand in each
turn, then take the median and median absolute deviation of those ratios.
A direction counts only when the observed time ranges are strictly disjoint.
This conservative check survives any reordering of the turns. Three turns
cannot establish statistical significance. Missing passes have no ratio.

## Memory scope

These peaks measure incremental allocations seen by PyTorch after
warmup. They exclude the library scratch retained by `scratch()` in
`runtime/cuda/lines/support.cu`. The [subsequent A40 measurements](https://github.com/mcencini/mrlang/issues/412#issuecomment-8184503117)
show why this matters. On the 256 plane adjoint both routes report
2 MiB through PyTorch. The hand route holds another 2 MiB of scratch,
the passes another 16 MiB. The comparison changes from a tie to a
14 MiB disadvantage for the passes. Count shared scratch once across
a solve. Do not mark the original table's peaks as full memory evidence
for point 4.

## A40 observations

The tables record script 3dddc787, libraries 8a35ccca plus #422 at cb0e8b53,
driver 580.196.07 and eight coils. All comparisons describe passes relative
to hand.

| Size | Slower | Faster | Overlap | Missing | Lower Torch peak | Same Torch peak | Higher Torch peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | 31 | 11 | 3 | 11 | 14 | 31 | 0 |
| 256 | 29 | 15 | 1 | 11 | 13 | 32 | 0 |

The 25% shot slab of 32 with a matrix has the largest normal gap at both
sizes. Paired ratios span 9.05–9.14× and 7.53–7.56× respectively, with
equal peaks. The plane and volume adjoints and the “alike, last, basis of 4”
normal reverse direction across sizes. The latter moves from 1.86× to 0.80×.
Missing routes cover five maps-from-kernels rows, five off-grid rows and
one real-volume filter forward per size.

These are development observations only. The tables lack forced plan IDs
and accuracy measurements. Keep them outside frozen evaluation and require
separate correctness and coverage evidence before retiring a route.
