# Does diversity improve CPU shortlists? (#412)

Keep estimated traffic as the baseline. Diversifying pass sequences
reduced coverage in all four comparisons. Prioritizing a different
traversal changed only one product across both worker counts. Even
where the learned ranking improved the best retained alternative,
three trial rounds often missed it.

## Design

Run `python -m bench.schedule_diverse_trials`. Use the four #449
[trial-order recordings](cpu-trial-order.md) of products with more than
three eligible names. Each policy starts with the first listed name
and fills two slots. Break ranking ties in native order.

- **Traffic** prefers lower estimated bytes moved.
- **Sequence** prefers a new plan name before the traversal suffix.
  **Traversal** prefers a new suffix. Both otherwise follow traffic.
- **Balanced** maximizes how many of two attributes are new to the
  shortlist, the set of pass kinds and the traversal. Break ties by
  preferring a new set of kinds, then a new sequence, then lower traffic.
- **Trained** uses the [named CPU ranking](cpu-way-score.md) fit on
  earlier build recordings `cpu-named-1.jsonl` or `cpu-four-1.jsonl`
  for the same worker count. Exclude the target's entire spatial fold
  from training, including every permutation of its grid. Score current
  metadata with those weights. **Trained balanced** uses that ranking
  to break structural ties in balanced selection.
- **Reserve** keeps the first two traffic choices, then takes the
  highest ranked remaining trained candidate with a new set of pass
  kinds if possible. This exploratory variant followed inspection of
  traffic misses.

Only the traffic shortlist has isolated measurements. Compare policies
on the same interleaved full-pool trials using just three samples per
retained name. Pick the lowest median or lowest minimum. Evaluate on all
eleven separate rounds in the other process against the fastest median
in the entire named pool. The oracle uses those evaluation medians
to select among the three. It bounds the loss due to pruning alone.
Reversing the direction reuses the recordings.

## Products within 5% of the fastest eligible median

Cells give **oracle / median / minimum** counts. Each one-worker column
covers 67 products. Each four-worker column covers 62.

| Shortlist | One, 0 → 1 | One, 1 → 0 | Four, 0 → 1 | Four, 1 → 0 |
| --- | ---: | ---: | ---: | ---: |
| Traffic | 66 / 61 / 63 | 66 / 61 / 65 | 60 / 43 / 44 | 60 / 42 / 44 |
| Sequence | 64 / 60 / 62 | 63 / 60 / 62 | 57 / 39 / 40 | 57 / 39 / 40 |
| Traversal | 66 / 61 / 63 | 66 / 61 / 65 | 61 / 43 / 44 | 61 / 42 / 45 |
| Balanced | 62 / 55 / 57 | 61 / 58 / 60 | 54 / 42 / 37 | 56 / 38 / 44 |
| Trained | 65 / 60 / 61 | 65 / 61 / 64 | 61 / 41 / 42 | 60 / 40 / 44 |
| Trained balanced | 62 / 53 / 57 | 61 / 58 / 60 | 57 / 41 / 38 | 57 / 39 / 43 |
| Reserve | 65 / 60 / 61 | 65 / 61 / 64 | 61 / 41 / 42 | 60 / 40 / 44 |

At four workers forward, trained ranking reduces the worst oracle
loss from 13.8% to 6.5%, but median selection drops from 43 to 41
products within 5%. In reverse the worst traffic oracle loss is
36.4% on 43285. Its first three names cover three traversals of the
same ROUND sequence. The fastest evaluation uses LINE with `parts`.
Prioritizing sequence diversity produces a worse miss elsewhere,
57.1% on 43217. These recordings give no evidence of a robust
improvement from replacing the traffic shortlist.
