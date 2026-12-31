# Does timing calibration transfer to isolated trials?

**Both earlier fits matched or improved coverage in all four isolated
comparisons.** The large misses on four workers remain. This is a
development check on repeated products across builds and processes.

Run `python -m bench.schedule_trial_transfer` to apply the [four timing
features](cpu-calibrated-trials.md) to the [new trial blocks](cpu-trial-order.md).
Fit each of the two earlier full-pool archives separately for each worker
count. For a given product, exclude its entire spatial fold from training.
Use rounds 1–3 of other products for features and 4–11 for labels.
Transfer the coefficients to the new three-round trials, keeping their
original shortlist order. No timing from the new recordings enters the
fit. Evaluate on all eleven independent rounds of the opposite new
process. Each direction uses the same two recordings.

## Isolated trials

Counts within 5% of the fastest named median. The final column is the
worst excess time for each fit. The oracle can choose the best of the
three retained names using evaluation times.

| Workers | Trial → evaluation | Products | Median | Fit 1 | Fit 2 | Oracle | Worst losses 1 / 2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0 → 1 | 67 | 62 | 62 | 63 | 66 | 13.0% / 13.0% |
| 1 | 1 → 0 | 67 | 56 | 62 | 61 | 66 | 15.5% / 15.5% |
| 4 | 0 → 1 | 62 | 45 | 46 | 47 | 60 | 88.6% / 82.2% |
| 4 | 1 → 0 | 62 | 50 | 52 | 52 | 60 | 143.8% / 143.8% |

In the same order, interleaving the full pool during trials gives
61, 61, 43 and 42 for the median, 63, 65, 45 and 45 for fit 1,
and 63, 65, 45 and 46 for fit 2. No single fit wins every comparison.
The two directions and both fitted models share evaluation samples.

## Two different four-worker failures

- **Timing instability.** For seed 43303 in direction 1 → 0, the
  round / passes trial took 38.6, 32.6 and 32.0 µs. Its evaluation
  median was 95.7 µs. Both fits picked it. The retained round / strips
  would take 42.5 µs, within 8.3% of the full-pool winner. A different
  trial decision could have avoided most of the loss.
- **Pruning.** For seed 43285 in that direction all three retained
  traversals used the same two rounds of transforms. The separated
  sequence using parts won outside the shortlist. Even a perfect
  selector among the three lost 36.4%. This exceeds the 20% worst-case
  goal before any timing noise in selection.

These observations motivate testing sequence diversity under the same
three-name budget. They do not justify promoting either fitted model.
