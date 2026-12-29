# Can one fixed CPU choice work in both four-worker recordings?

**Even perfect knowledge of both recordings cannot produce a fixed
choice per product meeting the target on both.** Among 62 development
products, only 51 have any eligible name within 5% of the fastest in
both evaluations. The three-name shortlist reduces that to 48.
Coverage of 95% requires 59 per recording. Two sets of 59 among 62
must overlap on at least 56 products.

For each name compute its loss in each recording, the named median
divided by the fastest eligible median minus one. Minimize the larger
loss over names separately for each product. Even with the full pool
this lower bound exceeds 20% for three products, 43228 (25.7%), 43285
(36.4%) and 43299 (32.6%). This result concerns reuse of one choice
on these recordings. A method that makes a new choice for each
execution environment faces a different question.

## Separate unstable measurements from recurring misses

Run `python -m bench.schedule_worker_replay` on the four-worker
[trial batches](cpu-trial-batches.md) and [full evaluations](cpu-trial-order.md).
Each of six trial blocks in two #450 processes gives a choice from
the same three names. Evaluate each **fixed** choice on both #449
processes using eleven-round medians. No evaluation time enters the
choice. The baseline is the first listed name.

For a separate robust summary, divide each time by the median across
all eligible names in its evaluation round. Take the median of those
22 ratios for each name, then compare with the smallest such center.
This removes common multiplicative changes within rounds. It can
smooth away a bad recording and is only a diagnostic.

- For 43284, the first process's cyclic long median pick lost 202.5%
  in one evaluation and 0.3% in the other. The pooled loss was 17.5%.
- For 43290, the same trial block and rule lost 30.0% and 93.1%,
  with a pooled loss of 59.1%. This miss persisted.
- The oracle, allowed to reselect the best shortlisted name separately
  for each evaluation, reached 60/62 within 5% in both. Worst losses
  were 36.4% and 13.8%. Its pooled result was 61/62 with 7.9% worst.
  The baseline reached 45, 42 and 43 respectively.

## Which trial statistic helps?

Compare the median, minimum and inclusive first quartile of the same
timers. For three samples the quartile averages the two smallest.
For nine it takes the third smallest. Ties follow shortlist order.
A harm takes over 1.05 times the baseline time. A severe miss exceeds
20% loss against the fastest eligible name.

| Rule | Higher coverage than median | Fewer harms than median | Severe in only one | Severe in both | Severe pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Median | — | — | 158 | 62 | 64 |
| Minimum | 24/24 | 22/24 | 118 | 41 | 26 |
| Quartile | 20/24 | 18/24 | 150 | 50 | 48 |

The first two columns compare six blocks × two trial processes × two
evaluations. The last three count 744 fixed picks per rule (62 products
× 12 trial blocks across the two processes). These comparisons share
products, trials and evaluation samples. The minimum never increased
the harm count but increased worst loss in three comparisons.

### Cyclic minimum picks and timing budget

Pairs refer to evaluation processes 0 / 1 for the same fixed picks.
Cost is the median across products of summed timed calls. It excludes
warmups, setup and choice overhead and is identical across rules.

| Trial block | Trial process | Calls | Cost ms | Within 5% | Harms | Worst loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0 | 9 | 0.835 | 50 / 46 | 6 / 8 | 143.8% / 153.3% |
| Short | 1 | 9 | 0.723 | 46 / 44 | 10 / 10 | 202.5% / 94.5% |
| Long | 0 | 27 | 2.387 | 51 / 51 | 3 / 2 | 143.8% / 82.2% |
| Long | 1 | 27 | 2.255 | 50 / 50 | 5 / 4 | 202.5% / 82.2% |

Using the minimum adds no timed calls. Longer trials still leave
substantial losses and cannot resolve disagreements between evaluations.
