# CPU pairwise plan ranking (#412)

The paired score gained one product within 5% on grouped development folds.
That gain disappeared on the repeat. Worst losses failed the 20% target
in both runs. Keep the native default.

## Reproduction and scope

Run `python -m bench.schedule_rank` from the repository root. This offline
experiment reads only the two archived #419 development files
`docs/design/data/cpu-plan-trials-{1,2}.jsonl`. Each has 128 products and
352 eligible plans (2 singleton products, 77 with two choices, 49 with
four). It uses the validation in `schedule_score.observations` and checks
that cases, candidates and defaults agree between runs. Run 2 repeats the
same products and was previously analyzed. It checks repeatability only.

Sort the three spatial dimensions within each product, ignoring leading
channels and direction. Assign the 98 unique triples in lexicographic
order to five folds round-robin, keeping permutations together. Fit on
the other four folds of run 1 for each prediction. For run 2, reuse those
weights or use one fit on the entirety of run 1.

For every unordered eligible pair A and B in a training product, regress
the median over aligned rounds of ln(time A / time B) on the feature
difference A minus B. Average squared errors within each product before
summing, so a four-plan case gets the same weight as a two-plan case.
Add a ridge penalty of 10% of each training Gram diagonal entry times
its squared coefficient. Constant differences of zero give zero weight.
Rank by increasing dot product, breaking ties in enumeration order.

The table gives the full run 1 fit. Pass counts expand both part and
pass repetitions in the recorded names. Only shape-preserving 3-D
LINE, ROUND, INNER and COPY plans are in scope.

| Feature | Weight |
| --- | ---: |
| log2(moved bytes) | 0.140505 |
| log2(1 + work bytes) | 0.015241 |
| log2(pass count) | 0.159468 |
| ROUND fraction | 0.077086 |
| INNER fraction | 0.221378 |
| Fraction on last axis (ROUND2, LINE2, INNER) | 0.298109 |
| Sum of log2(axis length) over ROUND passes divided by pass count | 0.015226 |
| ROUND fraction times log2(spatial volume) | 0.012809 |

## Results

Loss is picked median time divided by fastest eligible median time minus
one, using all eleven evaluation rounds. Minimum traffic agrees with
the native choice. The target is 95% of products within 5% of best.

| Evaluation | Within 5% of 128 | Mean loss | p95 loss | Worst loss |
| --- | ---: | ---: | ---: | ---: |
| Run 1 native | 113 | 1.852% | 12.44% | 45.48% |
| Run 1 grouped | 114 | 1.703% | 11.44% | 45.48% |
| Repeat native | 112 | 3.665% | 21.61% | 139.28% |
| Repeat grouped | 112 | 3.657% | 21.61% | 139.28% |
| Repeat full fit | 112 | 3.657% | 21.61% | 139.28% |

The grouped score changes three choices. It fixes 41242 on both runs,
but 41200 loses 5.84% on the repeat and 41324 slows slightly both times.

A separate replay keeps the default plus up to two alternatives in rank
order. Pick the fastest by median over the first three rounds, then score
all methods on the remaining eight rounds. Native and score alone both
reach 117/128 on run 1 and 106/128 on the repeat (full fit). Trials with
either traffic or paired ranking drop those to 105 and 100. Worst loss
rises from 60.35% to 79.45% on run 1 and stays at 97.09% on the repeat.
This split gives no support for paying for short trials on this corpus.

## Recurring misses and structural follow-up

Both runs exceed 5% native loss on just four products. Each has three
ROUND passes per part and the same winner on both runs, six LINE passes
per part operating on the same axes in pairs. LINE estimates 1.67–2×
the traffic with unchanged workspace. Ranking by traffic misses this
tradeoff. The traces have no separate timings for the transform and
weight operations, so they cannot establish which operation causes it.

| Product | Native name after 3d | Winning LINE axes per part | Native loss run 1 | Repeat |
| --- | --- | --- | ---: | ---: |
| 41242 | `[round2 round0 round1+]` | 22 00 11 | 21.71% | 6.89% |
| 41276 | `[+round2 round1 round2+]` | 22 11 22 | 6.98% | 40.49% |
| 41285 | `[2*round1 round0]` | 11 11 00 | 12.44% | 9.60% |
| 41327 | `3*[round2 2*round0]` | 22 00 00 | 13.19% | 9.89% |

There are 26 products with three ROUND passes per part as default and
a six-LINE alternative per part. For instance, 41294 shares 41242's
native name but stays within 5% on both runs. The shared structure alone
gives little reason to switch.

Run `python -m bench.schedule_rank --rich` for full winner names and an
exploratory follow-up designed after examining both runs. It adds five
sums divided by pass count. For ROUND, accumulate log2 of nominal
row-major element stride, log2 of the odd factor left after stripping
powers of two from axis length, adjacent repeats on the same axis within
a part, and row operations (`+`). For LINE, count load and store weights
beyond the first on each pass. These are structural proxies. The fit
still uses run 1 only and the same five spatial folds.

| Evaluation | Within 5% of 128 | Mean loss | p95 loss | Worst loss |
| --- | ---: | ---: | ---: | ---: |
| Run 1 grouped | 107 | 2.266% | 13.19% | 30.81% |
| Repeat grouped | 111 | 3.725% | 14.20% | 139.28% |
| Repeat full fit | 112 | 3.665% | 19.78% | 139.28% |

The richer grouped score corrects only 41285 among the four recurring
misses. It also incurs new losses, including 18.42% and 10.04% on 41233
across the two runs. Keep these features experimental.
