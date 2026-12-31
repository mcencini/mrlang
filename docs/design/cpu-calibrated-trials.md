# Calibrating three CPU trial rounds across products (#412)

Calibration improved coverage over the raw median in 11 of 12 development
comparisons. It lowered mean loss in 11, but worst loss rose in three.
On the first three rounds with one worker, selecting on run 1 and
evaluating on run 2, the calibrated choice put 123 of 128 products
within 5% of best. Its worst loss was 21.45%, above the 20% target.
Keep this experimental.

## Method

Run `python -m bench.schedule_calibrated_trials`. Use the same
[CPU recordings and budget](cpu-reliable.md) for all methods. Keep the
first listed execution plus up to two others by estimated traffic.
Collect three samples each. Resolve ties in shortlist order.

The trial-only model uses four statistics relative to the first entry.
They are the log ratio of medians, the median and median absolute
deviation of paired log ratios, and the log ratio of minima. The full
model adds the [plan and execution features](cpu-way-score.md) including
traffic, workspace, pass structure and execution strategy.

Fit the [pairwise ridge model](schedule-rank.md) separately per worker
count, source recording and trial window. Each training product with
alternatives gets equal total weight. For each pair, the label is the
median paired log time ratio on the eight **other** source rounds. Split
the 92 sorted spatial triples round-robin across five folds, keeping all
axis permutations together. Each prediction uses coefficients learned
on the other four folds. Rank by increasing predicted cost.

Evaluate against the fastest eligible median of the full named pool on
all eleven rounds of the opposite recording. Target times never enter
the fit or choice. This is development replay on previously studied
products. Reversing the recordings and changing windows reuse data.

## First three rounds

Counts give products within 5% of best out of 128. The last two columns
compare raw median → full calibration. Loss is picked median divided by
the fastest eligible median minus one.

| Workers | Source → evaluation | Median | Minimum | Trial-only | Full | Mean loss | Worst loss |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 → 2 | 118 | 121 | 121 | 123 | 1.49% → 0.85% | 32.57% → 21.45% |
| 1 | 2 → 1 | 115 | 118 | 118 | 117 | 2.49% → 1.45% | 71.67% → 21.51% |
| 4 | 1 → 2 | 105 | 109 | 108 | 106 | 5.72% → 4.61% | 114.84% → 97.30% |
| 4 | 2 → 1 | 104 | 104 | 108 | 109 | 4.27% → 2.98% | 68.62% → 49.70% |

The minimum baseline was added after the trial-only fits placed the
largest weight on the log ratio of minima. Simply choosing the lowest
observed time captures much of the gain. At one worker on 43231 the
full model selects `parts` over the retained `passes` execution of the
same plan, causing the 21.45% loss. At four workers on 43270 it misses
the retained LINE plan and loses 97.30%.

## Later trial windows

Each cell gives median / trial-only / full counts within 5%.

| Workers | Source → evaluation | Rounds 4–6 | Rounds 7–9 |
| ---: | --- | --- | --- |
| 1 | 1 → 2 | 117 / 121 / 119 | 110 / 115 / 115 |
| 1 | 2 → 1 | 114 / 120 / 115 | 116 / 116 / 111 |
| 4 | 1 → 2 | 99 / 108 / 101 | 100 / 104 / 103 |
| 4 | 2 → 1 | 98 / 107 / 107 | 103 / 108 / 113 |

With one worker, rounds 7–9 forward, worst loss rises from 39.7% to
94.4% under both fits. Extra plan features have no consistent advantage.
These comparisons exclude calibration, setup and trial overhead.
