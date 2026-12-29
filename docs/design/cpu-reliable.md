# Can three CPU trial rounds predict a repeat? (#412)

Requiring two trial statistics to agree made choices more repeatable.
Between recordings, the raw median changed its pick on 30 of 128 products
with one worker and 34 with four workers. Agreement reduced those counts
to 22 and 20. It also missed some useful switches. No practical selector
reached the target of 95% within 5% of best with at most 20% worst loss.

Run `python -m bench.schedule_reliable` for the [named CPU development
pools](cpu-way-score.md), files `cpu-named-{1,2}.jsonl` and
`cpu-four-{1,2}.jsonl`. Each direction selects on one recording and
evaluates on all eleven rounds of the other, with different shuffle
seeds. The reverse direction reuses the same products and recordings.
The baseline is the first listed name. The separately timed automatic
call stays outside the named pool.

Keep the baseline and up to two other eligible names in estimated traffic
order. Break ties in shortlist order. Using the first three rounds only,
compare these rules on identical samples.

- **Median** chooses the lowest median time.
- **Paired** divides each time by the baseline time from the same round
  and chooses the lowest median ratio.
- **Guarded** minimizes median ratio plus one median absolute deviation
  of the ratios. This penalizes scatter without claiming a confidence bound.
- **Agreement** switches only when median and guarded pick the same name.
  I added this exploratory rule after observing 165% worst loss with the
  guarded rule on four workers in reverse.
- The **oracle** uses the evaluation recording to choose within the
  shortlist. It measures the limit imposed by pruning.

## Products within 5% of the fastest eligible name out of 128

| Workers | Trial → evaluation | Baseline | Median | Paired | Guarded | Agreement | Oracle |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 → 2 | 107 | 118 | 119 | 115 | 113 | 128 |
| 1 | 2 → 1 | 106 | 115 | 114 | 116 | 117 | 125 |
| 4 | 1 → 2 | 93 | 105 | 106 | 107 | 105 | 126 |
| 4 | 2 → 1 | 101 | 104 | 102 | 110 | 112 | 127 |

## Cost of a wrong switch

Each cell gives raw median → agreement. A harmful switch takes over
1.05 times the baseline median in the evaluation recording. Loss is
relative to the fastest eligible median across the full named pool.

| Workers | Trial → evaluation | Harmful switches | Mean loss | Worst loss |
| ---: | --- | ---: | ---: | ---: |
| 1 | 1 → 2 | 4 → 4 | 1.49% → 2.12% | 32.57% → 40.31% |
| 1 | 2 → 1 | 5 → 1 | 2.49% → 1.92% | 71.67% → 66.57% |
| 4 | 1 → 2 | 9 → 6 | 5.72% → 5.50% | 114.84% → 114.84% |
| 4 | 2 → 1 | 16 → 3 | 4.27% → 2.87% | 68.62% → 68.62% |

Every practical trial method uses at most nine timed calls. Median sums
of sampled call durations range from 0.44 to 0.53 ms per product across
the four replays. Setup, warmups and decision overhead are excluded.
The archives interleave other eligible names during measurement, so this
simulation cannot establish actual tuning latency or a production gain.

## Sensitivity to trial order

Repeat the same choices separately on source rounds 4–6 and 7–9.
Each replay still uses only three rounds. Keep the entire opposite
recording for evaluation. Each cell gives raw median → agreement.

| Workers | Trial → evaluation | Harms 4–6 | Harms 7–9 | Within 5% 4–6 | Within 5% 7–9 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 → 2 | 5 → 5 | 8 → 2 | 117 → 113 | 110 → 114 |
| 1 | 2 → 1 | 8 → 1 | 5 → 3 | 114 → 116 | 116 → 114 |
| 4 | 1 → 2 | 12 → 5 | 14 → 8 | 99 → 99 | 100 → 97 |
| 4 | 2 → 1 | 19 → 6 | 17 → 9 | 98 → 107 | 103 → 105 |

Agreement only vetoes raw median switches, so harmful switches can
never increase. It removed at least one harmful switch in seven of
eight later comparisons but also vetoed useful switches in all eight.
Coverage improved in four, stayed flat in one and fell in three.
These windows share evaluation samples and products.
