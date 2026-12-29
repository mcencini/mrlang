# Does the paired CPU score transfer to new development draws?

Keep the native default for now. The [pairwise score](schedule-rank.md)
changed just six choices. Mean loss fell from 2.16% to 1.84% and from
1.62% to 1.40%, but the worst misses stayed put. The target would require
at least 122 of 128 within 5% and no miss above 20%.

Freeze the original eight coefficients from development run 1. Draw
seeds 43200–43327 with the same phase and matrix-row generator on
4b62956a after #404. This changes both the draws and the runtime.
The two fresh processes repeat the same products and randomized orders.
Each enumerated 334 eligible plans. Every plan passed overwrite and add
against a complex128 reference. The probe verifies the requested name
before each timed call. It uses one worker on the shared Xeon Platinum
8573C, GCC 14 test build at -O2, torch 2.16.0+cpu, complex64 and the
torch FFT path. These are development measurements only.

## Trial selection

Use the default and up to two other plans in predicted order. All
trial policies see just the first three rounds for those plans. The
first minimizes median time, the second minimizes the median of
within-round ratios to the default. The third uses the same ratios but
requires beating the default in all three rounds to switch. Score every
method using medians of the remaining eight rounds over all eligible
plans. Cells give results for [run one](data/cpu-confirm-1.jsonl) and
[run two](data/cpu-confirm-2.jsonl), in order.

| Choice | Within 5% | p95 loss | Worst loss |
| --- | ---: | ---: | ---: |
| Native | 109 / 115 | 14.38 / 10.60% | 30.09 / 38.64% |
| Pairwise score | 110 / 117 | 12.54 / 8.03% | 30.09 / 38.64% |
| Median time | 98 / 109 | 19.10 / 11.68% | 36.34 / 38.64% |
| Median ratio | 97 / 111 | 26.82 / 11.28% | 37.93 / 35.41% |
| Consistent improvement | 109 / 114 | 12.58 / 10.60% | 30.09 / 38.64% |

Requiring consistent improvement cut the number of switches from
45 and 39 to 6 and 9. That still failed to establish a benefit from
short trials. The replay excludes trial cost. Workspace estimates
are recorded for each candidate. There is no measured peak or
handwritten comparison here.

The apparent coverage gain disappears when excluding spatial grids
seen in training, grouping all axis permutations together. On the 69
remaining products from 51 groups, both methods reach 59 then 64 within
5%. Just one decision changed, on 43290. Both of its original losses
were already below 5%.

## Different timing orders

Four defaults lost over 5% twice, all to LINE schedules. Recheck
just those draws in three new processes with 101 rounds and different
shuffle seeds. [Raw records](data/cpu-recheck.jsonl) show that only
43327 exceeded 5% across all three orders. This targeted diagnostic
does not enter the fit or replace any of the original evaluation times.

| Seed | Loss A | Loss B | Loss C |
| --- | ---: | ---: | ---: |
| 43215 | 4.07% | 8.65% | 0.35% |
| 43232 | 10.66% | 16.77% | 4.31% |
| 43322 | 0.00% | 1.00% | 0.00% |
| 43327 | 6.58% | 7.41% | 6.65% |

Reproduce the offline comparison with `python -m bench.schedule_confirmation`.
To collect new traces with the matching CPU runtime and test helpers on
PYTHONPATH, run the first command twice in separate processes.

```sh
python -m bench.schedule_forced --start 43200 --count 128 --repeats 11
for offset in 1000 2000 3000
do
  python -m bench.schedule_forced --seeds 43215 43232 43322 43327 \
    --order-offset "$offset" --repeats 101
done
```
