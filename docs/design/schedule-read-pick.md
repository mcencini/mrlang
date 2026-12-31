# The final traversal in c00-17

Offline development control for #412 and #684. Pair generated names
differing only in the final `pick(0|2)` versus `read(0|2)` of a part.
The former visits grid places and the latter visits listed samples
(`compose::by_samples`). Check equal public median peaks, and identical
ordered launch signatures outside the fold/read substitutions. Ratios
are public median times for pick divided by read. Values above one
favor read.

## Does the c00-17 result recur?

On the 248-row 03be1884 + #653 development run, 28 rows supply 154
matching comparisons. A row can have multiple prefixes and widths.
Each of widths 1, 2 and 4 has the same 44 pairs of prefixes and rows.

| Coils per launch | Pairs | Read faster | Pick > 1.05 × read | Median ratio | Median fold minus read, µs |
|---|---:|---:|---:|---:|---:|
| 1 | 44 | 44 | 1 | 1.014 | 69 |
| 2 | 44 | 44 | 24 | 1.051 | 188 |
| 4 | 44 | 44 | 34 | 1.058 | 185 |
| 8 | 22 | 14 | 0 | 1.005 | 21 |

The last column sums the signed captured launch differences within
each pair before taking the median. All 132 comparisons at widths 1–4
fit the larger of rules and hand peaks, and favor read even by launch
time alone. Removing pairs with public timing touches leaves 99 of
99 faster by wall time. At width 8 six pairs exceed the cap, and
pick wins some comparisons, including untouched c11-11. These
observations do not establish a general dominance rule.

## What differs in the new run?

In #684's two starts, c00-17 supplies 12 more comparisons across both
prefixes and widths 1, 2 and 4. Read wins all 12. For the width-4
pair tried with a gathering first pass, the public ratios are 1.0893
and 1.0892 at 90 MiB. The first three launch signatures agree. The
last fold takes 110.1 and 110.6 µs longer than read. Start 1 has
public timing touches, start 2 has none.

The trial ratios are 0.9795 and 1.0070, so the trial reverses the order
once and barely distinguishes the routes the other time. In the earlier
248 rows this pair was the only one of eight tried width-4 pairs to
reverse the ranking. A useful next control is to capture just this last
launch during trials and ordinary calls on the same buffers, recording
the placement of the fold table and the output. The archived launches
are from public calls and cannot identify the cause of the trial gap.

## Reproduce

From the repository root with Python and Git only.

```sh
git fetch origin 285c0438e3bb9aa0b9c86fb0c3824948c472745f
python -m bench.schedule_read_pick > pairs.jsonl
python -m unittest bench.test_schedule_read_pick
```

Group `dev-03be1884-653-all` by width for the table. The `j684-rows`
records with non-null `trial` give the two c00-17 trial comparisons.
