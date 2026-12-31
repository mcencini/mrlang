# A40 development replay at 256

Under the [reference cap](schedule-budget-replay.md), the rules plus
two ranked alternatives contained a way within 5% of fastest on **34 of
34 rows with complete plan lists and usable peaks**. Taking the first
ranked way alone missed once, by 64%. The shortlist result measures
retention. There are no independent trial rounds in this export.

## Source and coverage

[625af5fc](https://github.com/mcencini/mrlang/blob/625af5fc/bench/schedule_data/ways-256.jsonl)
covers 45 development products and directions on the A40 with eight
coils, native code e9143119, nine shuffled rounds and 70 missing
predictions filled from 12dc1d1c. The header records successful image
checks. Of 622 eligible ways, 452 have individual medians. Ten rows
omit a total of 170 ways over three times the unrestricted best.
Those ways cannot change the measured best under either cap, as the
replay checks against that threshold. They could displace a ranked
candidate. Four ways on the off-grid plane normal report zero MiB.
Exclude that row from both sides of paired peak comparisons.

```sh
git fetch origin claude/project-thread-llp8l6
git show 625af5fc:bench/schedule_data/ways-256.jsonl | python -m bench.schedule_compact
```

The replay uses MiB as printed and checks the archived best indices.
The archive uses an extra 2 MiB. The main column uses exactly the larger
of the rules and handwritten peaks. No early rounds are reconstructed.

## Rows within 5% of fastest in each pool

| Complete rows only | Strict | Unrestricted | Extra 2 MiB |
| --- | ---: | ---: | ---: |
| Rows | 34 | 34 | 34 |
| Feasible ways | 131 | 301 | 145 |
| Rules | 25 | 10 | 25 |
| First by score, range over ties | 28–33 | 27–32 | 28–33 |
| Best of three scores, range over ties | 34 | 33 | 34 |
| First by score, lower shared memory breaks ties | 33 | 32 | 33 |
| Rules plus two ranked | 34 | 32 | 34 |
| Reserve a different form | 34 | 32 | 34 |
| Prefer distinct sequences | 30 | 27 | 30 |
| Prefer distinct traversals | 33 | 32 | 33 |

The file can list faster ways first. Never resolve a tie by its row
order. Bound the best retained time by taking either the fastest or
slowest possible subset of candidates tied at the cutoff. The deterministic
comparison breaks equal predictions by smaller shared memory of the
longest launch, then lexical name. This is exploratory, motivated by
the [plane occupancy issue](schedule-plane-score.md). It uses recorded
resource data and does not reproduce the new #446 formula. The portfolio
variants use the [same three slots](cpu-group-trials.md) as the CPU study.

For the 25% shot slab matrix normal the strict cap is 98 MiB. The first
prediction gives 21.29 ms measured against 12.99 ms for the other
four-part sequence. Both fit exactly. The rules take 22.21 ms. Even
perfect selection falls well behind 2.96 ms by hand on this build.
Newer images and undersampled variants are outside this run.

## Sensitivity to missing records and memory

Across all 44 rows with positive peaks, including incomplete lists,
the strict, unrestricted and extra-2-MiB pools contain 221, 441 and
241 reported ways. The rules are within 5% in 34, 18 and 33 rows.
The best generated way is within 5% of or faster than the handwritten
median in 22, 27 and 24 rows. These comparisons do not depend on
ranking the omitted ways. The extra allowance changes the best time
for regular 2×2 and 3×2 forward and adjoint, and partial Fourier 2×2
in all three directions. The JSON also includes all 45 rows as printed
for reconciliation only. Use the complete rows for shortlist analysis.
