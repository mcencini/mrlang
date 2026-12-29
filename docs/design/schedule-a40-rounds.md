# A40 trials on all three development exports

**The largest losses happen before timing.** Among the first three by
score, the median winner over rounds 1–3 came within 5% of the best
retained name on rounds 4–9 in every strict-budget row. Yet three
launch counts of the same fused sequence crowded out a much faster
alternative on the 3% matrix slab. At 192 the forward loss was 396%.
The rules already offered the winning unfused sequence.

The counts below compare each trial choice to the fastest feasible
median on rounds 4–9. Allow 5%. Strict uses the larger measured peak
of the rules and handwritten reference. Also allow 1% more, rounded
down to bytes, and replay with no limit. Apply limits before ranking.
The score column takes the first three by prediction. Ranked keeps
the rules and two ranked peers. Spill keeps the rules and first peer,
then prefers a traversal family absent from both for the third slot,
falling back to ranked. Every method gets at most three names.

| Export | Limit | Plans | Score | Ranked | Spill | Worst spill loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| #440 256 | strict | 346 | 44/45 | 44/45 | 45/45 | 0.6% |
| | +1% | 369 | 43/45 | 43/45 | 44/45 | 6.3% |
| | none | 622 | 42/45 | 41/45 | 42/45 | 73.7% |
| #448 192 | strict | 402 | 42/45 | 42/45 | 43/45 | 12.9% |
| | +1% | 410 | 42/45 | 42/45 | 43/45 | 12.9% |
| | none | 694 | 40/45 | 40/45 | 42/45 | 26.1% |
| #448 256 subset | strict | 183 | 30/32 | 31/32 | 32/32 | 0% |
| | +1% | 183 | 30/32 | 31/32 | 32/32 | 0% |
| | none | 381 | 29/32 | 30/32 | 32/32 | 0.8% |

At 192 the remaining strict spill misses are partial Fourier N (9.9%)
and readout last N (12.9%). The [sequence reserve](schedule-peak-bounds.md)
falls to 41/45 on full #440 strict. The earlier compact result used a
smaller pool and an oracle. These comparisons support testing traversal
diversity, with no universal performance claim.

The two full exports each contain ten more rows without named decisions,
and the subset has five more. Retain them in the inventory. No evidence
here establishes completeness outside those files. In the off-grid plane
normal four #440 and seven #448 192 peaks are below declared workspace.
Keep them uncertain. Excluding the entire affected row gives strict spill
44/44 and 42/44 respectively. Even accurate observed peaks are unavailable
before execution. The trials share a run with the evaluation and simulate
a shortlist on interleaved full sweeps. They do not measure startup cost.

## Reproduction

The command checks each decompressed development export by digest,
rebuilds timing maps in native order and applies the existing diagnostics.
The inventory comes from the files. It is retrospective and cannot certify
an acceptance gate. See the trial fields under each budget and
`portfolios.<budget>.<method>.all_rows.trial_loss` for the split comparison.

```sh
git fetch origin claude/project-thread-llp8l6
for size in 192 256 256-chosen; do
  git show "a7a5eec6:bench/schedule_data/schedules-$size.jsonl.gz" |
    python -m bench.schedule_a40_rounds > "/tmp/replay-$size.json"
done
```
