# CPU traversal by per-part image size

The earlier [transfer experiment](cpu-worker-transfer.md) found repeated
regressions for larger images. Before timing fresh products, restrict
the four-worker rule to a single complex64 spatial image of at most
48 KiB per part. This is the L1 data capacity on the test host. It is
only a proxy for working set, since there are other arrays and cache
users. Keep every other check from #792. No timing informs selection.

Use 8×16×24, 12×16×32 (exactly at capacity), 16×20×24 and 36×40×48.
Test all three axes and both four-part layouts from #798. In two new
processes take 11 rounds, reversing product order in the second process.
Compare with the original team rule and first-listed strips on all 24
products. Report coverage within 5% of the fastest named plan, the
projected savings over 40 calls against strips, and losses above 5%
on changed products against strips and unforced execution separately.
Any repeated loss over 5% on a changed product precludes calling the
guard safe. Keep all measurements. No production dispatch changes.

## Observations

The [protocol and code](https://github.com/mcencini/mrlang/commit/7450c80a9faa9d0a2b6c89385523a712428291ad)
preceded this pair of measurements. Each process measured 192 named
routes and 24 unforced controls. Maximum relative image error was
below 1.55e-6.

| Process | Within 5% of fastest, strips / team / guarded | Losses vs strips, team / guarded | Losses vs unforced, team / guarded | Guarded median vs strips on 12 switches |
|---|---|---|---|---|
| Forward | 10 / 12 / 14 | 8 / 2 | 7 / 2 | 0.906 |
| Reverse | 9 / 10 / 10 | 9 / 4 | 8 / 5 | 0.899 |

The team rule lost more than 5% on the same four products against
strips and the same two against unforced execution in both processes.
The guarded rule had no repeated losses by either measure. It still
lost to strips on two and four individual switches. This is too little
evidence for a production choice or a causal claim about cache effects.

Over 40 calls per product the team rule would save −33.60 and 125.73 ms,
and the guarded rule 6.16 and 153.04 ms, respectively. In the reverse
process 140.24 ms of that saving came from 80107 alone. The shared
four-CPU quota throttled in 37 and 137 additional periods during the two
captures, including startup. Keep that outlier in the data and treat
these projections cautiously.

Run `python -m bench.schedule_worker_cache` to replay the
[forward](data/cpu-worker-cache-0.jsonl) and
[reverse](data/cpu-worker-cache-1.jsonl) captures. For new measurements
use the [transfer protocol](cpu-worker-transfer.md#reproduction) with
module `bench.schedule_worker_cache` and save to separate output files.
