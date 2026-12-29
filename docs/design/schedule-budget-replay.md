# What fits the reference peak on the A40?

[The first 256 development run](https://github.com/mcencini/mrlang/issues/412#issuecomment-8185585836)
at e9143119 reported 622 ways in 45 rows with nine shuffled rounds
and eight coils. All images passed. The rules came within 5% of the
fastest in 18 rows. Ranking by the available predictions gave 24,
and the best of the first three gave 30. Eight rows had no prediction.
The other 37 may still contain unscored ways. These are reported
unrestricted counts. A top-three oracle uses the evaluation times and
does not measure the performance of a three-way trial.

## Checking the published subset

I compared the times and peaks printed for 18 selected rows of that
run. Count the fastest listed way, the score's pick, the rules' pick
and both explicitly reported P8 alternatives. Where the table says
“= best”, reuse that entry. Apply the handwritten peak to each way
before comparing times. These counts use rounded MiB and ms, so equal
peaks and small margins need confirmation with the raw bytes and
rounds. The subset is illustrative and cannot estimate suite coverage.

| Check on the 18 rows | Count |
| --- | ---: |
| Fastest reported way fits | 3 |
| At least one reported way fits | 16 |
| A reported way fits and is within 5% of unrestricted best | 7 |
| A reported way matches or beats the handwritten median | 11 |
| A reported way matches or beats the handwritten median and fits | 8 |

Two cases show why retaining a low-memory option matters. With readout
last, 18.29 ms at 1,154 MiB becomes 18.35 ms at 134 MiB with planes of
eight columns. On the 25% shot volume, 18.24 ms at 1,154 MiB becomes
18.33 ms at 134 MiB. In both, time increases by less than 0.5% and
the peak falls by 1,020 MiB. The handwritten medians are 16.07 and
18.45 ms respectively. Only the second example also beats that time.

For the shifted 2×2 adjoint, the rules take 11.18 ms at 226 MiB and
fit the 352 MiB reference. The 10.26 ms winner uses 898 MiB. The
published alternatives for the acquired-lines slab forward and the
3% slab matrix normal all exceed their respective caps. Other ways
may fit. No inference about their absence is justified from this table.

## Replaying a complete development file

```sh
python -m bench.schedule_budget_replay manifest.json < development.jsonl
```

Supply one target, build and suite per invocation. Use the original
manifest to retain absent rows. The [strict prediction audit](schedule-card-replay.md)
requires every eligible prediction to rank the pool and keeps the
default in its shortlist. Here the comparison follows the reported
#440 convention. Sort only the scored ways, retaining native order for
ties. Compare against **all** valid timed ways in the same pool. Report
scored counts and fully scored pools separately. An over-budget default
is unavailable. There is no substitute pick.

Unrestricted times remain usable if the memory comparison is missing.
A measured reference with a declared scope and positive peaks for all
eligible ways is required for the cap. A zero-byte observation therefore
invalidates that row's memory comparison. A positive peak alone cannot
establish allocator accuracy. Report the least observed peak within 5%
of best and the time penalty for fitting, along with empty feasible sets.
These are retrospective measurements. A production planner needs an
independent estimate before execution.

With five or more rounds, take the first three to select by median
among the first three predicted names. Evaluate on all remaining rounds.
Trial loss compares against the entire feasible pool on those rounds.
Selection loss compares against the retained names on the same rounds.
Worst observed values cover evaluated rows only. See expected, measured,
pools and evaluated counts before interpreting them. This diagnostic
does not certify either performance or peak parity.
