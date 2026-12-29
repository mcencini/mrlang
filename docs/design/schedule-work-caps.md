# Workspace and peak memory in the A40 development runs

Run `python -m bench.schedule_work_caps` with each gzipped export from
a7a5eec6 on standard input. The digest check pins the source records.
Exclude rows with incomplete comparisons or any measured peak below the
declared work. The three exports overlap and belong to different runs.

For each row count one miss if any eligible plan passes the workspace
screen and exceeds the larger measured peak of hand and rules. Repeat
with a 1% allowance on that peak. The first screen admits up to the
rules workspace W. The second admits up to W + max(32 MiB, floor(W/100)).
It isolates the padding term of #457 at 59923815. Available memory,
separate kernel estimates, shortlisting, wisdom and cold trials are
outside this comparison. These counts describe possible admissions,
not winners or a measurement of the new branch.

| Export | Usable rows | W strict | W +1% | Padded strict | Padded +1% |
|---|---:|---:|---:|---:|---:|
| #448 192 | 44 | 0 | 0 | 7 | 6 |
| #440 256 | 44 | 0 | 0 | 8 | 8 |
| #448 256 partial | 32 | 2 | 2 | 9 | 9 |

Both misses at W had exactly the same declared work as the rules.
In slices with basis 4 N, two 64 MiB plans peaked at 130 and 370 MiB.
In alike readout last N, two 128 MiB plans peaked at 258 and 498 MiB
(hand 260 MiB). A workspace threshold alone cannot separate either
pair. Record actual peaks separately from the estimate. The common
240 MiB difference does not identify which allocation caused it.
