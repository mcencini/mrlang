# Where x-01 slowed down

CPU replay of the public launch traces for #412 comment 8212881707.
Compare development runs j686 and a98c476f with the coil change from
#691 and repaired runner. Both have the same input hashes and select
`line0(1|0) line1>(0|1)` at width one. The earlier choice has an overlap
flag. The later choice does not. This comparison cannot isolate a build
or runner effect.

## Split one public capture into passes

Each trace contains 40 launches. The archive reports three shots. Each
has four motion launches and four coil pairs. Group the first and second
launch of each pair separately. The rest comprises the 12 motion launches
and the four trailing launches. Check ordered launch signatures across
runs for each route, and between the ordinary call and its forced plan.
All four routes have a median peak of 183.59 MiB in both runs.

Times below are microseconds. The wall median and launch capture are
separate measurements. Each cell gives the earlier and later value.

| Route | Wall median | First pass sum | Second pass sum | Rest |
|---|---:|---:|---:|---:|
| Ordinary call C | 10580 → 11018 | 3978 → 4397 | 2170 → 2175 | 4085 → 4092 |
| Forced chosen order | 10584 → 11015 | 3977 → 4400 | 2170 → 2174 | 4084 → 4097 |
| Forced opposite order | 11112 → 11130 | 3863 → 3865 | 2808 → 2821 | 4092 → 4098 |
| By hand H | 10322 → 10347 | 3967 → 3984 | 1831 → 1824 | 4078 → 4096 |

The **first pass** of C (`AnyLine<0>`) changes by +418 µs, on the
scale of the +437 µs change in the wall median. The four coils per shot
sum to 1322, 1325, 1331 µs before and 1465, 1464, 1467 µs after. The
forced plan follows the same shift. The **second pass** already costs
339 µs more than the hand kernels before the change, and 350 µs more
after. The opposite order is steady but its second pass costs even more.

In the repaired run, timing 0 is flagged in both C and H. Even replacing
those observations arbitrarily, the [median bounds](schedule-touch-bounds.md)
give a C/H lower bound of 11.014925 / 10.346651 ≈ 1.0646. This concerns only
the two timed calls and does not change a score.

The trial favors the chosen order by 104 and 90 µs per shot. There is
no trial launch capture here. To distinguish an allocation effect from
a trial that omits work, vary scratch placement with the same maps,
input and output and record the first pass separately for each shot.
The second-pass difference between `AnyGathering<1>` and `ToLines`
also warrants checking independently of placement.

## Reproduce

From the repository root with Git and Python only.

```sh
git fetch origin 563f74d802863bd5148dd239f633fc372976a1d2
python -m bench.schedule_motion_delta
python -m unittest bench.test_schedule_motion_delta
```

The two records contain trial and wall times in ms, peaks in bytes
and captured durations in µs. Sum the three entries of each pass for
the table. The differences above use values before rounding.
