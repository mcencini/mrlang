# Keeping the original product in a CPU trial

Reserving one of three slots for a different mathematical form helped
on small folded development products **when extra workspace was allowed**.
At the rules' own declared workspace the alternative did not enter any
shortlist. These are CPU measurements. No execution peak was measured.

## Same three slots, different choices

All policies keep the rules' first name. Rank the other ways by moved
bytes on CPU, preserving enumeration order on ties. The ranked list
takes the next two. The form variant keeps the first two entries and,
if both represent the same form, tries the highest-ranked way from
another form in the third slot. This usually brings the given product
back alongside the shortened stand-in. The spill variant does the same
for the execution family, ignoring grouping width. Sequence and traversal
prefer new plan names and new execution suffixes respectively, as in the
[separate CPU diversity study](cpu-diverse-trials.md).

The form variant followed inspection of the size-36 misses. Then I timed
the fold group at 48 as a development check. Each process used two coils
and nine shuffled rounds after two warmups. Take the lowest median of
the first three rounds for selection. Evaluate against the fastest named
median over the remaining six. Times come from interleaved full-pool
recordings. In particular these are simulated shortlist choices, with
[known order sensitivity](cpu-trial-order.md).

## Unrestricted results

Each pair counts the best retained name and the trial pick within 5%
of best. Worst excess time compares the ranked and form trial picks.
The size-36 run had 56 rows. Twelve lacked an independent image check
and five lacked a selection, leaving 39. All twelve size-48 rows qualified.

| Size | Workers | Shuffle | Ranked | Form | Sequence | Worst ranked → form |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 | 1 | 412 | 27 / 14 | 33 / 20 | 31 / 19 | 499% → 47% |
| 36 | 1 | 913 | 27 / 20 | 33 / 26 | 31 / 25 | 404% → 84% |
| 36 | 4 | 412 | 21 / 17 | 23 / 19 | 22 / 19 | 312% → 169% |
| 36 | 4 | 913 | 25 / 20 | 27 / 22 | 23 / 16 | 524% → 145% |
| 48 | 1 | 412 | 0 / 0 | 9 / 9 | 7 / 7 | 521% → 15% |
| 48 | 4 | 412 | 0 / 0 | 7 / 7 | 5 / 5 | 300% → 31% |

Traversal and spill matched ranked coverage here. Form changed the
shortlist on the twelve folded rows in each run. At size 48 the median
sum of the nine timed trial calls fell from 67.22 to 50.35 ms with one
worker and from 52.40 to 38.64 ms with four. This excludes setup.

For the regular 2×2 forward at 48 on one worker, the rules take 7.23 ms
with 216 KiB of work. The given product takes 1.49 ms with 864 KiB.
On four workers the corresponding times are 4.10 and 1.42 ms. The
normal's rules declare zero workspace, against 432 KiB for the retained
given product. Filtering at the rules' own work bytes before ranking
leaves the form and ranked lists identical. At 48 both choose within
5% of the feasible best on 6/12 and 11/12 rows on one and four workers.
The feasible optimum changes with the budget.

## Reproduction

```sh
p=docs/design/data/cpu-groups-36-1
python -m bench.schedule_group_trials "$p.json" --traffic --unrestricted < "$p-412.jsonl"
python -m bench.schedule_group_trials "$p.json" --traffic --rules-work < "$p-412.jsonl"
```

Files are named by size, workers and shuffle seed. Each pair of shuffles
uses the same manifest. The records come from `bench.schedule_times` at
83757ef8 with the [processor build](cpu-fold-limits.md), JIT fallback
enabled for reference kernels, wisdom off, OMP and MKL threads set to
the worker count, CPU 0 or CPUs 0–3. Use `--size 36 --coils 2 --rounds 9`
or `--size 48 --coils 2 --rounds 9 --only folds` with output and manifest
paths. For the second shuffle set `schedule_times.measure` to
`functools.partial(schedule_times.measure, seed=913)` before calling
`main()`. The first process overlapped part of a host storage probe.
Raw timings are retained, and absolute timings may vary on a shared host.

For full card decision files, omit both options to require measured
reference peaks and complete predictions. Missing values and short runs
are reported separately. The [compact A40 export](schedule-compact.md)
allows only a median and retention audit.
