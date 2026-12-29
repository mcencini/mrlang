# Short trials on the A40 development subset

Issue #412, 03be1884 with #653, two starts each on 52 selected development
rows. This analysis uses only that archive. The export contains two
measurements of each route outside the trial, one by name and one as a
public call.

```sh
git fetch origin bd8068907db63f0e49f72a46b45901e9603fc35a
python bench/schedule_trial_pairs.py
python -m unittest bench.test_schedule_trial_pairs
```

Pair K (kernels of the parts) with P (the fastest generated route by trial
among those also measured as public calls). Require both trial times below
1 ms. The resulting 14 rows have two starts each. For each start compute
(public K − trial K) − (public P − trial P), using nine-round medians for
public timings. A positive value means the trial favors K relative to P.
The same comparison using named timings instead of trial timings isolates
the difference between the two archived evaluation paths.

| First profiled K launch | Starts | Public vs trial, paired median | Public vs named, paired median | Public K minus named K range |
|---|---:|---:|---:|---:|
| plane_kernel or strided_many_kernel | 16 | +36.1 µs | +19.6 µs | 40.2 to 48.7 µs |
| mrlang_k_ | 12 | −19.3 µs | −13.1 µs | 7.8 to 14.3 µs |

The sign of the trial difference agrees within each group across both
starts. Dropping starts where other processes touched either public
timing leaves 14 and 12 starts, with unchanged medians. Also dropping
those touched only during peak measurements leaves 13 and 12 with medians
+35.3 and −19.3 µs. The exported flags refer to the public pair alone.

The split was noticed after inspection. The rows are selected, the
two measurements per row are related and the fastest trial can be noisy.
These numbers do not justify adding a fixed penalty to K. Even c11-01,
with one launch per route, gives +40.6 and +38.0 µs. Compare the public
K path with the trial's direct call to
[`_apply._run(parts, x)`](https://github.com/mcencini/mrlang/blob/03be1884/src/mrlang/_composed.py#L1137-L1146)
on c11-01 and the opposite-sign c11-02. Check whether each public call
reuses a cached launch and time both queued and synchronized calls
separately before attributing the difference to launch count.

## Address control

The [crossover log](https://github.com/mcencini/mrlang/blob/bd806890/bench/schedule_data/crossover.txt)
has 16 public and named pairs on the same arrays across four cases,
two allocation orders and two copies. Public minus named ranges from 9 to
12 µs, median 11 µs at the printed precision. For c00-25, public a minus
public b changes from +97 to −103 µs when allocation order reverses.
For c10-25, the size-256 control, it changes from −3 to +1 µs.
The x-01 and x-02 entries contain public a and b only. They provide no
measurement of the wrapper difference. The separate address study used
a different build. Neither experiment records the input allocation of
the original trial, so neither proves the cause of the c00-33 reversal.
