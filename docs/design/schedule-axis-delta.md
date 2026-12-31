# Which launch changes speed in c00-37?

Offline CPU analysis for #412, comment 8204650803. Match named and public
calls of the **same generated route** on Claude's #665 A40 development
export e6822e67. Check the symbol, blocks, threads, shared bytes and
registers at every launch position before subtracting. Wall time is the
difference between two nine-round medians. Kernel times come from a
separate capture and are summed within each group. All differences are
public minus named, in microseconds.

The two generated schedules of c00-37 each have three coil widths. Ranges
below cover both schedules and both starts (four pairs per width).
The first-axis group contains only `any_strided_kernel<AnyLine<0>>`.

| Width | Peak MiB | Wall | First-axis calls | First-axis sum | Other launches combined |
|---|---:|---:|---:|---:|---:|
| 1 | 108 | 305 to 312 | 4 | 277 to 288 | −1.5 to 1.6 |
| 2 | 162 | 104 to 112 | 2 | 79 to 95 | −3.1 to 7.2 |
| 4 | 270 | 52 to 61 | 1 | 30 to 37 | 0.9 to 9.7 |

Only width 1 fits the 108 MiB cap. Even the untouched first start has
305+ µs wall differences for both width-1 pairs. Start 2 has public
timing touches and is included for transparency. Each pair kept one
output address across all 18 timed calls. As controls, the first-axis
sum changed by less than 8 µs in magnitude across all generated pairs
for c00-33 (18) and c00-17 (30). Fifteen c00-17 pairs have timing
touches. An absent first-axis group contributes zero.

This locates the named/public difference on c00-37. It does not explain
trial times, prove an address effect or imply an exact breakdown of the
wall measurement. A useful next development control would hold the input,
maps and output fixed, swap two preallocated scratch buffers between
the calls and trace the four width-1 first-axis launches separately.
Record actual launch pointers, since timed output addresses alone do
not establish which buffers were used during capture.

From the repository root, no runtime or device required.

```sh
git fetch origin 64a428338aed2fc9f01bc9939239c6f81432b854
python -m bench.schedule_axis_delta > delta.jsonl
python -m unittest bench.test_schedule_axis_delta
```

The 72 records include the automatic call C and separate kernels K for
reference. Exclude these two names for the table. Sum the signed values
in `axis_us` per record before taking ranges.
