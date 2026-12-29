# Axis-0 timing differences in the A40 development run

For issue #412, replay the 248 development records from 625a25e8. The
script reads only the pinned archive and needs no device libraries.

```sh
git fetch origin 2aee1ab87a8d2ca385e0af1a256b190e714fe820
python bench/schedule_axis_zero.py
python -m unittest bench.test_schedule_axis_zero
```

Compare the ordinary call C to its selected route run by name. Keep
`launches 1` routes that have the plain `any_strided_kernel<AnyLine<0>`
and require matching ordered kernel names, block counts, thread counts,
registers and shared memory. The runner sometimes prefixes just one of
the names with `given`, including for Fourier controls.

All differences below are C minus named, in microseconds. The wall
difference uses separate medians over nine interleaved rounds. The
profiler captured a separate execution per route after those rounds.
The trace can localize differences but cannot exactly decompose elapsed
time. These are one-start diagnostics with no adjustment to any scores.

| 192 development rows | Direction | Wall | Axis-0 sum |
|---|---|---:|---:|
| c00-25 | A | +130 | +118 |
| c00-27 | A | +128 | +113 |
| c00-33 | A | +169 | +151 |
| x-01 | A | +442 | +453 |
| c00-26 | AH | −153 | −152 |
| c00-37 | AH | −251 | −272 |
| x-02 | AH | −792 | −810 |
| c00-05 | A | −225 | −245 |
| c01-05 | A | −465 | −496 |
| c00-06 | AH | +16 | −14 |
| c01-06 | AH | +208 | +230 |

On the first four rows, all 24 profiled axis-0 launches and all 36
paired rounds were slower on C. All 20 axis-0 launches on the next three
adjoint rows were faster on C. The last four rows are Fourier controls.
Their forward differences have the opposite sign from the line and
motion examples. Across the remaining 16 matching rows at size 256
the axis-0 sums range from −17.6 to +9.1 µs.

The [runner](https://github.com/mcencini/mrlang/blob/2aee1ab8/bench/schedule_data/frozen_v2/runner.py#L382-L391)
builds two copies with matching hashes. C uses the first, the named route
uses the second, and they share the input. Allocation is one possible
confound. To test it, cross both wrappers with both copies while holding
the selected plan and buffers fixed within each pair. Reverse allocation
order on a second start. Record map and workspace address offsets. Include
c00-05 as a control alongside c00-25 and c00-26. These records alone
cannot identify a causal address effect.
