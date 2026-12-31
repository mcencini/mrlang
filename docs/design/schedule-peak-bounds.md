# Does rounding change the A40 shortlist result?

The [compact replay](schedule-compact.md) used whole MiB as printed.
Assuming rounding to the nearest MiB, the three-name shortlist
covers **33 to 34 of the 34 complete positive-peak rows** within
5% of the fastest feasible way at the strict reference cap.
The earlier 34/34 is the inclusive result on the printed values.
This sensitivity study uses the same medians and deterministic score
tie-break. It cannot verify the actual peak in bytes.

## Feasible sets

Round to nearest with ties to even. For the strict limit or the even
2 MiB allowance, rounding preserves order, commutes with taking the
larger reference peak and with adding the allowance. A printed peak
strictly below the printed cap fits. One strictly above cannot fit.
At equality either outcome is possible, except that the rules always
fit. Enumerate every subset of tied alternatives and rerank within
each feasible set. Each subset is possible under rounding alone by
placing each tied way a byte above or below the integer limit.
For a 1% allowance use integer bytes. Vary the common reference
within its rounding interval and take the floor of 101% of it.
Visit each point where a candidate first fits or becomes compulsory.
Union the possible sets across these points. This avoids combining
membership decisions that require different reference values.
This ignores any additional correlations imposed by allocators.

Run from the root using the [development file](https://github.com/mcencini/mrlang/blob/625af5fc/bench/schedule_data/ways-256.jsonl).

```sh
git fetch origin claude/project-thread-llp8l6
git show 625af5fc:bench/schedule_data/ways-256.jsonl | python -m bench.schedule_peak_bounds
```

| Complete positive-peak rows | Strict | Extra 1% | Extra 2 MiB |
| --- | ---: | ---: | ---: |
| Rows with uncertain membership | 9 | 2 | 5 |
| Rows whose fastest time could change | 1 | 1 | 5 |
| Rules within 5% | 25 | 25 | 25 |
| First by score within 5% | 33 | 33 | 33 |
| Rules plus two ranked ways retain a way within 5% | 33–34 | 33–34 | 34 |
| Reserve a different sequence in slot three | 34 | 34 | 34 |

On the 25% shot slab matrix normal the printed strict limit and two
different ways all show 98 MiB. One way takes 12.99 ms and the other
21.29 ms. If only the latter fits, the best feasible time is 15.60 ms
and the ranked shortlist loses 36.5%. The other three memberships
retain the fastest way.

The exploratory reserve rule responds to that miss. If the rules
and two ranked peers all have the same pass sequence, replace only
the last peer with the highest-ranked different sequence if one fits.
This check uses the printed predictions and recorded shared memory
of the longest launch. It does not duplicate the runtime's timing or
workspace policy. It is an oracle comparison, not a selection result.

## Limits of transfer

On the [CPU group archives](cpu-group-trials.md) rerun the documented
commands and inspect `methods.reserve`. Four-worker unrestricted
size-36 coverage after trials stays at 17/39 in the first shuffle and
falls from 20 to 17 in the second. At 48 it rises from 0/12 to 5/12,
below the form variant's 7/12. At the rules' own workspace the lists
do not change. There is no basis for a universal replacement.

For the 44 positive-peak rows including censored lists, the strict
cap allows membership changes on ten and fastest-time changes on
two. The extra row is the first readout normal at 9.786 or 9.868 ms.
The 170 omitted slow ways preclude exact shortlist reconstruction.
[Claude confirmed](https://github.com/mcencini/mrlang/issues/412#issuecomment-8186699112)
that four off-grid plane normal peaks printed as zero were 524,288 bytes.
Their declared workspace is 1,048,576 bytes. Keep them uncertain and
report the rounding scenario separately pending a check of measurement scope.
