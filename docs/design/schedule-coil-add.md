# Which coil additions belong in a trial?

CPU checks for #412 comment 8209100700 on the adjoint with maps from
kernels. The four misses of comment 8209037922 are separate. At c00-47
and c01-47 several routes can share the same underlying kernel choice,
so the public-route comparison can miss its cost.

## Native slab loop

Run the native `Walk` and `Launch` on CPU, using the existing `_Card`
stand-in that writes its input plus one. Each slab has its own launch
and shares the form's flag for fused addition. Count actual
`aten.add_.Tensor` calls through PyTorch dispatch and inspect the
stand-in's addition flag. Verify the sum and identity of a supplied
accumulator.

| Destination for n slabs | No fused support | Fused, first call | Fused, warm |
|---|---:|---:|---:|
| Fresh sum | n−1 | 0 | 0 |
| Add to a contiguous nonzero sum | n | 1 | 0 |

Counts are explicit additions. Both cached launches and the Python
slab callback gave this result for 1, 2, 4 and 8 slabs, 64 checks in
all. A kernel announces support when it runs. A first overwrite lets
the very next slab add directly. Starting with an existing sum can
instead trigger one explicit addition while the flag is unknown.

A useful trial control would warm each candidate with a fresh output,
then measure a second call with a nonzero accumulator, including the
fallback addition if the returned tensor has another address. For a
fresh reduction the first slab still overwrites. Preserve standalone
one-slab calls and distinguish sums in the cache if the timing depends
on this context. This probe uses a stand-in and measures no device cost.

## How large would the missing cost need to be?

From the 32 development calls in `kernel-maps-ah.txt`, only eight
include the actual trial. For those eight let d be the one-coil trial
time for lines minus plain. Assuming n equal slabs, the additional
**net** cost per accumulation needed to break a plain win is
`n × max(0, d) / (n−1)`. The net cost would subtract any extra work
of a fused store from the explicit addition cost.

| Coils | Trials | Plain wins | Largest break-even, µs | Recorded explicit cost per add, µs | Remaining device gap per coil, µs |
|---|---:|---:|---:|---:|---:|
| 4 | 2 | 1 | 5.07 | 306.3–308.0 | 159.5 |
| 8 | 6 | 4 | 11.43 | 306.6–307.4 | 161.4 |

The recorded values are gross times, not measurements of net cost.
The remaining gap uses the difference of the two median device times
minus the median explicit additions for plain, divided by coil count.
The consistency suggests profiling the repeated non-add launches per
coil separately from the sum. The records combine builds and starts,
and do not time fused-store overhead separately.

## Reproduce

Use the CPU call extension with #686 for the native check. The replay
and two unit tests require only Python and Git.

```sh
PYTHONPATH=src:src/tests python -m bench.check_schedule_coil_add
git fetch origin 1d118cc93a75a514428e19325324a73e86210f13
python -m bench.schedule_coil_replay
python -m unittest bench.test_schedule_coil_replay
```
