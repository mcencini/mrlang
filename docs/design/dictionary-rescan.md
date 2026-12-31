# Stream ambiguous dictionary matches a second time (#254 M1)

After [the 16-row adaptive prefix](dictionary-three-rescore.md), 64-way
clusters previously forced exhaustive FP32 search. The optional second
pass scans the three-byte table again for those signals. It keeps the
current best FP32 score, excludes groups whose largest rounded score
cannot reach it under the [angular allowance](dictionary-adaptive.md),
and applies that same test per lane for other groups. A 64-bit mask
removes previously scored IDs and selects surviving originals to gather
into the reused group buffer. Strict exclusion preserves equal scores.
Among ties the smallest original ID wins, independent of scan order.

## Results

[Paired CPU runs](data/dictionary-rescan.jsonl), 16,384 atoms of length 32,
256 signals per case. Both arms matched all 2,560 native FP32 IDs and
projections. Both matched scales within 2e-6 absolute and relative tolerance.
The following counts include the original prefix. Each entry counts
logical FP32 row requests summed over 256 queries.

| Cluster | Exhaustive fallback | Second packed scan | Additional FP32 groups |
|---|---:|---:|---:|
| 64 real | 4,198,400 | 16,384 | 256 |
| 64 complex | 4,198,400 | 16,384 | 256 |
| 128 shuffled real | 4,198,400 | 32,768 | 23,211 |
| 128 shuffled complex | 4,198,400 | 32,768 | 23,320 |

Each of these four cases repeated all 4,194,304 packed scores. The six
random, decay and 16-way cluster controls needed no second pass. The
additional groups column counts scorer calls containing original survivors
during the second scan. Each call processes 64 lanes even for one survivor.
Shuffling exposes that cost. Reduced FP32 requests provide no speed or
total traffic guarantee, especially since the second scan decodes the
packed table separately for each ambiguous signal.

The scan retains the same arrays at batch 32, 17,152 bytes real or
29,440 complex, plus scalar mask and counters. FP32 unit directions
still cost 2 or 4 MiB alongside 1,703,936 or 3,276,800 packed table
bytes. Validation also holds inputs, outputs, native tables, decoded
references and fallback workspace. No peak-memory claim. All rows
can survive in the worst case. Acceptance inherits the previous
floating-point assumptions and has only fixture-level validation.

Run from ad0c09bf with this change and CPU formula support.

```sh
export OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests
taskset -c 2 python -m bench.dictionary_three_rescore --compare-scan
python -m unittest bench.test_dictionary_three_rescore bench.test_dictionary_timed bench.test_dictionary_three bench.test_dictionary_workspace bench.test_dictionary_compact
```
