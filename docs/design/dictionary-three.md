# Three-byte CPU dictionary components (#254 M1)

The [bench](../../bench/dictionary_three.py) rounds each finite FP32
component to nearest, ties to even, retaining the sign, eight exponent
bits and fifteen fraction bits. It rejects overflow, zero rows and
unrepresentable reciprocal norms. For a normal input with finite rounded
result, half a retained step bounds relative component error by 2⁻¹⁶.
Subnormal inputs have an absolute bound of 2⁻¹⁴². Neither bound guarantees
the winning label. This experiment leaves production precision unchanged.

The [compact CPU scan](dictionary-compact.md) widens three bytes per
component in the existing 64-row decode and selected-row projection.
Normalization uses the double norm of the rounded atom. Scoring stays
FP32. Across six fixtures the labels, scales and projections matched
the same scan on independently rounded FP32 storage exactly.

## Accuracy against original compact FP32

Changed labels per 256 signals from [the archive](data/dictionary-three.jsonl).
Each table has 16,384 atoms with 32 coefficients. The clustered fixtures
contain groups of sixteen near ties.

| Fixture | BF16 | FP16 | Three bytes |
|---|---:|---:|---:|
| Real random | 0 | 0 | 0 |
| Complex random | 0 | 0 | 0 |
| Real decay | 169 | 59 | 7 |
| Complex decay | 24 | 5 | 0 |
| Real cluster | 230 | 222 | 225 |
| Complex cluster | 231 | 241 | 226 |

Three bytes improved relative projection and scale L2 errors over both
half formats on every fixture. Real decay projection error fell from
0.0018 with FP16 to 0.00047. Even this increased precision lost more
labels than FP16 on the real cluster. Keep FP32 for label-sensitive use.
The benchmark provides no exact fallback or parameter-map guarantee.

## Storage and reproduction

Including one eight-byte norm per row, real tables used 1,703,936 bytes
and complex tables 3,276,800 bytes, saving 23.5% and 24.2% over compact
FP32. Padding rounds row counts up to multiples of 64. A separate 24 KiB
scratch budget covers the scan. Inputs, outputs and group packing buffers
are extra. Verification keeps original atoms, reference outputs and an
independently rounded dictionary. Linux peak RSS for the entire Python
process was 292,252 KiB including verification. The compiler subprocess
is excluded. No per-format peak or speed advantage is inferred from this
run. The archive reports preparation and three warm calls per case.

Run on CPU 3, one worker, from revision 6609bfd3 with this change.

```sh
export OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests
taskset -c 3 python -c 'from bench.dictionary_three import main; import resource,sys; main(); print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)'
python -m unittest bench.test_dictionary_three bench.test_dictionary_workspace bench.test_dictionary_queries bench.test_dictionary_compact
```
