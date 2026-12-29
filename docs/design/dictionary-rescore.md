# How many rounded dictionary candidates recover the FP32 match? (#254 M1)

Rescoring 16 candidates recovered all 1,536 FP16 selections and 1,528 of
1,536 BF16 selections across the [half-storage fixtures](dictionary-half.md).
All eight remaining misses were on real decays. **None had a tie at the
cutoff.** A fixed width and a tie check cannot guarantee native FP32 labels.
The clusters contain exactly 16 near duplicates apiece, so their recovery at
16 says little about wider clusters.

## Misses per 256 signals

The last two columns show how often the eighth and ninth rounded scores
tie, and how many misses would remain if an exhaustive search resolved
every such case. This fallback count is computed against the reference.
The driver does not time or run a second search for those cases.

| Atoms | Storage | k=1 | 2 | 4 | 8 | 16 | Ties at 8 | Left at 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Real decay | FP16 | 59 | 20 | 3 | 1 | 0 | 2 | 1 |
| Real decay | BF16 | 169 | 100 | 51 | 23 | 8 | 1 | 23 |
| Complex decay | FP16 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| Complex decay | BF16 | 24 | 5 | 1 | 0 | 0 | 0 | 0 |
| Real cluster | FP16 | 222 | 196 | 173 | 111 | 0 | 219 | 16 |
| Real cluster | BF16 | 230 | 216 | 174 | 113 | 0 | 223 | 18 |
| Complex cluster | FP16 | 241 | 223 | 189 | 116 | 0 | 169 | 39 |
| Complex cluster | BF16 | 231 | 219 | 191 | 120 | 0 | 166 | 47 |

Random controls had zero misses and cutoff ties throughout. The projection
uses the selected **original** atom even for k=1. For BF16 real decays its
relative norm error fell from 0.00462 at k=1 to 0.000270 at 16. For all
clusters at k=8 projection errors were at most 0.000104 despite more than
100 wrong labels each. Recovered IDs reproduced native projections exactly.

## What was measured

[Python driver](../../bench/dictionary_rescore.py),
[CPU helper](../../bench/dictionary_rescore.cpp) and
[60 records](data/dictionary-rescore.jsonl). Reuse 16,384 atoms of length
32 per case, rounding raw components before normalization. The helper
applies native power-of-two signal scaling and the CPU header's FP32
squared-correlation scorer. It scans rows in original order, retaining the
best 17 with lower original IDs first on ties. The extra score detects a
tie at 16. Gather the first 16 original unit rows into one padded native
group and compare prefixes, again preferring the smallest original ID.

An early check caught different near-tie answers from separately inlined
copies of the scoring loop. Both stages now call the same compiled function.
The run checks the first ranked ID against exhaustive native
`Dictionary.match` with `Nearest.whole = 1` for each of FP32, FP16-decoded
and BF16-decoded rows. It also checks that no prefix containing the FP32
winner loses it in rescoring. This agreement is specific to the tested
build and inputs.

The helper returns 17 int32 IDs and 33 FP32 scores per voxel, 50 KiB for
256 voxels. Its single group, scaled voxel and 64 scores take another
8,576 bytes real or 16,896 complex. A dense FP32 score matrix would take
16 MiB. This describes logical scoring buffers only. Exact rescoring still
needs original rows (2 MiB real or 4 MiB complex) in addition to the half
payload (1 or 2 MiB). The experiment also holds decoded rows, normalized
copies, native tables, and reference and diagnostic tensors. No peak
memory or throughput claim.

Run with CPU formula support and test dependencies. Recorded on 6f5092b7,
one worker, GCC 14.2.0, x86-64-v4 CPU formula module, PyTorch 2.16.0+cpu.
The driver compiles the helper with g++ in a temporary directory.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests python -m bench.dictionary_rescore
python -m unittest bench.test_dictionary_rescore bench.test_dictionary_half bench.test_dictionary_tiles bench.test_dictionary_int8
```
