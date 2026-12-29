# FP32 rescoring after three-byte matching (#254 M1)

Two candidates recovered all seven real decay errors from
[three-byte storage](dictionary-three.md). Sixteen recovered the original
clusters, which have exactly sixteen similar atoms each. Increasing the
cluster size to 64 exposed a miss even at width 63 in both real and complex
data. **A fixed width still gives approximate labels.**

Each [case](data/dictionary-three-rescore.jsonl) uses 256 signals and
16,384 atoms with 32 coefficients. The six middle columns count labels
that differ from exhaustive native FP32 after rescoring the first k
rounded candidates. The final columns count original rows fetched by
[adaptive rescoring](dictionary-adaptive.md) up to width 16 and the
number of signals then requiring exhaustive FP32 fallback.

| Fixture | k=1 | 2 | 4 | 8 | 16 | 63 | Adaptive rows | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real random | 0 | 0 | 0 | 0 | 0 | 0 | 256 | 0 |
| Complex random | 0 | 0 | 0 | 0 | 0 | 0 | 256 | 0 |
| Real decay | 7 | 0 | 0 | 0 | 0 | 0 | 488 | 0 |
| Complex decay | 0 | 0 | 0 | 0 | 0 | 0 | 291 | 0 |
| Real cluster | 225 | 202 | 163 | 90 | 0 | 0 | 4096 | 0 |
| Complex cluster | 226 | 204 | 170 | 93 | 0 | 0 | 4096 | 0 |
| Real wide | 246 | 236 | 222 | 189 | 149 | 1 | 4096 | 256 |
| Complex wide | 245 | 234 | 220 | 192 | 159 | 1 | 4096 | 256 |

[The driver](../../bench/dictionary_three_rescore.py) reuses the compact
decoder and native CPU scorer for every prefix. Equal scores prefer the
lowest original row ID. Even width one projects onto the selected original
atom. Adaptive acceptance uses the measured worst direction change and the
existing score allowance. Including actual fallback, all 2,048 adaptive
IDs and projections matched, and scales agreed within 2e-6 absolute and
relative tolerance. This is a fixture check, without a machine-arithmetic
guarantee. Each fallback adds 16,384 original scores beyond the counts
shown. The group scorer operates on 64 lanes even for short prefixes.

At batch 32 and cap 16 the C++ scan holds 17,152 bytes real or 29,440
bytes complex for the scaled signals, norms, candidates, decoded group
and scores. The maximum at 63 is 41,472 bytes. The packed tables with
norms use 1,703,936 and 3,276,800 bytes. Rescoring also requires 2 MiB
or 4 MiB of FP32 unit directions. The validation process additionally
holds raw atoms, native dictionaries, decoded reference data, queries,
outputs and fallback workspace. There is no peak memory or speed claim.

Run on CPU 3 from 5c0a3eee with this change and CPU formula support.

```sh
export OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests
taskset -c 3 python -m bench.dictionary_three_rescore
python -m unittest bench.test_dictionary_three_rescore bench.test_dictionary_timed bench.test_dictionary_three bench.test_dictionary_workspace bench.test_dictionary_compact
```
