# FP16 and BF16 dictionary storage with native FP32 matching (#254 M1)

Half-width raw atoms changed many fitted labels even when projection errors
were small. For real decays, BF16 changed 169 of 256 IDs and gave a relative
scale error of 0.133 with relative projection error 0.00488. Of those 169
changes, 167 had a unique best score on both sides. Tie handling alone cannot
recover the reference. Keep original atoms available when labels matter.

## Method

[Driver](../../bench/dictionary_half.py) and [18 records](data/dictionary-half.jsonl).
Reuse the exact [tiled experiment](dictionary-tiles.md) fixtures of 16,384
atoms, 32 coefficients and 256 signals per case. Only the raw atom components
are rounded. Real and imaginary parts are stored separately as actual FP16
or BF16 tensor elements, with no scales. A nonfinite result or whole row
rounded to zero rejects storage. Decode to FP32 before constructing the
dictionary, so native preprocessing including normalization in double and
FP32 exhaustive accumulation is identical across formats. Signals are
unchanged. An FP32 round trip reproduced all IDs, scales and projections.

For each nonzero signal, compare the forward winner with the winner after
reversing atom order and mapping back. Exhaustive CPU scoring accumulates
each dot in coefficient order and chooses the lowest ID on equal scores.
Reversing the IDs therefore selects the highest original ID among maxima.
Differences expose tied maxima without treating a small gap as equality.
A collision counts tied cases where those two raw decoded rows also coincide.

## Results

Counts are per 256 signals. Unique counts changes with unique winners under
both the tested and reference storage. Errors are the norm of the difference
divided by the FP32 reference norm across all signals, including label changes.

| Atoms | Storage | Changed | Unique | Tied maxima | Collisions | Scale error | Projection error |
|---|---|---:|---:|---:|---:|---:|---:|
| Real random | FP16 | 0 | 0 | 0 | 0 | 6.27e-5 | 1.98e-4 |
| Real random | BF16 | 0 | 0 | 0 | 0 | 4.54e-4 | 1.56e-3 |
| Real decay | FP16 | 59 | 58 | 3 | 0 | 7.16e-3 | 1.76e-3 |
| Real decay | BF16 | 169 | 167 | 2 | 0 | 1.33e-1 | 4.88e-3 |
| Real cluster | FP16 | 222 | 46 | 147 | 0 | 6.88e-5 | 2.48e-4 |
| Real cluster | BF16 | 230 | 38 | 177 | 45 | 5.15e-4 | 1.59e-3 |
| Complex random | FP16 | 0 | 0 | 0 | 0 | 5.33e-5 | 1.98e-4 |
| Complex random | BF16 | 0 | 0 | 0 | 0 | 3.99e-4 | 1.60e-3 |
| Complex decay | FP16 | 5 | 5 | 0 | 0 | 6.59e-3 | 1.60e-3 |
| Complex decay | BF16 | 24 | 24 | 0 | 0 | 1.78e-2 | 4.87e-3 |
| Complex cluster | FP16 | 241 | 117 | 82 | 0 | 5.65e-5 | 2.41e-4 |
| Complex cluster | BF16 | 231 | 111 | 88 | 6 | 4.45e-4 | 1.61e-3 |

The native FP32 reference already had 138 real and 78 complex clustered
ties, two real decay ties and none elsewhere. Near duplicates can preserve
the projection while changing the chosen parameter row.

## Space and reproduction

Raw storage falls from 2 MiB to 1 MiB real or 4 MiB to 2 MiB complex.
The CPU formula library still requests 2,206,208 or 4,344,320 bytes
respectively for one grouped FP32 table via `mrlang_cpu_formula_cones_size`.
This excludes the decoded atoms, double unit rows, reciprocal norms and other
runtime allocations. The experiment measures storage effects only, with no
peak memory or speed claim.

Run with the CPU formula module and test dependencies as in the tiled
experiment (base 2f8b52a3, one worker, PyTorch 2.16.0+cpu).

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests python -m bench.dictionary_half
python -m unittest bench.test_dictionary_half bench.test_dictionary_tiles bench.test_dictionary_int8
```
