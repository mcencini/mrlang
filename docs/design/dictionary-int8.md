# INT8 screening for dictionary matching on CPU (#254 M1)

Renormalizing the decoded rows lets the screen use the angle to the voxel.
On synthetic decays this cut exhaustive fallback from 221 to 35 of 384
nonzero trials at the same cap of eight atoms. Keep the original scorer
available. On clusters of near duplicates even a fixed top eight dropped
the native winner in 19–34 of 64 trials per configuration.

## Protocol

[Driver](../../bench/dictionary_int8.py) and [18 records](data/dictionary-int8.jsonl)
on 3afb2c64, PyTorch 2.16.0+cpu, one thread, GCC 14.2.0 CPU formula module
(`-O3 -march=x86-64-v4 -fopenmp`). With the CPU runtime and test dependencies
available, run from the repository root.

```sh
PYTHONPATH=src:src/tests python -m bench.dictionary_int8
python -m unittest bench.test_dictionary_int8
```

Each dictionary has 512 atoms of length 32. The fixtures reuse
`src/tests/test_dictionary.py` for noisy scaled signals and the decay surface.
The three cases are real, complex signals on real atoms (phase), and complex
signals on complex atoms. Controls use Gaussian rows or groups of 16 copies
of a Gaussian row perturbed by Gaussian noise of scale 1e-4. The latter use
no added voxel noise. Each case repeats 64 signals and one zero at both
block widths. These repeats share inputs.

The baseline forces `Nearest.whole = 1` for native exhaustive FP32
`Dictionary.match` and `project`. The candidate search uses only the
compressed representation and the voxel. Rebuild a subdictionary from the
original atoms in increasing original ID order, then run the same exhaustive
native methods and remap the index. This preserves first-ID tie ordering.
Zero, invalid screening arithmetic or more than eight surviving IDs request
the full dictionary. The reference result only enters diagnostics. Separate
FP64 Hermitian dot products measure ranking sensitivity.

## Screening

Use the Toeplitz bench's symmetric INT8 codec on normalized FP32 rows, one
FP32 scale per contiguous block of 8 or 32 numbers, real and imaginary parts
separate. Decode, divide each row by its joint norm in double precision,
and store the row error norm rounded up one FP32 step after conversion.
The decoded unit direction and normalized voxel are cast to single precision
for the approximate dot.

For original unit row u, decoded unit direction q, and unit voxel v, let
d = ‖u − q‖ and c = |qᴴv|. The simple interval has radius d by Cauchy–Schwarz.
Project u and v onto the complex line through q and its orthogonal complement.
Since |qᴴu| ≥ Re(qᴴu) = 1 − d²/2, the parallel term changes magnitude by
at most c d²/2. The residual of u has norm at most d, and that of v has norm
√(1 − c²). The triangle inequality then gives the angular interval

    | |uᴴv| − c | ≤ d²/2 + d √(1 − c²).

This derivation assumes exact unit directions and arithmetic. Both screens
add an empirical 16 K ε32 slack. Clamping a negative radicand to zero,
normalization, dot products and the native scaled squared-score comparison
still need a floating-point error analysis before any guaranteed pruning.
See the [rerank contract](dictionary-rerank-contract.md). Retain every upper
endpoint at least as large as the maximum lower endpoint, including equality.

## Results

Counts per 64 nonzero decay signals. Each zero adds one fallback to both
columns in the archive. Reranked rows exclude exhaustive fallback.

| Signals | Width | INT8 winner changed | Simple fallback | Angular fallback | Reranked rows |
|---|---:|---:|---:|---:|---:|
| Real | 8 | 2 | 50 | 9 | 193 |
| Real | 32 | 5 | 53 | 12 | 206 |
| Phase | 8 | 7 | 50 | 6 | 196 |
| Phase | 32 | 10 | 55 | 8 | 231 |
| Complex | 8 | 0 | 2 | 0 | 93 |
| Complex | 32 | 1 | 11 | 0 | 99 |

All 384 nonzero Gaussian controls passed the angular screen. All 384
near-duplicate trials fell back. In the clusters the FP64 winner differed
from native FP32 on 58, 59 and 62 of 64 inputs respectively, despite the
maximum observed FP64 correlation loss of the INT8 first choice relative
to the native choice staying below 2.6e-8. A small score discrepancy alone
cannot ensure the same atom. Across 733 screened reranks and 437 fallbacks,
no retained set omitted the native winner, no final ID changed and maximum
absolute scale and projection differences were zero.

## Storage

Logical bytes per dictionary, excluding format headers and alignment.

| Atoms | Width | Codes | Scales | Radii | Screen total | FP32 rows |
|---|---:|---:|---:|---:|---:|---:|
| Real | 8 | 16384 | 8192 | 2048 | 26624 | 65536 |
| Real | 32 | 16384 | 2048 | 2048 | 20480 | 65536 |
| Complex | 8 | 32768 | 16384 | 2048 | 51200 | 131072 |
| Complex | 32 | 32768 | 4096 | 2048 | 38912 | 131072 |

Normalization is recomputed on decode. Exact reranking still requires
original rows. The benchmark also holds the dictionary's double unit rows
(131072 or 262144 bytes), 4096 bytes of reciprocal norms, decoded FP32
rows, native layouts and temporary subdictionaries. Screening keeps score
vectors for one voxel at a time, with up to 64 bytes of accepted int64 IDs.
The diagnostic sort and interval masks can use full row-length vectors.
These figures describe payloads only. The experiment provides no peak
memory, speedup, device or integer arithmetic claim.
