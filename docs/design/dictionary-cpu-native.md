# Using the CPU exhaustive scorer with compact rows

The internal [compact dictionary](dictionary-cpu-storage.md) accepts
`CompactDictionary(atoms, values, native=True)`. This requires a rebuilt CPU
formula library. A missing entry point raises `NotImplementedError`. Omitting
the flag keeps the PyTorch scorer, including with older modules. The ordinary
`mr.Dictionary` remains unchanged.

## Short tables

For up to 512 rows of at most eight coefficients, updated formula modules
can [search across voxels](dictionary-cpu-lanes.md) with one decoded
tile. That path adds one FP32 length per complex atom. The grouped
algorithm below remains the fallback for other shapes and for earlier
versions of the native scorer.

## Grouped execution

The CPU formula library exposes its existing exhaustive NEAREST search
on grouped FP32 rows, with optional squared winner scores. All tiles use
the same power-of-two signal scaling. The search reads each group in row
order, taking the first maximum. Zero padding cannot beat a valid row.
The next tile replaces a label only on a strict improvement. A zero
signal returns row zero with score zero, even following a nonzero signal.
Matching, projection and the saved-label derivatives still use the same
decoded directions and original reciprocal norms.

The native path batches up to 1,024 voxels and decodes up to 512 search
rows. It retains neither a native table nor cones. For real or complex
rows with C = 1 or 2 components per coefficient, K coefficients, P rows
rounded up to a multiple of 64, the packed tile and order use
`4 P (CK + 1)` bytes. The native search uses 2K floats of caller scratch
plus its existing fixed group temporaries. No voxel-by-atom array is
allocated. Other tensor work includes decoded rows, real/imaginary
packing copies, selected directions and query batches, all bounded
by tile or batch size times K, plus per-voxel indices and scores.
The larger batch can increase these signal buffers. Retained bytes below
include values and runtime layouts, excluding source data held separately
by the experiment, outputs and temporary buffers.

## Paired CPU replay at #768

Run `MRLANG_WISDOM=0 taskset -c 2 python -m bench.dictionary_cpu_native` with rebuilt CPU
modules. [Data](data/dictionary-cpu-native.jsonl) cover the same twelve
24 × 24 SENSE cases as the earlier study, with four coefficients and
400 rows. Time construction, matching after eight CG iterations, 40 FISTA
steps with the dictionary prior and final matching. Reverse order on the
second seed after warmup. Ratios are medians of six paired times per row
on a shared CPU with one thread. Timings are directional.

| Atoms | PyTorch compact ms | Native compact ms | Ordinary ms | PyTorch / native | Native / ordinary | Compact bytes (either) | Ordinary bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real | 421.4 | 79.0 | 48.1 | 5.04× | 1.74× | 8,000 | 72,832 |
| Complex | 441.0 | 91.5 | 46.7 | 4.53× | 1.99× | 11,200 | 126,848 |

The two compact scorers share storage semantics. Their FP32 accumulation
order, scaling and magnitude comparisons differ. On the common CG images,
191 real and 36 complex labels changed out of 3,456 each. Against exhaustive
FP64 normalized correlations of the rounded rows, the largest native
score loss across CG and final fits was below 2.56e-7. This checks each
fit on its own input. It cannot certify identical reconstruction paths.

After FISTA, 820 real and 221 complex labels differed from compact
PyTorch. Maximum relative image and scale drift were 0.00128 and 0.00239.
The native compact result differed from the ordinary full-precision
dictionary in 1,007 real and 427 complex labels. Relative image drift
reached 0.00181. These changes matter for quantitative maps. Neither
compact path is selected automatically.
