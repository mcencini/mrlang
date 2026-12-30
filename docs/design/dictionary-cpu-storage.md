# Opt-in FP16 dictionary storage on CPU

For a capacity experiment, use the internal implementation directly.

```python
from mrlang._compact_dictionary import CompactDictionary

d = CompactDictionary(atoms, values)
fit = d.match(image, axis=0)
prior = mr.priors.InDictionary(d, axis=0)
```

This changes the effective dictionary. Use the standard `mr.Dictionary`
when label stability matters. The default and its compiled kernels are
unchanged. This experimental path uses existing PyTorch CPU operations.

## Semantics

Supply finite float32 or complex64 atoms and images, with complex images
for complex atoms. The constructor normalizes in double precision and rounds
real and imaginary components independently to FP16. Decoding normalizes
the rounded direction again in FP32. Multiplication by the original norm
defines the effective atom. The scale uses the conjugate inner product
with this unit direction and the stored FP32 reciprocal of the original
norm. Construction rejects unrepresentable or zero reciprocal norms.
As with other FP32 computations, the dot products and scales must fit.

Search scales each query by its largest absolute component to bound score
magnitudes. It scans every rounded row, adds terms in coefficient order
and keeps the first maximum, including row zero for zero signals. Exact
ties can arise from rounding. This path has no original-row fallback.
Projection overwrites its argument. Use the prior for differentiation.
The existing projected derivative saves one int32 index per voxel and
applies the same decoded rank-one projector in the JVP and VJP.

## Storage

For N rows of K coefficients the dictionary keeps N × (2K + 4) bytes
for real or N × (4K + 4) for complex, plus a contiguous copy of optional
values. At K = 5 and N = 300,000 this is 4.2 MB real or 7.2 MB complex,
versus 6 or 12 MB for raw FP32 atoms alone. At K = 2 real, the reciprocal
norm consumes the entire saving over raw atoms. The capacity check
drops the source before matching and projecting 65 complex voxels.
Callers must release their own sources to realize this saving.

Conversion takes up to 512 rows of double precision scratch plus norms.
Search decodes up to 512 rows at a time, with up to 256 signals and at most
32,768 dot products (256 KiB complex64 plus 128 KiB for magnitudes).
The decoded tile at K = 5 costs at most 20 KiB complex64. Additional
signal, selected-row and product temporaries scale with batch size times K.
In-place projection discards the labels after each tile. Matching and
the differentiable projector keep one int32 per voxel. At 256³ voxels
this map takes 64 MiB. Other indices, reductions and scales in the loop
scale with tile dimensions.
Outputs, any contiguous input copy, PyTorch internal temporaries and allocator
overhead are separate. These counts describe retained tensors and major
work buffers. They do not bound process RSS.

## Measurements

Run `taskset -c 2 python -m bench.dictionary_cpu_storage` and
`taskset -c 2 python -m bench.dictionary_cpu_controls` with CPU modules.
[Capacity and reconstruction](data/dictionary-cpu-storage.jsonl) reuse
the 24 × 24 SENSE development example with 400 rows, four coefficients,
two seeds, real and complex atoms and clean, 40 and 20 dB data.
After eight CG iterations, time construction, matching, 40 FISTA
iterations with the prior and final matching. Both paths use the same
source in this comparison. Count unique storage retained by each
dictionary, including parameter values and materialized runtime tables.

| Atoms | Default bytes | Compact bytes | Changed after CG / 3456 | Changed after FISTA / 3456 | Worst relative image drift | Median compact/default time |
|---|---:|---:|---:|---:|---:|---:|
| Real | 72,832 | 8,000 | 299 | 1,033 | 0.001584 | 6.61× |
| Complex | 126,848 | 11,200 | 192 | 411 | 0.001774 | 8.93× |

Across the twelve pairs, maximum relative scale drift was 0.00324.
The largest absolute changes to rate bias and RMSE were 0.00308 and
0.00123. Small image differences can conceal substantial label changes.

[Warm projection controls](data/dictionary-cpu-controls.jsonl) use the
40 dB seed 254 CG image. Ten trials alternate forward and reverse order,
excluding image copies. Median milliseconds on one shared CPU worker follow.

| Atoms | Native | 64 voxels | 163 voxels | 163 with all rows decoded in advance |
|---|---:|---:|---:|---:|
| Real | 0.65 | 14.86 | 8.76 | 7.70 |
| Complex | 0.64 | 15.30 | 9.85 | 8.14 |

All three approximate paths produced identical projections. Using 163
voxels with 200 rows per tile keeps the same score cap while amortizing
decoding and dispatch. Caching all decoded rows in a control adds 6,400
or 12,800 bytes and leaves most of the gap. This implicates the rest of
the tiled PyTorch path, including exhaustive scoring and dispatch. Native
search may also prune rows. These shared-host timings are directional.
The memory saving alone does not justify automatic selection.
