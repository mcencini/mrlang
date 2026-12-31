# Borrowing CPU dictionary rows for refinement (#254)

`mr.RefinedDictionary` offers a smaller retained table than ordinary
matching when the caller can keep the original atoms unchanged. Choose
it explicitly when retaining the source is acceptable and the extra
refinement work is worth the observed label accuracy.

```python
table = mr.RefinedDictionary(atoms, values)
fit = table.match(image, axis=0)
projected = table.project(image.clone(), axis=0)
prior = mr.priors.InDictionary(table, axis=0)
```

Atoms are fixed, strided, versioned CPU float32 or complex64 tensors.
The table holds a detached view into their storage. Rebuild after writing
to the source. Concurrent writes and changes through NumPy, external
aliases or `.data` are unsupported. Ordinary PyTorch writes invalidate
the table before its next search or derivative. Inference tensors have
no version counter and are rejected as sources. The in-place projector
rejects images sharing the atoms' storage. Optional values are copied.
Images must use float32 or complex64, with complex images for complex
atoms. An unrepresentable scale or projection raises an arithmetic error.
After a projection error discard the destination since earlier tiles may
have been written.

## What runs

The [public implementation](../../src/mrlang/_refined_dictionary.py)
uses PyTorch CPU operations with the [compact traversal](../../src/mrlang/_compact_dictionary.py).
It needs no native compilation. Construction rounds normalized directions
to FP16, keeps one FP32 reciprocal length per atom, and measures the largest
chord to the decoded directions and their largest norm departure from one.

For a normalized query, correlation at least c with either unit direction
implies correlation at least cos(acos(c) + angle) with the other, where
angle is the [angular allowance](dictionary-adaptive.md). Apply this
first to the best decoded score, then to the better of that lower bound
and the current original winner. Keep every decoded score reaching the
resulting threshold. The two comparisons include empirical slack for FP32
evaluation. CPU autocast is disabled for screening. Under a lower global
matrix multiplication precision setting all rows go to refinement.

Surviving pairs use normalized originals and FP64 correlations. Equal
scores take the lowest original index, including across tiles. Zero
signals select row zero. There is no fixed shortlist cutoff. This
procedure still permits label differences against ordinary matching.
The angular argument assumes exact arithmetic and the floating-point
allowance depends on the scorer. For the selected original direction u,
the projection is u times its Hermitian inner product with the image.
Scale multiplies that inner product by the retained reciprocal length.
These products stay wide until the final cast. Values use original labels.
The prior saves labels and reuses the same projector in JVP and backward,
holding labels fixed. The switching boundaries are nondifferentiable.

## Memory and CPU observation

Retained tensor bytes equal the backing storage of the original atoms
plus half their logical bytes, four bytes per row and optional copied
values. The source counts even when it is a view into a larger allocation.
The screen covers at most 512 atoms and 256 queries per tile, capped at
32,768 pairs. Pair coordinates take at most two int64 entries per pair.
At most 512 pairs at a time gather original rows and signals. Even when
every row survives, the same bounds apply. Contiguous image copies for
noncontiguous inputs, outputs, saved labels, temporary tensor operations
and library workspace are separate from retained storage.

[One fresh-process comparison](data/dictionary-refined.jsonl) used 16,384
synthetic rotating two-decay atoms with 32 complex coefficients and 4,096
noisy queries. Each method used one CPU thread in a separate Linux process.
The children ran concurrently. Projection includes a fresh copy. The first
ordinary match includes native preparation. These are single observations
under shared CPU load.

| Method | Retained bytes including source | Peak RSS MiB | Setup ms | Match ms | Project ms |
|---|---:|---:|---:|---:|---:|
| Ordinary | 25,709,056 | 294.39 | 79 | 3,406 | 418 |
| Refined | 6,356,992 | 202.55 | 138 | 4,846 | 3,887 |

All 4,096 labels agreed. Maximum absolute differences were 9.54e-7 for
scale and 3.58e-7 for projection. The refined implementation used less
memory and took longer in this comparison. Compiler lowering, speed
improvements and device execution remain separate work.

```sh
export OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests
python -m bench.dictionary_refined
python -m pytest -q src/tests/test_refined_dictionary.py
```

## Accuracy-aware selection

To include refinement in the public CPU tuner, opt into borrowing and
give an explicit label-change or parameter-RMSE limit. The admissible
trial with the lowest measured cost for the requested workload wins.
The default candidate list stays unchanged.

```python
plan = mr.tune_dictionary(
    atoms, example, axis=1, matches=1, projections=1,
    budget=6_356_992, try_refined=True, max_label_change=0,
)
fit = plan.dictionary.match(image, axis=1)
```

With a strict label check and the cap above, the [same synthetic case](data/dictionary-refined-selection.jsonl)
chose the refined table. Ordinary storage needed at least 12,713,984 bytes,
so calibration used [tiled reference labels](dictionary-calibration.md).
The compact trial took 927 ms and changed two labels. The refined trial
took 7,933 ms and changed none, fitting the cap exactly including the
source. Total calibration took 9,370 ms. Its process peak was 205.64 MiB.
These times include one match and one projection. The cap applies to
retained dictionary storage alone.

A zero label tolerance on the example gives no guarantee on other images
or on scale and projection. As for other rounded candidates, setting
`max_label_change=1` alone permits skipping comparison. Supplying
`max_value_rmse` checks each real parameter map, including with a label
limit. If the returned dictionary is refined, the source lifetime and
mutation rules above apply on replay.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests python -m bench.dictionary_refined --tune
```
