# Compiling rounded dictionary rows for CPU matching

A rounded dictionary has two deployment choices. Streaming retains the
FP16 codes and decodes tiles. Compilation decodes them once and prepares
the same generated voxel programs used by `Dictionary`. This costs extra
FP32 storage and avoids repeated decoding and Python dispatch over tiles.
Both are explicit approximations.

```python
table = mr.CompactDictionary(atoms, values).compile()
fit = table.match(x, axis=0)
prior = mr.priors.InDictionary(table, axis=0)
```

For signals longer than the short-vector scorer supports, `tune_dictionary`
includes this compiled candidate when the caller gives a label-change or
parameter-RMSE limit. The tuner accounts for the decoded directions before
allocation and charges actual retained layouts after use. This cap applies
to the selected representation for the exercised operations. It excludes
calibration, process RSS, further layouts and differentiation. Concurrent
plans with identical rows can share a gather table, keeping the previous
plan’s row storage live alongside the new directions. Retain the selected
plan and release unused plans. Short signals still use the existing
candidate list. With no approximation allowance the ordinary plan is the
only candidate.

## Computation

Fixed CPU float32 and complex64 rows are normalized in double, stored as
FP16 components and renormalized on decode in FP32. Original reciprocal
lengths use FP32. Real atoms accept either signal dtype. Complex atoms
require complex signals. The compiled object releases its dependence on
the codes and original atoms. It retains parameter values, reciprocal
lengths and FP32 unit directions. The first call prepares search and
gather layouts. The ordinary formula writer emits NEAREST followed by
TAKEN and scalar operations in one program, even for small rounded tables.
Equal computed scores keep the first original row. Zero signals select
row zero at scale zero. A complex scale includes the receive phase.

For a selected direction $u$ and original norm $r$, scale is
$u^H s / r$ and the projection is $u u^H s$. The prior writes in place
on an ordinary contiguous input. A tracked input saves labels and its
JVP and pullback use only the selected rows. There is no derivative of
the discrete choice, the atom table or the precision decision. Rounding
and score reduction order can change near ties. Original-row refinement
cannot be lowered by dropping that stage and is explicitly refused.

## CPU development check

Run with the built formula library, `PYTHONPATH=src:src/tests`,
`MRLANG_HALVES=0`, `MRLANG_JIT=0` and one CPU thread.

```sh
python bench/dictionary_deployment.py
python -m pytest -q src/tests/test_compiled_compact.py
```

The example uses complex two-decay rows with rotation, arbitrary amplitude
and phase, and additive noise. Each call pair matches and projects the
same image. Cold wall time includes construction, first use and an input
copy for projection. Warm time is the median of seven pairs with copying
outside timing. CPU 4 was shared with other builds. Times are illustrative
and comparisons should be repeated on the target machine.

| Rows × rank | Voxels | Deployment | Retained bytes | Cold ms | Warm ms | Changed labels | Relative projection error |
|---|---:|---|---:|---:|---:|---:|---:|
| 513 × 5 | 2048 | Ordinary | 150504 | 117.6 | 12.8 | 0 | 0 |
| | | Streaming | 12312 | 53.6 | 30.1 | 7 | 0.00220 |
| | | Compiled | 111516 | 102.1 | 17.4 | 7 | 0.00220 |
| 8192 × 10 | 1024 | Ordinary | 4178432 | 687.7 | 32.5 | 0 | 0 |
| | | Streaming | 360448 | 263.6 | 279.0 | 23 | 0.00258 |
| | | Compiled | 2900480 | 680.9 | 24.6 | 23 | 0.00258 |

The larger compiled table occupies 31% less space than the ordinary
representation and about eight times the space of the streamed one.
A separate run measured 8.67, 116.44 and 9.28 ms warm respectively on
the larger example. Ordinary and compiled traded places across runs.
Select according to the actual storage ceiling, validation and call
horizon. These checks cover CPU formula deployment. They give no guarantee
for other signals, downstream inference or card execution.
