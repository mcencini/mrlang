# Selecting a SENSE map format under two budgets (#254 M4)

A [CPU selector](../../bench/cg_map_choice.py) tries the least map
storage first, including decode space. It checks each computed image
against an estimated relative error tolerance and stops on acceptance.
At 1% with 8,192 bytes it returned 12 FP16 solutions and 12 FP32
solutions. All 24 passed the subsequent dense audit. Reducing the cap
to 6,432 bytes refused the latter 12.

**The search is expensive.** At 8,192 bytes the accepted attempts used
698 normal products and the discarded attempts used 2,757 more. Mean
chosen map cost was 7,312 bytes, 10.7% below always using FP32. That
is the cost of the selected representation. The search itself still
needed the 8,192-byte option on half of these systems.

## Decision procedure

1. Compute the [layout sizes](cg-map-formats.md) from coil and image
   dimensions. Skip unavailable block shapes and formats above the cap.
   Sort by increasing bytes, preferring FP16 to BF16 at equal cost.
2. Regenerate identical fixed inputs for the next trial. Solve using
   native CPU CG with FP32 arithmetic and a counted callback. Reject
   unrepresentable formats, nonfinite results and missing error bounds.
3. For compact maps, apply the [spatial error estimate](cg-image.md).
   For FP32, divide the measured residual norm by the positive shift
   to bound absolute error and use the same relative denominator check.
   Return only an admitted image. Refuse when no candidate qualifies.
4. Only after all four decisions for a fixture, regenerate the dense
   reference and audit each returned image. This audit cannot select
   a representation. As before, floating-point roundoff is outside
   the real-arithmetic argument.

## CPU results

[Decision log](data/cg-map-choice.jsonl). Each row below covers 24
systems. Trials and products are sums including failures. Time is
the median of one run per system including setup and all retries.

| Bytes | Image target | Chosen | Refused | Attempts | Products | ms |
|---:|---:|---|---:|---:|---:|---:|
| 4,400 | 5% | 12 coil INT8 | 12 | 24 | 791 | 20.26 |
| 4,896 | 3% | 1 coil INT8, 8 block INT8 | 15 | 47 | 1,564 | 39.22 |
| 6,432 | 1% | 12 FP16 | 12 | 84 | 2,958 | 64.62 |
| 8,192 | 1% | 12 FP16, 12 FP32 | 0 | 96 | 3,455 | 69.28 |

The cap covers active map tensors, scales, error metadata and one-coil
decode space. Storage references check that original maps expire before
compact solves and that packed codes, error grid and decode buffer expire
between attempts. Each setup separately needs the FP32 source, packing
temporaries and original RHS calculation. Regeneration is a fixture
assumption. The cap excludes these setup costs, signal and mask tensors,
FFT and solver workspaces, diagnostic copies and Python overhead.
Combined Linux process peak RSS reached 312,876 KiB including diagnostics.

This benchmark uses the existing 24 development systems on one CPU
worker. There is no production policy or speed claim. Run with CPU
solver and encoding support from cfe3fdb1 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_choice
python -m unittest bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard
```
