# Choosing precision for a whole CPU temporal product

The [native arithmetic study](subspace-arithmetic.md) found that packing
fresh inputs erased BF16's potential speed advantage. A sufficiently
small **memory** budget changes the decision. `tune_subspace` compares the
generated FP32 execution with library matrix products on an example,
including conversion, reduction precision, spatial tiling and an option
to combine two temporal maps. No rank or model parameter is optimized.

```python
analysis = mr.Mix(basis, x.shape)
synthesis = mr.Mix(basis.T, analysis.oshape)
op = synthesis @ analysis
policy = mr.PrecisionPolicy(max_output_error=0.1, max_objective_error=0.02)
plan = mr.tune_subspace(op, x, policy=policy, target=x, expected_uses=64,
                        max_bytes=1 << 20, tiles=(32, 128))
y = plan(x)
print(plan.report["candidates"][plan.report["selected"]])
```

The operator must contain one or two unpinned, fixed, real FP32 dense
matrices on axis zero. The signals must be fixed contiguous complex64 CPU
arrays with resolved conjugation and sign. Autocast and reduced FP32 modes
are refused. This is a forward evaluation snapshot. Rebuild after changing
the operator or execution environment. Neither the choice nor the
input-dependent quantizer supports differentiation.

## Search and safeguards

Without a positive output allowance only generated FP32 runs. When
enabled, the search also considers interleaved real and imaginary columns
in FP32, BF16 and scaled INT8. A pair can run in order, or as one matrix
formed in FP64 before conversion. INT8 supports the single contraction,
including a folded pair. Rounding can move the result even for a folded
FP32 matrix.

* The reference is MRLang's generated product from `plan_precision`.
  Generated and interleaved FP32 accumulate in FP32.
* For BF16 the CPU must report AVX512 BF16 or AMX BF16 with oneDNN
  enabled. Inputs and weights are rounded to BF16. FP32 dot accumulation
  is followed by BF16 writeback at each product. The output is widened.
  The CPU used here reported oneDNN `brg_matmul:avx512_core_bf16` on a
  representative large contraction. Tiny products can dispatch differently.
* INT8 requires CPU dot capability, the library integer matrix product
  and oneDNN enabled. Scale each weight row and each input tile by its
  peak absolute component divided by 127. Use 1 for an all-zero group.
  Refuse subnormal scales. Round to nearest even and clamp symmetrically
  to ±127 with zero point zero. PyTorch's integer GEMM accumulates to
  INT32. The reduction width times 127² must fit within 2²⁴ for exact
  integer conversion to FP32 before applying the two scales.
* The byte limit covers retained coefficients and scales, and the peak
  explicit tensor workspace in one call. BF16 counts the largest adjacent
  pair of packed matrices of signals. INT8 counts the larger of packing
  scratch plus codes and codes plus integer output. Include the two
  FP32 scalar results used for finite checks. The limit excludes caller
  I/O, internal library allocations, preparation of the folded matrix,
  calibration and the full reference used during calibration.
* Every candidate passes the [same policy check](precision-propagation.md)
  against the reference on the example. Exclude nonfinite products and
  candidates exceeding the absolute L2 or optional objective limits. Refuse
  if no candidate qualifies. The coefficient norm covers the matrix
  perturbation alone. It excludes activation conversion and writeback.
  The measured check includes them all. For a different input, call
  `policy.check(plan, x, target=target, reference=reference)` to check
  again with a fresh trusted output and recover when necessary.

## Development evidence

[Raw trials](data/subspace-program.jsonl) cover the exponential-decay
fixture used in the arithmetic study on one shared Xeon Platinum 8573C
thread, PyTorch 2.16.0+cpu. The example tolerance is 3% of the generated
output norm. Forecast first-use time plus 63 repetitions at the median
of five warm samples. Batch short calls up to 256 repetitions. All times
include conversion and finite checks. Tuning cost is reported separately.

| Frames → rank → frames | Sites | Budget, bytes | Selected | Tile | Planned bytes | Relative drift | First / warm ms |
|---|---:|---:|---|---:|---:|---:|---:|
| 64 → 8 | 4096 | Open | FP32 | 4096 | 2056 | 1.88e−7 | 10.34 / 0.65 |
| 64 → 8 → 64 | 4096 | Open | Folded FP32 | 4096 | 16392 | 1.94e−7 | 7.60 / 7.91 |
| 128 → 64 | 100 | 20000 | BF16 | 4 | 19456 | 0.234% | 3.39 / 7.63 |
| 128 → 64 | 100 | 14000 | INT8 | 4 | 13568 | 0.713% | 11.90 / 6.23 |
| 128 → 64 → 128 | 100 | 36000 | Folded BF16 | 2 | 34816 | 0.192% | 46.92 / 8.51 |

The 128 → 64 generated FP32 program required 32776 bytes. At 14000
bytes only tiled INT8 passed both gates. At 20000 bytes BF16 and INT8
both qualified. The paired 36000-byte example admitted split BF16,
folded BF16 and folded INT8. Timings varied substantially under concurrent
builds. An earlier paired run selected folded INT8 with 1.336% drift.
These measurements demonstrate feasible choices under different budgets.
They give no reliable speed ranking across machines. Tuning took 51 to
2515 ms and may cost more than it saves on a short run.

Reproduce with one CPU thread, installed CPU lines, `MRLANG_HALVES=0`,
`MRLANG_JIT=0` and `PYTHONPATH=src:src/tests`.

```sh
taskset -c 4 python -m bench.subspace_program
python -m pytest -q src/tests/test_{subspace_precision,precision_policy}.py
```
