# Measuring precision choices on a CPU product

`mr.tune_precision` binds and times alternative versions of a fixed
operator on a representative contiguous complex64 input. Use it when
replaying the resulting snapshot many times. For one application the
tuning itself may cost much more than the call.

```python
import mrlang as mr
import torch

g = torch.Generator().manual_seed(968)
w = torch.rand(15, 12, 67, 71, generator=g) / 4
x = torch.randn(12, 67, 71, generator=g, dtype=torch.complex64)
plan = mr.tune_precision(
    mr.Mix(w, x.shape), x, expected_uses=64, max_error=0.1,
    max_bytes=1100000, tiles=(128, 257), samples=7,
)
y = plan(x)
print(plan.report["candidates"][plan.report["selected"]])
```

## From operands to executable passes

The [planner](../../src/mrlang/_precision_program.py) works on the same
flat product as [precision planning](operator-precision.md). A conversion
belongs to all occurrences of a shared fixed operand. Its logical type,
storage, layout, arithmetic and accumulator, coefficient and scale bytes
are explicit in the Python IR. Lowering binds the existing generated CPU
passes. No changes to the MLIR dialect or runtime ABI are required.

FP32 holds real components, with interleaved pairs for complex values.
Floating narrowing uses nearest-even rounding. Reject nonfinite weights
and storage overflow. The reported range is per lane. A zero coefficient
budget allows only unchanged coefficients. BF16 pairs widen at use.
For [tiled dense Mix](tiled-mix.md), FP16 expands within a panel. INT8
uses symmetric codes in [−127,127] with zero point zero and FP32 scales,
global or per output row and panel. Divide by the scale, round to nearest
even and clamp. Reject nonpositive or nonfinite scales. INT8 stages
exactly in BF16, with scaling integrated in the generated product.
All these passes compute and reduce in FP32. The CPU planner has no
lower-precision accumulator candidate. It does not infer a native
instruction or a speed advantage from a compact storage dtype.

A trial cap limits flat assignments including the unchanged baseline.
The existing byte and error search proposes alternatives. Every distinct
eligible panel width adds four tiled candidates. Per-binding setup
includes fresh coefficient analysis, conversion and binding. A warm
forward includes staging, scale application, generated computation,
output allocation and dispatch. Double the batch until at least 0.5 ms
or 256 calls, then compare setup plus requested uses times the median
per-call latency. Break ties by smaller coefficient error and then stable
order. Timing is local to this host, thread count and process. The
reported CPU level describes the runtime build. No timing is reused
on another target. Rebuild the selected snapshot and recheck its size
and error. An infeasible set raises with refusal reasons.

The byte limit covers live retained arrays, including metadata and
staging, plus pass workspace. It excludes caller input and output,
search, setup, autograd and hidden library allocations. Tuning releases
each trial operator before the next. The generator can retain analysis
copies while searching. The report separates overall tuning time from
the per-candidate forecast. The selected bound estimates the absolute
induced L2 change per unit input norm from coefficient conversion.
It excludes execution roundoff, solver propagation and statistical error.
Use the same shape and layout at replay. Re-plan after parameter changes.

## CPU development check

Run `MRLANG_JIT=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python -m bench.precision_program`.
Standard output contains three JSON reports and standard error lists the
admitted candidates. The independent reference uses complex128 einsum.
One replay on a shared host produced these choices.

| Coefficient allowance | Byte limit | Selected storage | Live bytes | Measured change per input norm |
|---:|---:|---|---:|---:|
| 0 | unlimited | FP32 | 3,425,040 | 2.98e−8 |
| 0.1 | unlimited | BF16 | 1,712,520 | 8.27e−4 |
| 0.1 | 1,100,000 | INT8 row block, 257 sites | 1,020,860 | 2.19e−3 |

FP32 warm latency varied from 1.59 to 10.34 ms across the first two
searches during concurrent builds. The ranking is evidence about those
samples only. The memory cutoff is reproducible. Tests independently
replay the arithmetic of each score, check shared and pinned operands,
an impossible exact byte budget, and a second case where only INT8 fits.
