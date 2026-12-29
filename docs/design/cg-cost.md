# Why CPU BF16-map corrections cost more (#254 M3)

The [SENSE refinement experiment](cg-refinement.md) spent time on
correction solves and repeated checks even when the map format was
unchanged. A first-round restart rule saved 42 normal products in each
of six difficult cases, but direct FP32 remained fastest at the median
in all four groups. Leave this heuristic in the benchmark.

## Controlled comparison

The [driver](../../bench/cg_cost.py) passes each operator directly to
native CG during timing. A separate counted callback replay checks that
the status and round count agree and the dense residual differs by at
most 1e-7. Product counts include the original FP32 residual checks.
All timed results passed the independent complex128 residual criterion
of 1e-5. The largest relative image error was 1.66e-5.

Each entry gives **milliseconds / normal products**. Times are medians
across six seed medians. Each seed has five warm trials per variant in
shuffled order. Seeds 254–256 repeat #615, and 257–259 extend the same
development distribution. [Raw profile](data/cg-cost.jsonl).

| Sampling | Shift | Direct FP32 | FP32 corrections | Rounded then widened | BF16 storage | Early restart |
|---|---:|---:|---:|---:|---:|---:|
| 50% | 0.1 | 0.98 / 16 | 1.60 / 19 | 1.95 / 19 | 2.07 / 19 | 2.07 / 19 |
| 50% | 0.001 | 1.63 / 23 | 2.25 / 27 | 2.56 / 27 | 2.73 / 27 | 2.82 / 27 |
| 20% | 0.1 | 1.24 / 17 | 2.37 / 21 | 1.84 / 21 | 2.14 / 21 | 2.17 / 21 |
| 20% | 0.001 | 2.02 / 52 | 4.09 / 63 | 6.24 / 115 | 6.25 / 115 | 3.73 / 73 |

Applying the same correction loop to original FP32 maps adds restarts
and checks. Rounding then widening the maps before the solve isolates
quantization from compact storage. Widened and compact paths used the
same product counts in every case. Their timing difference includes
layout, decode and measurement noise. BF16 encoding construction took
0.41 ms at the median, outside solve timing.

At 20% sampling and shift 0.001, four FP32 correction runs succeeded
without a restart. All six rounded runs needed one, even when widened.
Median compact times were 3.51 ms for inner CG, 0.75 ms for updates and
checks, and 1.79 ms for the final FP32 solve. Component medians need
not sum to the total.

## Early restart

If the first relative residual exceeds √(1e-5), a second correction at
the same contraction would miss the target. Restart in FP32 immediately.
This cost estimate never accepts a result. The original FP32 residual
check still governs acceptance. The rule skipped two 20-step rounds and
two checks on all six eventual restarts. Five ran faster. One took
6.40 ms versus 6.30 ms. The other 18 systems retained their original
paths. A synthetic test shows the rule can abandon a viable third round.

Peak RSS for the combined Python process was 311,736 KiB including all
encodings and dense references. Map payloads with original FP32 retained
are 8,192 bytes for the two FP32 paths, 16,384 for pre-widening and
12,288 for each BF16-storage path. The earlier solver-state accounting
still applies. This small shared-CPU run supports no general speed claim.

Run with CPU solver and encoding support from 6b9944e3 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_cost
python -m unittest bench.test_cg_refinement bench.test_toeplitz_guard
```
