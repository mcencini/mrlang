# BF16 coil storage in native CPU CG corrections (#254 M3)

The [experiment](../../bench/cg_refinement.py) solved 12 regularized
Cartesian SENSE systems. Nine reached the original problem's relative
residual target of 1e-5 using only BF16-map corrections and two or three
FP32 checks. The remaining three exhausted the correction budget, then
restarted in FP32. **Keep the FP32 default.** Each group took longer
at the median with refinement, and both sets of maps must stay live.

## Method

Use four normalized complex Gaussian coil maps on a 16×16 grid, Bernoulli
sampling at the stated probability, random complex data and seeds
254–256. The original FP32 encoding A forms b = Aᴴy. Only map storage
changes in the approximate normal. Both directions use the same BF16
pairs, widened for FP32 arithmetic. Iterates remain complex64.

Starting at zero, use native mr.cg to approximately solve
(QᴴQ + λI)δ = r with the BF16-map encoding Q, 20 iterations maximum and
inner tolerance 1e-3. Update x by δ and explicitly replace r with
b − AᴴAx − λx. Accept only if ‖r‖/‖b‖ ≤ 1e-5, evaluating norms in double.
A nonfinite residual, less than 10% improvement or three unsuccessful
rounds invokes the same zero-start FP32 control used for comparison.
It allows 250 steps with internal tolerance 2.5e-6 to leave margin for
the final original-operator check. A failed control returns no image.

An independent complex128 centered Fourier matrix verifies the adjoint
RHS, then solves the dense shifted system with the actual FP32 RHS.
All 24 returned images had dense relative residuals below 9.56e-6.
The largest relative image error was 1.66e-5. These are fixture results.
Residual tolerance alone gives no uniform image-error guarantee.

## Matched residual costs

[Raw traces](data/cg-refinement.jsonl). Products are medians over three
seeds and include each true residual check. Times are medians over nine
warm CPU solves per entry, three per seed. The mixed column includes
any restart.

| Sampling | λ | Control products | Mixed BF16 + FP32 products | Restarts | Control ms | Mixed ms |
|---|---:|---:|---:|---:|---:|---:|
| 50% | 0.1 | 16 | 17 + 2 | 0 | 2.40 | 2.55 |
| 50% | 0.001 | 23 | 25 + 2 | 0 | 2.72 | 4.05 |
| 20% | 0.1 | 18 | 19 + 2 | 0 | 2.08 | 2.62 |
| 20% | 0.001 | 67 | 60 + 70 | 3 | 6.11 | 23.13 |

The native CG loop calls back into Python to count normal products in
both arms. Timing includes corrections and checks, excluding map setup,
RHS and the dense audit. These small runs do not establish deployment
performance. FP32 maps occupy 8,192 bytes and BF16 adds 4,096. A CG
loop holds four 2,048-byte image vectors, in addition to the RHS, outer
iterate, residual, operator workspace and temporary tensors. The Linux
Python process reached 310,812 KiB RSS including both encodings and dense
diagnostics. This shared high-water mark cannot distinguish solver peaks.

Run with CPU solver and encoding libraries from the build environment,
one worker, on CPU 2 from 34846a47 with this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_refinement
python -m unittest bench.test_cg_refinement bench.test_toeplitz_guard
```
