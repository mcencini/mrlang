# Correcting a refused FP32 SENSE fallback (#254 M3)

The [twelve-shift sweep](cg-map-sweep.md) refused 18 of 144 systems
at the 0.1% image target even with FP32 available. On these development
cases, **one correction per refusal** recovered all 18. The maximum
observed relative error after correction in that group was 0.00262%.

## Retry rule

The [CPU experiment](../../bench/cg_map_correction.py) recomputes
$r=b-A^*Ax-\lambda x$ using the original FP32 SENSE operator and takes
norms in double precision. For positive shift $\lambda$, the existing
relative estimate is

$$
\frac{\|r\|}{\lambda\|x\|-\|r\|}.
$$

Require a positive denominator and estimate at most $t$. Equivalently,
for nonzero $x$ the residual allowance is
$R=\lambda\|x\|t/(1+t)$. If verification fails, solve
$(A^*A+\lambda I)d=r$ by native FP32 CG at relative residual tolerance
$\min(0.5,R/(2\|r\|))$. Add $d$ to $x$ and repeat the original check
with the updated norm. Half the allowance leaves headroom for changes
in the image norm and recursive residual error. Only a fresh check
can accept. Stop after two retries or invalid norms. Each solve allows
250 iterations. The estimate assumes exact arithmetic. Dense reference
errors audit the decisions independently.

## Matched work

[Raw rows](data/cg-map-correction.jsonl) cover the same 144 systems.
Measure all FP32 solves and compare the initial check and product
count exactly to the prior archive. Replay its predicted compact trial
first under an 8,192-byte map cap. That trial admitted 85 systems,
leaving 59 for FP32. Count each verified forward-adjoint pair as one
normal product. Products include failures.

| FP32 policy | Admitted of 59 | Products on 59 | Products on all 144 if always FP32 |
|---|---:|---:|---:|
| Initial CG at 2.5e-6 | 41 | 2,338 | 4,212 |
| Initial CG then checked correction | 59 | 2,435 | 4,309 |
| CG at 1e-7 from the start | 59 | 3,030 | 5,335 |

The corrections added 97 products across the 18 failures. Both
successful policies also passed all 144 dense audits when run alone.
Counting the compact trial adds 4,584 products and 144 screening
adjoints. Together with correction this yields 7,019 products versus
7,614 with tighter CG, at maximum measured image error 0.01885%
including compact results. Always using corrected FP32 takes fewer
products than either mixed policy. It requires the full map storage
for every system. The compact policy used it only on 59 systems.

This replay changes neither the compact admission criterion nor the
minimum map capacity needed to allow FP32. It reports solver work
without timing, setup or vector memory claims. Inputs are repeated
development fixtures. There is no production solver change.

Run with native CPU CG and encoding support from 5ba226b9 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_correction
python -m unittest bench.test_cg_map_correction bench.test_cg_map_sweep
```
