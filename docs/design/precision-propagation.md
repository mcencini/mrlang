# CPU precision checks for fixed predictions

Use a coefficient budget to choose a plan. At validation, check its actual
prediction against a trusted output on the same input. Limits on prediction
and objective drift can be chosen independently.

```python
plan = mr.plan_precision(encoding, max_error=0.005)
policy = mr.PrecisionPolicy(max_output_error=0.1, max_objective_error=0.05)
y, report = policy.check(plan, x, target=data, reference=encoding(x))
```

The two limits are absolute and optional. Enforcing either requires an
explicit reference tensor. The second requires a target. If a candidate
exceeds either limit or produces a nonfinite prediction, the method returns
the supplied reference itself. Treat it as shared storage. Without a
reference a nonfinite product raises. Invalid shapes, unsupported actions,
tracked inputs and invalid limits are errors. Nothing changes the plan,
retries a different algorithm or relaxes a limit.

Use complex64 CPU inputs and a fixed product. Supported actions include

* Forward application of a planned linear product or its tuned CPU program.
* Forward, JVP, VJP and normal for a tiled voxelwise Mix.
* Explicit `action="jvp"`, `"vjp"` or `"normal"` for a fixed Jacobian,
  including its encoding. VJPs use the real inner product.

`report` records the execution conditions, coefficient choices and refusals,
the numerical envelope, any measured deviations, limits and reason for
fallback. A tuned plan preserves its schedule alternatives. Reported
workspace and retained bytes belong to the product. Evaluation of the
reference, diagnostic arrays and the report itself use additional memory.
This check is for calibration and validation. Repeated deployment can run
the selected plan directly.

## Coefficient propagation

For original and rounded products $A$ and $Q$, let $B$ be the plan's
numerical bound on $\|Q-A\|_2$. Each occurrence of a shared operand counts
in the [product recurrence](operator-precision.md). A Jacobian and its
adjoint have the same perturbation norm. A normal product uses its own
bound for $Q^*Q-A^*A$.

Set $d=B\|x\|_2$. In exact arithmetic a valid $B$ bounds the output
change by $d$. For $f(y)=\frac12\|y-b\|^2$ the change is at most
$d(\|r\|+d/2)$, with residual $r$ at either endpoint. This follows by
expanding the square and applying Cauchy–Schwarz. The report anchors the
residual at the supplied reference when present, otherwise the candidate.
Positive scalar products in the envelope use extended exponents and round
up before conversion to a Python float.

The inequality is mathematical. Factor norms, input and residual norms,
and the linearization are numerical. The envelope excludes execution
roundoff, stale plans, errors in the reference and model mismatch. The
implementation provides no end-to-end floating-point certificate. Measured
limits apply to this input relative to the supplied reference. The check
widens the products to complex128 and evaluates actual drift as
$\operatorname{Re}\langle y-y_0,y_0-b\rangle+\|y-y_0\|^2/2$ to avoid
subtracting two large losses.

## Acquisition noise

Pass `target=mr.uncertainty.Noisy(data, std, coils=psi)` for a sensitivity
scale. With the convention of #230, $n=D L z$, with one unit of variance
per real component of $z$, scaled by $D$ after the coil factor $L$.
The standard deviation of the first-order objective perturbation is
$\|L^H D r\|$. For two fixed predictions and the same perturbed data,
the quadratic noise term cancels in their objective difference. Its
standard deviation is $\|L^H D(y-y_0)\|$. The calculation uses the stored
scale and covariance factor in complex128, without sampling. It does not
track movement of the predictions with the acquisition. Noise never
relaxes an accuracy limit. No claim follows about parameter bias after
a nonlinear refit, switched dictionary labels or future inputs.

## Synthetic example

`src/tests/test_precision_policy.py` checks a complex three-coil encoding
of an 8 × 8 image, including a real diagonal before the coils and correlated
coil noise. With BF16 storage for both operands and a complex64 reference
from explicit products, the CPU check measured

| Quantity | Coefficient envelope | Measured |
|---|---:|---:|
| Output L2 change | 0.15224 | 0.02720 |
| Absolute objective change | 2.89844 | 0.04136 |

The linearized noise scale at the reference was 12.677. The drift standard
deviation under shared noise was 0.01930. A zero objective limit still
returned the reference. The same candidate was selected by a two-trial
tuned product under an 896-byte cap and gave the same measurements.
Tests also compare Look-Locker and multi-echo linearizations, staged INT8
products, overflow recovery and a cancellation case.
