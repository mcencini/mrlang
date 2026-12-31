# CPU precision recovery and derivatives (#254.16)

On Linux x86-64-v4 with the CPU wheel from the #977 source, no JIT,
one worker and explicit full reference storage, 77 checks passed.
Use the checkout containing the tests with the wheel installed in a
separate environment. Keep the checkout and kernel overrides off the
import path.

```bash
export CUDA_VISIBLE_DEVICES="" MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -I -m pytest -q -p no:cacheprovider --confcutdir src/tests src/tests/test_{precision_recovery,adaptive_cg,adaptive_grad,precision_cancellation,precision_policy,refined_dictionary,subspace_precision}.py
```

[Recovery checks](../../src/tests/test_precision_recovery.py) give the
single-precision correction solver a finite update in the wrong direction,
a multiplier that rounds to zero or one that overflows. These controlled
failures exercise the real acceptance and retry logic. Both narrow
attempts are discarded before a double correction. Poisoning the last
attempt too raises. For damping 1e-5 the conditioning decision bypasses
narrow execution entirely. Removing the CPU library exercises the other
bypass. Each pair of replays has identical decisions, correction records
and solution bits on this build. A separately assembled dense complex128
Fourier system checks the result, residual and image error bound.

[Cancellation tests](../../src/tests/test_precision_cancellation.py)
cover an actual BF16 collision between two coils at three data scales
and in a tangent direction. The policy tests include finite input range
checks and recovery from nonfinite output. The subspace checks include
INT8 accumulator limits. This distinguishes naturally occurring loss
of a signal from synthetic fault injection.

Three fresh fully sampled complex solves feed a refined dictionary prior.
Compare both the projection and its reverse derivative against a direct
unitary inverse FFT, analytic ridge solution and exhaustive normalized
complex128 inner products. Compare at 3e-6 relative and 2e-6 absolute
tolerance. Identical atoms have the same projector. A different pair of
orthogonal atoms changes label under a perturbation of 2⁻¹⁸ and the
projection jumps by more than one. The derivative is local to the
selected projector. No smooth sensitivity is asserted at a label switch.

## Curvature near convergence

Finite CG needs separate care even when the solution and gradient look
correct. In the two scalar divisions for step length and residual ratio,
a second backward pass can overflow intermediate reciprocal powers
while the ratio itself stays finite. Compute the ratios in FP64, then
restore the recurrence dtype. [Tests](../../src/tests/test_cg_steps.py)
compare Hessian products after fourteen iterations and at 1e-10 input
scale after two iterations, with and without checkpointing. They use a
double diagonal solve and an independent two-dimensional Krylov reference.
These source checks require the fix and are separate from the wheel run.
