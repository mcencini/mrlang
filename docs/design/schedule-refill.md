# Changing the inverse after the plan is made (#412, #605)

**All 456 CPU comparisons passed** for generated circulant inverses
planned before their weights were set. The largest relative image error
was 4.74e-7 or less. A negative control showed that even matching
schedule names cannot certify the addresses and strides used for weights.

## Retain the handles

The [probe](../../bench/schedule_refill.py) binds a Circulant preconditioner
for one unit coil and a Cartesian mask on 18×24, 17×23 and 8×12×16 grids.
The coupled case uses three coefficients and five frames with a complex
basis. Before planning, fill the inverse buffer with zeros, ones or a
pattern that is constant along the last axis alone. This is the solver's
private buffer written by `set`, a supported internal use of mutable
weights. No inference about mutating user-supplied tensors follows.

List every runnable CPU way, keep the resulting handles and warm the
ordinary call before the first update. Use the same input across four
updates. Change the gradient penalty ρ, then the scalar shift λ, then
restore both. The sequence of (ρ, λ) is (0, 0.2), (0.15, 0.2),
(0.15, 0.6), (0, 0.2). Verify that the inverse storage address, the
automatic launch object and the input values remain unchanged.

| Inverse | Named handles across fixtures | Named overwrite/add | Ordinary calls | Max relative error |
|---|---:|---:|---:|---:|
| Scalar | 30 | 240 | 36 | 4.74e-7 |
| Coupled | 18 | 144 | 36 | 3.66e-7 |

The [records](data/schedule-refill.jsonl) give maxima over the four updates
and, for each named way, both overwrite and addition to a nonzero output.
The reference answers for the two changed settings each differed from
the first by at least 66% in relative norm. The restored answer agreed
with the first.

## Independent calculation

Use centered, orthonormal complex128 PyTorch transforms. For a unit
coil the scalar symbol is the binary mask. For coupled coefficients
construct the matrix at each frequency directly from the basis and
sampling mask as B* diag(mask) B, where B maps coefficients to frames
and * denotes conjugate transpose. Add λ and the periodic gradient
symbol 4ρ Σ sin²(π f) on the diagonal. Follow the inverse's regularization
convention with a floor of 1e-4 times the largest unshifted diagonal.
Clamp the scalar denominator to the floor. For matrices add the floor
to the diagonal and use a dense solve. The test never reads the
implementation's spectrum or packed triangle to form its answer.

## Negative control

For scalar cases only, temporarily make the composed planner recognize
only the old `_refilled` flag while preparing handles. The inverse buffer
has the `_rewritten` flag. Restore the current condition before updating
or evaluating. This isolates one historical decision without reverting
the rest of #605. Every one of the 30 original scalar names also
appears in the negative runs. Each had maximum relative error above
0.84 under that control, including the partially constant buffers.
On 17×23 the names were identical in both runs. A route check alone
would miss the regression there.

## Reproduce

Linux, GCC 14.2, CPU PyTorch 2.16 and oneMKL, one worker. The focused
build used the x86-64-v4 CPU general passes from 34846a47
(any.cu and support.cu), with cached auxiliary libraries. Set
MRLANG_KERNELS to the CPU library directory.

```sh
export PYTHONPATH=.:src MRLANG_JIT=0 MRLANG_WISDOM=0 MRLANG_LINES_CPU=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m bench.schedule_refill
MRLANG_REFILL_CHECK=1 python -m unittest bench.test_schedule_refill
```
