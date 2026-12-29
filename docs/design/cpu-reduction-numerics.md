# Numerical contract of direct CPU solver scalar reductions

A numerical-assurance slice of #173 and an input to #254/#297's
precision and reproducibility contracts. This note does not change the
algorithm, precision or reduction order. It concerns one direct solver
pass, with no accumulation of an older scalar, on finite supplied
arrays. It does not bound the error of the solver's preceding vector
updates or of its answer.

## Actual evaluation path

- `runtime/common/complex.h::dot<S>` computes the real Euclidean
  pairing of complex numbers, i.e. re(x) re(y) + im(x) im(y); it is not
  the complex bilinear product. `square<S>` pairs a number with itself.
- `runtime/common/passes.h::Inner` and `Norm` add these values to
  the pass's one scalar. These are among the operations used by native
  iterative solvers. Their accumulator template type is selected by
  the backend.
- `runtime/cpu/solvers.cpp::entries` initializes each per-entry
  accumulator to zero, invokes the actual pass with array-precision
  `real` scalars, and reduces them with OpenMP SIMD. Its result is
  widened to double and added to the double partial total.
- `Cpu::run` divides the direct pass into fixed PART=8192-entry chunks,
  and reduces runs of at most EXACT=256 entries within each chunk.
  The final `double total` is an OpenMP floating reduction across
  threads. This describes the path with collecting disabled and add
  false. It is not the ordered tile merge in `runtime/cpu/sweep.h`
  or a solver's fused line kernels. The CUDA direct solver pass instead
  uses double per-thread accumulators and its own block reduction tree.
- `tools/build_modules.py` compiles the CPU solver with
  `-O3 -fopenmp -ffp-contract=fast -fno-math-errno`. The float and
  double variants come from the same source, distinguished by
  MRLANG_REAL. The backend links to the user's PyTorch OpenMP runtime,
  rather than vendoring a fixed one.

There are therefore two distinct kinds of rounding here: evaluation and
short-run summation in the array precision, and double accumulation of
the short-run totals. A double scalar return does not imply the
products and short sums used double precision.

## Forward absolute error under a normal-arithmetic contract

For n complex entries, use the *stored* real-quadrature values x and y.
Norm is the special case y=x. The exact real pairing and its absolute
mass are

    R = sum_i (x_re[i] y_re[i] + x_im[i] y_im[i])
    A = sum_i (|x_re[i] y_re[i]| + |x_im[i] y_im[i]|).

A is not the magnitude of the final result: cancellation may make R
small or zero. This statement concerns the arithmetic error relative
to the exact pairing of the supplied values, not the physical-model,
discretization or storage error in those values.

Let u_a be the unit roundoff of the array precision (2^-24 for
binary32, 2^-53 for binary64), u_d=2^-53, and define

    gamma(k,u) = (k*u)/(1-k*u), for k*u < 1
    m = min(n, 256)
    c = ceil(n/256)
    g_a = gamma(m+2, u_a)
    g_d = gamma(c, u_d).

For n>0, assuming round-to-nearest IEEE arithmetic, no overflow or
underflow affecting the relative-error model, and a reduction tree
with each term included exactly once,

    |computed_R - R| <= A * (g_a + (1+g_a)*g_d).

The reasoning is:

1. Each real product contributes one relative-error factor; the pair
   addition contributes at most one more. Initial addition to zero is
   exact for finite values. A fused multiply-add can use fewer rounded
   operations. The two products need not be of the same sign.
2. Within each run of at most m entries, the nonzero terms' addition
   tree is at most m-1 additions deep, whether SIMD combines lanes
   pairwise or in another order. Using m+2 rounded operations along
   each term's path is conservative. Zero-only branches do not add
   rounding error. Expanding the factors (1+delta), |delta|<=u_a,
   bounds their deviations from one by gamma(m+2,u_a). For run j,
   its error is therefore at most g_a times its absolute mass A_j.
3. Exactly c short runs occur in this direct path because 8192 is
   divisible by 256. Widening a finite binary32 partial to binary64
   is exact. Double merging of c such values has at most c-1
   nontrivial additions per term's path, regardless of how its
   partials are grouped into workers. Bound its error conservatively
   by g_d times the sum of magnitudes of the partial values, which
   is at most (1+g_a) * A. Addition of the old scalar is disabled.
4. Adding the two absolute error terms gives the envelope above;
   for n=0 the direct reduction starts and ends at zero.

At n>=256, g_a is about 1.54e-5 in binary32; in binary64 it is
about 2.86e-14. These are worst-case upper bounds, not measured error
or a recommendation to loosen a numerical test. No useful uniform
relative-error bound follows when R is nearly zero. For positive
squared norms, A=R in exact arithmetic and the same envelope gives
a relative bound for R>0.

The hypotheses are essential. For example, on the current direct
float backend `Norm([2^-80 + 0i])` evaluates to zero, even though
its exact value is 2^-160 (representable in double). Similarly the
float norm of 2^64 overflows to infinity although the exact squared
norm is finite in binary64. These are arithmetic range exclusions
rather than failures of the conditional bound. The isolated host
reproducer confirms both cases. A general user-selected precision
contract may need explicit range checks, wider/scaled accumulation
or diagnosed fallback; this note introduces none of these.

## Reproducibility is a separate property

The source formerly claimed the result did not depend on thread count
because its parts were fixed. But the OpenMP reduction combines
thread-local double totals, and the final additions can group the
short runs differently with the worker count. Ordinary floating-point
addition is not associative.

A concrete vector exercises the real direct-path loop and
`Inner` as follows:

- n=4*8192 complex entries, imaginary parts zero.
- All entries in x and y are zero except at the beginning of parts
  0, 2 and 3. Set y=1 at those positions and x to
  2^60, -2^60 and 1, respectively.
- The exact pairing is 1. In binary64, however, adding 1 to 2^60 or
  -2^60 alone rounds back to the large number.

On a host with G++ 14.2.0 and libgomp, the actual extracted direct
loop returns the following for both its float and double variants:

| OpenMP worker count | Result |
| --- | --- |
| 1 | 1 |
| 2 | 0 |
| 4 | 0 or 1 (both observed; reduction combine order is not guaranteed) |

Two workers have totals around +2^60 and -2^60, respectively,
having lost the 1 in the second worker. One worker adds the cancelling
large terms before adding the 1. The error remains within the
conditional absolute envelope, which illustrates why even a correct
error bound is not a claim of bitwise reproducibility.

The broad claim in the CPU source comment is corrected here without
altering the arithmetic. The README and solver API do not appear
to make that specific promise; other design notes describe distinct
paths or particular experiments (e.g. independent generated-kernel
tiles or gradient-design ties) and should not be read as establishing
this direct solver path's reproducibility. No conclusion is drawn here
about the ordered tile merge, CUDA or an entire solver.

Under #297, a deterministic numerical mode should say what is fixed
(e.g. reduction tree, instruction set/precision, backend and version)
and what equality is warranted. A fixed sequence of double additions
can remove worker-dependent grouping of identical partials, but will not
by itself make different SIMD instruction sets or CPU and GPU bitwise
identical. A user requesting reproducibility should not unknowingly
receive a weaker contract; nor should every default calculation pay
for a stronger contract without evidence.

## Executable check and remaining work

`compiler/test/test_cpu_reduction_numerics.py` compiles the actual
`entries` helper and direct reduction body from the CPU source,
with the genuine `Inner` and `Norm` headers. The test wrapper only
copies input components into correctly aligned C++ arrays, sets
add=false and bypasses the rest of the solver. It uses G++ in C++17 mode,
OpenMP, O3 and FP contraction as in the actual module, but links
to local libgomp rather than PyTorch and does not claim distributed
wheel, CPU instruction-level, or CUDA correspondence.

An independent Python arbitrary-precision dyadic reference computes
the exact value and absolute mass and evaluates the envelope with
rational arithmetic. The test covers lengths around the 256 and 8192
boundaries, multiple threads and fresh random arrays with moderate
magnitudes, plus the cancellation reproducer. It prints the thread
results rather than freezing thread-dependent output as a requirement
of a future reproducible implementation.

Run from repository root on Linux with G++ and OpenMP:

    MRLANG_REDUCTION_SEED=20261229 python compiler/test/test_cpu_reduction_numerics.py -v

This is a conditional mathematical derivation and tested
correspondence for the selected scalar reductions, not a Lean theorem,
a validation of all solver scalars, an A40 result or a solver-level
rounding bound. Next obligations include range/error guards, the ordered
sweep and fused reduction variants, CUDA accumulation trees, actual
production compiler instruction levels, and how the reduction errors
propagate into the residual and step-size/stopping policy of a
particular user-selected solver. Keep those claims and their hardware
and numerical evidence separate.
