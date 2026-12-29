# Numerical scope of existing solver half storage

This is an audit of `runtime/common/halves.h`, not a proposal to quantize
new operations or change solver defaults. The half-storage choices already
described in [Solvers](solvers.md) have consequences for accuracy. A user must
remain able to choose the full-precision path (including the existing
`MRLANG_HALVES=0` control), and any future wider use of quantization must
remain explicit, inspectable and avoid silently changing the requested
algorithm. This audit is part of #173, separate from packed coil maps and
the retention policy for fixed-point backpropagation.

## Scalar codec

The deterministic `narrow`/ `widen` pair operates on binary32 components
of a complex number, in scaled units. Write `L = 2^-14` and `H = 65504`
for the smallest and largest normal binary16 magnitudes. For a finite
binary32 scaled input `y`, the code describes:

- Signed zero for `|y| < L`, **not** an IEEE nearest subnormal.
- The nearest binary16 normal for `L <= |y| <= H`, with exactly halfway
  cases rounded away from zero (not ties-to-even).
- The largest signed normal for `|y| > H`.

Widening any code that narrow can produce gives its exact binary32 value,
including both signs of zero. It is not a general IEEE binary16 decoder:
subnormal and exponent-31 encodings are not part of this stored format.
Nonfinite scaled inputs are outside this finite-input contract (the
current narrow bit clamp maps infinities and NaNs to signed maximal
normal codes).

Writing `q(y) = widen(narrow(y))`, the corresponding absolute scalar
error is less than `L` in the flushed range, at most
`2^-11 * |y|` in the normal range, and exactly `|y| - H` in the
saturation range.

## Adaptive block units

`Stored` keeps 256 complex entries per unit, with one binary32 unit
following the encoded entries for each run. Its scale is selected using
the maximum **component** magnitude, not complex magnitude or a norm.
The CPU and CUDA tape storage routines use that unit; alternating solver
passes can instead take a supplied unit through `Halved`. Adam's
stochastic rounding of the second moment is not covered here.

For all finite components `x` of a run let `B = max |x|`. Let `RN`
denote correctly rounded binary32 arithmetic, nearest with ties to
even, gradual underflow, no fast-math reassociation or flush-to-zero.
Away from extreme scales the run code computes:

    U = RN(B / H)
    P = RN(1 / U)
    y = RN(P * x)
    restored = RN(U * q(y))

The all-zero run has `U = P = 1` and preserves signed zeros. In a
conservative finite range `2^-110 <= B <= 2^120`, both scale and inverse
scale are normal and finite, and the final multiplication cannot
overflow. One quantize/dequantize operation then satisfies

    |restored - x| <= (2^-11 + 8 * 2^-24) * B

per component. This is an absolute error relative to a run maximum,
not a bound relative to each individual value; a small component can
disappear entirely. The corresponding complex absolute error is at
most sqrt(2) times the component bound. The chosen sufficient range
is not an assertion that all scales outside it fail.

For a derivation, let `u = 2^-24` (binary32 unit roundoff),
`h = 2^-150` (half its least subnormal) and `v = 2^-11`. Then:

1. `|UH - B| <= uB` and `|UP - 1| <= u`. Rounding `P*x`
   introduces at most `u|P*x| + h`; multiplying the error by `U`
   gives `|Uy - x| <= 3uB`, using `U <= (1+u)B/H`.
2. In the normal range, the scaled codec error satisfies
   `U|q(y)-y| <= v*U|y| <= v*(1+3u)B`. A flushed value contributes
   less than `UL <= (1+u)BL/H`; a saturated value contributes at
   most `4uB`, from the preceding bounds on `Uy` and `UH`.
   Both are below `v*(1+3u)B`.
3. Before decode rounding, the total error is at most
   `[3u + v*(1+3u)]B`. Decode rounding contributes at most
   `u|Uq(y)| + h`; with `h/B <= 2^-40`, this yields the
   conservative bound above.

This bound is not a promise of solver convergence, gradient accuracy,
or preservation of a fixed-point contraction over repeated storage
steps. A supplied `Halved` unit need not be the adaptive one; the scalar
codec bounds apply to its scaled input, but the run-maximum bound is
conditional on the adaptive unit selection. No GPU arithmetic or
device-specific FTZ behavior has been validated by this audit.

## Counterexamples outside that range

Current `unit_of` uses `U=1` for component-max float bit patterns
at or below `0x00ffffff` (immediately below `2^-125`), so the entire
run is flushed. Above this threshold it uses `RN(B/H)`, which can be
subnormal. A positive binary32 unit at or below `2^-128` has an
infinite binary32 reciprocal (the next representable unit already has
a finite reciprocal). In this branch, units at or below that threshold
occur while `B/H <= 2^-128 + 2^-150` under the assumed rounding rule.
Then scaling even an exact zero can produce NaN, which the current
narrow clamp encodes as a signed large finite value.

On Linux x86_64, GCC 14.2, actual CPU native block entry points produced
the following two counterexamples:

| Run component maximum | Unit | Decoded initially zero components | Decoded initially maximal components |
| --- | --- | --- | --- |
| `0x1p-120` | `0x1.002p-136` | both `-0x1.fffff8p-121` | `+/-0x1.fffff8p-121` |
| `0x1.fffffep127` (largest finite float) | `0x1.002004p112` | signed zero | `+/-Inf` |

The first run encodes both zero components as `0xfbff` on this
host; the sign of a NaN from infinity times zero need not be portable.
The second run overflows when decoding the rounded unit times the
maximal code. These are **known counterexamples**, not acceptable
numerical behavior or required bit patterns for a repaired implementation.
Even on finite inputs, a blanket guarantee of finite, zero-preserving
round trips is therefore not currently valid.

Follow-up before relying on wider quantization: specify finite and
nonfinite handling, pick a scale or exact fallback that prevents reciprocal
and decode overflow, preserve exact zeros, and validate both CPU and CUDA.
Precision-sensitive algorithms should retain their explicit full-precision
option; a repair must not silently change the algorithm or introduce
additional half-storage sites.

## Native, independent check

From the repository root, run:

    python compiler/test/test_solver_half_numerics.py

This compiles the actual header and the actual two CPU block-entry
function bodies using C++17, with OpenMP scheduling omitted for this
single-thread numerical test. No PyTorch, compiler build or GPU is
needed. The independent Python reference evaluates binary16 normal
magnitudes analytically and searches them for nearest-value rounding.
It compares every producible signed code, float32 neighbours of every
normal-to-normal midpoint, signed zero, range boundaries, deterministic
random finite inputs, and adjacent runs spanning different scales
(including zero and a partial run). It also checks the fixed-unit
`Halved` accessors with those same units. The standalone command prints
the extreme-scale diagnostics without demanding that future fixes
reproduce them. The accepted-range assertions are also collected by
pytest.
