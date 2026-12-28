# Numerical contract of the packed coil-map codec

This is a numerical-assurance slice of #173, also relevant to #254 and
the user-control/integration tracker #297. It describes the existing
32-bit shared-exponent map format, not a new quantization method. The
test does not change planning, kernel arithmetic or storage defaults.

## Where the approximation enters

- `src/mrlang/_linop.py::Multiply` documents the current automatic
  rounding exception for maps stored as given, and the explicit
  `storage=torch.complex64` lock. The 32-bit shared-exponent format is
  **not** the bfloat16-pair format explicitly requested through
  `storage=torch.bfloat16`.
- `src/mrlang/_layout.py::rounded` and `_with_rounded_maps` select a CUDA
  normal operator with an eligible prior, a suitable five-factor
  columned product and complex full maps for which the explicit storage
  lock is not set. A recording solve does not ask for this path.
- `compiler/lib/Dialect/MRI/EmitLines.cpp::emitColumns` emits the
  rounded template argument and the corresponding `PackedMaps` form.
- `runtime/cuda/lines/columns.cuh::columned` actually uses
  `PackedMaps` and `Packing` only if the rounded template, full maps,
  the no-matrix case and the many-planes path are all selected.
  `columned_ahead` turns maps to its local representation and loads
  them via `PackedMaps::operator()`. Other layouts may use the original
  full maps. Admission of a rounded operator therefore does not imply
  that an actual execution packed its maps.
- `src/tests/test_columns_on_host.py` already tests the planner's
  rounding choice and its explicit storage and gradient exclusions.

No existing setting is changed here. These choices must be revisited
under #254/#297's requirement that lossy transformations require
permission: the existing implicit default is an exception, not evidence
that the future user-control requirement is already implemented.

## Finite scalar contract

For one complex map entry `a = x + i y`, let
`M = max(abs(x), abs(y))`. The inputs are binary32 values.
The exact mathematical interpretation of the codec in
`columns.cuh::packed/unpacked` is as follows.

For nonzero finite `M`, let `e` be the biased binary32 exponent of
`M` (normal floating-point values only in the admitted range).
The algorithm keeps the exponent when

    24 <= e <= 250, equivalently 2^-103 <= M < 2^124.

Set `h = 2^(e-127-10)`. In this domain,

    1024 <= M/h < 2048.

The two signed 12-bit integers are independently

    q_x = min(2047, round_to_nearest_even(x/h))
    q_y = min(2047, round_to_nearest_even(y/h))

and the decoded components are `h*q_x, h*q_y`. Negative values can use
-2048, whereas positive ones saturate at 2047. The bit representation
is the exponent in the high byte, followed by the two signed integers,
with the real part before the imaginary part.

The following pointwise **absolute** bound holds in the admitted
domain, assuming IEEE binary32 scaling, nearest-even conversion,
the intended signed 12-bit decoding and exact power-of-two expansion:

    max(abs(decoded_x-x), abs(decoded_y-y)) <= M/2048.

Indeed, where there is no saturation, nearest rounding costs at most
`h/2 <= M/2048`. Where positive rounding would give 2048, write the
positive input in units of h as `t`, so `2047.5 <= t < 2048`. Its
error is `h*(t-2047) <= h*t/2048 <= M/2048`. This applies to either
component. The negative -2048 integer has no corresponding saturation.
All nonzero decoded components in this admitted domain are normal
binary32 values, and the power-of-two expansion of each signed 12-bit
integer is exact. Scaling a tiny minor component into the subnormal
range cannot alter its nearest integer from zero.

This is not a relative bound for the smaller component. It may become
zero. Both zeros decode as zero; the sign of a negative zero is not
preserved. The bound also does not apply to a nonfinite input.

### Range exclusion is not ordinary rounding

The implementation returns a zero word when `e < 24` or `e > 250`.
For example, the finite entries `(2^-104, 0)` and `(2^124, 0)` both
decode to zero. Their error relative to the larger component is
one, not 1/2048. The range is broad enough for conventional map
magnitudes, but a general arbitrary-user-map guarantee cannot silently
assume those magnitudes. A single NaN component with a finite partner
is not explicitly rejected before the float-to-integer operation;
nonfinite inputs are outside this contract.

To make this a user-selectable error-controlled storage policy,
handle out-of-domain entries with an exact-storage fallback or a
stated absolute-error allowance and diagnose inadmissible inputs.
Do not declare the global 1/2048 bound without such a guard, or
treat the observed zeroing as agreement with an exact-storage request.

## Consequence for an exact normal operator

For a fixed full-map stack let C denote multiplication by the coil
maps, and let Q represent the linear transform/weight/adjoint middle.
Let D be the exact multiplication by the decoded maps and E = D-C.
Assuming the above domain for all finite nonzero entries, every entry
has modulus error at most

    alpha * abs(a), alpha = sqrt(2)/2048.

The Euclidean operator norm of the coil-map multiplication is the
maximum across image positions of the Euclidean norm of the vector of
coil-map values there. Thus, `||E||_2 <= alpha * ||C||_2`. For the
unrounded and rounded **exact** normal operators,

    D^H Q D - C^H Q C = E^H Q C + C^H Q E + E^H Q E
    ||D^H Q D - C^H Q C||_2
        <= ||Q||_2 ||C||_2^2 (2*alpha + alpha^2).

For a unitary Fourier transform with a diagonal weight, `||Q||_2`
is the maximum absolute weight; otherwise use the actual justified
middle-operator norm. This is a conservative absolute operator bound
on storage perturbation, and does not include floating-point evaluation
of the product, library transforms, changed solver iterations or
gradient computation. It gives no relative accuracy guarantee for
nearly null outputs, no reconstruction-level error guarantee, and
no evidence of speed or memory use.

With exact inputs to an admitted packing call, a numerically useful
future analysis separates storage error from the additional error of
computing the resulting exact operator in single precision. A
user-supplied bound/precision and any approximate solver derivative
must remain separate, independently enforced contracts.

## Executable correspondence

`compiler/test/test_packed_map_numerics.py` compiles the actual two small
device-function definitions from `columns.cuh` using host equivalents
of their CUDA intrinsics, including the round-to-nearest conversion used
by the existing card-on-host helper. It checks the bit interpretation
against independent dyadic arithmetic and the pointwise bound, and
records the excluded-range behavior rather than claiming that a desired
fallback already exists. Every exponent in the admitted interval is
sampled at binade boundaries, rounding ties, their adjacent values,
saturation boundaries and sign/component combinations; additional
binary32 pairs are sampled from fresh seeds. Run from repository root:

    MRLANG_PACKED_MAPS_SEED=20261229 python compiler/test/test_packed_map_numerics.py -v

A C++20 compiler and Python's standard library suffice. This isolated
host check is not a Lean proof or a GPU compiler/call-chain
verification. The dyadic bound above is a mathematical argument; the
program is a tested correspondence at the scalar codec boundary.
Remaining work includes validating the full generated selected path
on the A40, checking eligibility/finite-value and user-permission
guards, and bounding its actual accumulation and FFT implementation
error separately. Existing product/solver tests and measured
thresholds must not be loosened on the strength of the codec bound.
