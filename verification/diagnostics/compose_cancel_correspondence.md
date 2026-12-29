# Exact transform-cancellation guard correspondence (#173)

This is bounded, developer-side evidence on actual native transform
cancellation. It makes no production source, compiler, kernel, workflow,
solver, algorithm or accuracy-policy change. It complements (not duplicates)
the `test_transforms_with_nothing_between_that_differs` numerical product
tests and the separately exercised native axis queries of #304.

Pin tested: main `0f4800bfb62f0c771e759e9d8ece89c0a155f19e`,
`runtime/common/compose.h` blob
`c742034904e00495f43ae9387de2cf826ae154ea`.
The corresponding abstract proof premises are documented in
`verification/MriVerification/ProductRules.lean`
(blob `dafdf439a00d313dfbf31edd4f53e4c5fc1fb8d6`):

- `cancel_inverses` assumes the left inverse is actually an inverse.
- `alike_along_axes` assumes unitary transforms and commutation/intertwining
  with every intervening operator on the axes to be canceled.
- `complex_number_does_not_move` reminds us not to treat an arbitrary
  real-linear operator as complex-linear.

For a possibly rectangular intervening operator B, if input and output
Fourier steps of that axis are H_in and H_out, and
H_out B = B H_in, then H_out^H B H_in = B. This is the relevant
mathematical condition even if B changes the number of images or the
orthogonal spatial extents. A merely equal shape or a shared transform
name does not establish that condition.

## Independent finite correspondence

The C++ test constructs valid source `Factor` descriptions from a logical
operator sequence and runs **actual** `compose::detail::Maker::read` twice on
that sequence. Cancellation is disabled in one run to record the original
token stream and enabled in the other, exercising
`Maker::cancelled` / `Token::even` themselves. The test compares actual
surviving tokens to their original source operators in sequence (only LINE
tokens may be removed; the all-LINE identity special case is separate). It
checks surviving tested descriptor fields and logical domains.

The independent denotation uses exact Gaussian dyadics, including
the centered convention
`exp(-2 pi i (q-floor(n/2))(v-floor(n/2))/n)/sqrt(n)`.
For Fourier lengths 1 and 4, every basis action is representable by
Gaussian integers with a common implicit dyadic denominator. Input basis
entries use integer 2^16, so all divisions by two in these bounded tests
must be exact; the program aborts on a remainder. Complex weights and
rectangular matrices have small integer-valued entries; the reference
reads them according to their logical dimensions, not native strides or
the matcher. The source and actual-retained sequences must agree on every
real and imaginary basis vector. This is a complete linear-map denotation
comparison for each finite fixture, including the real-linear projection
case, with no numerical tolerance.

The included families exercise:

- Forward/adjoint cancellation in either order; both centered and
  uncentered transforms; singleton axis; orthogonal transforms; nested
  Fourier inverse pairs and the identity-token special case.
- Complex diagonal weights, and rectangular matrices across image
  coefficients, both declared spatially invariant or varying along the
  canceled axis; normal and adjoint matrix application.
- Roll of a leading image, orthogonal axis, or same spatial axis.
- Partial real projection (noncommuting), equal-direction transforms
  (not inverse), mismatched centering, and cropping/padding through the
  canceled or orthogonal extent, including both center and corner.
- Eight fixed negative source cases for which intentionally dropping
  the outer transforms has an explicit exact counterexample. A negative
  fixture is not deemed sufficient just because the matcher refused it.

## Reproduction and checked result

The local header's Git blob SHA was verified against the pinned source.
From repository root, no MLIR or installed MRLang is required:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime \
  verification/diagnostics/check_compose_cancel.cpp -o /tmp/check_cancel
/tmp/check_cancel
c++ -std=c++17 -O1 -g -Wall -Wextra -Werror \
  -fsanitize=undefined -fno-sanitize-recover=all -I runtime \
  verification/diagnostics/check_compose_cancel.cpp -o /tmp/check_cancel_ubsan
/tmp/check_cancel_ubsan 921745003 2000
/tmp/check_cancel_ubsan 6429461 2000
```

All three runs completed with G++ 14.2.0; the latter two used UBSan.
Each seed also runs 18 fixed cases.

| seed | canceled | retained | LINEs removed | real/imag basis actions | quadrature comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72239224 | 615 | 603 | 1,232 | 77,072 | 5,268,480 |
| 921745003 | 1,043 | 975 | 2,088 | 128,048 | 8,559,872 |
| 6429461 | 1,027 | 991 | 2,056 | 129,008 | 8,684,800 |
| total | 2,685 | 2,569 | 5,376 | 334,128 | 22,513,152 |

All 5,254 chains passed exact denotation comparison. Six isolated alternative
header copies with one actual guard removed each were separately compiled:
removing the Real projection barrier, varying-stride barrier, roll barrier,
changed-extent check, opposite-direction check, or equal-centering check
caused the exact comparison (not just the expected count check) to fail in
a fixed fixture. No altered header or binary is included here.

## Remaining scope

This checks a bounded, single-image-axis subset of actual host planning.
It is not a universal proof that every `Factor` descriptor emitted by
the frontend has that denotation, that all token kinds or dimensions
are correct, or that a native runtime executes the tokens correctly.
The test does not cover sampling tables, matrix sparsity/kept-run tables,
arbitrary leading dimensions, noninteger/BF16 weights, non-1/4 FFT lengths,
factored or multi-axis Fourier products, nested terms, scale folding,
GPU, scratch/address/alias/concurrency obligations, floating-point order
or accuracy, or actual library FFT centering and normalization.
It does not execute generated kernels, assert A40 results, or prove
that a chosen optimized plan is optimal. The existing actual numerical
and generated-loop correspondence tests remain required.

The new evidence is useful for #173's source-linked guard obligations,
but does not by itself close the MLIR rewrite certificate or whole-program
correctness milestones. It does not change any user-visible approximation
or algorithm policy.
