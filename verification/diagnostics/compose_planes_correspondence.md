# Native plane-group guard correspondence (host-only, #173)

Source pin: `ac82db120bb8574f35057ee26d33e9d5f6a5aeda` (merge #372),
`runtime/common/compose.h` blob `09e6836241a5165c5541f69414bf24869e8c0d5a`.
The header fetched from `main` after testing had the same blob. The diagnostic
includes the actual, unchanged header. Related CUDA source read for scope:
`runtime/cuda/lines/plane.cuh` blob `4e804ebc98cee9da522b107ce7f6885134228a91`.

## What the executable checks

`check_compose_planes.cpp` constructs valid `Factor` chains, invokes native
`compose::plan` and then `compose::planes`, and checks the resulting affine
partition without calling either `detail::places_of` or `detail::even` in the
oracle. Tests cover a restricted but nontrivial family: full 4 x 4 uncentered
planes, 1–5 coils, 1–7 independent items, complex maps for input/output (not
necessarily conjugates of the same map), complex weights in k-space, and
independent coil/item broadcasting. All coefficients are integral complex
values represented exactly in float storage. It checks the natural coil-major
planner order and a test-only item-major permutation preserving per-image coil
order. The permutation and subsequent negative/split fixtures are diagnostic
only; no production planner output is modified.

For every admitted batch, the oracle reconstructs image indices and weight
addresses from its first item/coil steps and checks them against each actual
part. It checks complete, nonoverlapping coverage, shared source and destination
per coil set, and first-coil overwrite followed by additions. For the valid
Factor chains, each item's full real/imag basis is evaluated through the
reconstructed descriptors and compared against a separate direct 2D DFT / mask /
2D inverse DFT / coil-reduction reference from the original Factor data. Both
are integer Gaussian arithmetic with a common implicit denominator of 16
(the actual planner's scale factors 1/2, 1/4, 1/2 are also checked). There is no
floating tolerance or FFT implementation in the comparison. A synthetic
piecewise-affine item-address change must split into two valid batches, each
with its own affine steps. Ten guard-negative fixtures exercise differing
source/destination images, overwrite/add order, nonaffine coefficient pointers,
structural differences, weights varying along rows between transforms,
multiple coefficients and partial k-space. Four exact source guard mutants,
made only in throwaway header copies, each fail the matching negative fixture:
source-image equality, overwrite/add order, affine address equality, and
row-invariance. No mutant is included in this branch.

## Reproduction

From the repository root, with the pinned actual header:

```sh
C=verification/diagnostics/check_compose_planes.cpp
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime "$C" -o /tmp/check_planes
/tmp/check_planes 173 128
/tmp/check_planes 20261229 128
c++ -std=c++17 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all \
    -Wall -Wextra -Werror -I runtime "$C" -o /tmp/check_planes_ubsan
/tmp/check_planes_ubsan 1945 128
/tmp/check_planes_ubsan 372 128
```

All four passed with GCC 14.2.0. Two final runs under UBSan. Counts:

| Seed | Descriptor cases | Actual/synthetic-order parts | Batches (incl. split) | Exact basis actions | Quadrature comparisons | Affine comparisons | Rejected negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 173 | 256 | 3276 | 258 | 33280 | 1064960 | 29646 | 10 |
| 20261229 | 256 | 3310 | 258 | 35264 | 1128448 | 29952 | 10 |
| 1945 | 256 | 2728 | 258 | 31616 | 1011712 | 24714 | 10 |
| 372 | 256 | 3092 | 258 | 33024 | 1056768 | 27990 | 10 |
| Total | 1024 | 12406 | 1032 | 133184 | 4261888 | 112302 | 40 |

## Remaining obligations

This is executable finite correspondence evidence, not a proof over all
Factor chains. It does **not** justify the actual CUDA launch or physical-cache
strategy. In particular it excludes centering, pad/crop, mixed/packed/blended
matrices, tables, real/BF16 weights, general `groups`, CUDA `Many::at` lowering,
last-store fusion, scratch/occupancy/cooperative launch and actual numerical
rounding. The existing packaged tests (e.g. `_planes` in
`src/tests/test_composed.py`) are complementary; neither those nor the physical
A40 were run. No production/source, tolerance, CI/workflow, numerical policy,
Lean, or user algorithm selection is changed. No broad #173 proof obligation
is marked complete solely by this diagnostic.
