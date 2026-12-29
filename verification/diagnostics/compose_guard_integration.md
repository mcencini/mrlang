# Compose guard diagnostics: combined current-main checkpoint (#173)

This verification-only integration combines the five files from the
windows/cancellation batch `f340046017032d9613bcf945fd86bda4f8418679`
and the two files from the plane grouping checkpoint
`67282456e6c0a4d4d873349bf94c269bf4f66bd8`.
The seven source/doc blobs are preserved byte-for-byte; the historical
results remain in those notes, not silently replaced or aggregated.

Current parent main: `3c05a92bd54ed3bb33ff3f30eccb3216c5f9faf8`.
The full comparison with `ac82db120bb8574f35057ee26d33e9d5f6a5aeda`
(old checkpoint parent) changes only the uncertainty module, its test,
and verification/design files. The actual
`runtime/common/compose.h` header still has Git blob
`09e6836241a5165c5541f69414bf24869e8c0d5a`.
The related existing `Passes.lean`, `ProductRules.lean` and
`runtime/cuda/lines/plane.cuh` source blobs are unchanged as well.

All seven added source/doc files and the current header were separately
fetched and checked against their Git blob hashes. Recompiled all three
actual-header developer diagnostics with G++ 14.2.0 on host.
No implementation or tolerance changes. Each diagnostic was run with
one original seed (reproducing the old exact counts) plus one new seed;
all six runs had UBSan enabled and passed.

## Reproduction on a current source checkout

```sh
for i in windows cancel planes; do
  c++ -std=c++17 -O1 -g -fsanitize=undefined \
      -fno-sanitize-recover=all -Wall -Wextra -Werror -I runtime \
      verification/diagnostics/check_compose_$i.cpp -o /tmp/check_${i}_ubsan
done
/tmp/check_windows_ubsan 921744889 5000
/tmp/check_windows_ubsan 365372 5000
/tmp/check_cancel_ubsan 921745003 2000
/tmp/check_cancel_ubsan 365373 2000
/tmp/check_planes_ubsan 1945 128
/tmp/check_planes_ubsan 365374 128
```

| Windows seed | Admitted | Empty-refused | Partial-roll-refused | Windows | Memberships |
| --- | ---: | ---: | ---: | ---: | ---: |
| 921744889 | 3903 | 466 | 638 | 23129 | 629701 |
| 365372 | 3928 | 416 | 663 | 23289 | 626457 |

10,014 chains, 46,418 windows, 1,256,158 graph memberships checked. No
live dependency omitted; 14,902 safe extra positions in 1,510
conservatively enlarged roll-chain windows remain, not a minimality
certificate.

| Cancellation seed | Canceled | Retained | LINE tokens removed | Exact basis actions | Quadrature comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| 921745003 | 1043 | 975 | 2088 | 128048 | 8559872 |
| 365373 | 1003 | 1015 | 2008 | 129328 | 8828160 |

4,036 valid chains, 257,376 real/imag basis actions, 17,388,032 exact
quadrature comparisons matched. Each run also checked eight fixed
wrong-cancel witnesses.

| Plane seed | Descriptor cases | Parts | Batches | Exact bases | Quadrature comparisons | Affine comparisons | Rejected negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1945 | 256 | 2728 | 258 | 31616 | 1011712 | 24714 | 10 |
| 365374 | 256 | 2878 | 258 | 29568 | 946176 | 26064 | 10 |

512 descriptor cases, 5,606 parts, 516 batches, 61,184 exact basis
actions, 1,957,888 quadrature comparisons and 50,778 affine comparisons
matched. Twenty fixed guard-negative checks passed.

## Scope

All three diagnostics are finite source-correspondence tests, not proofs
of arbitrary compositions or generated kernels. Existing guard-mutation
checks are documented in the historical notes; the altered headers were
not recompiled for this integration. The plane check covers restricted
full uncentered 4 x 4 weighted complex planes, not general grouping,
CUDA lowering, numerical kernel rounding, last-store fusion, or actual
device execution. There is no full packaged MRLang run, new theorem,
Lean rerun, formal certificate checker, A40 use, production/workflow,
user algorithm/precision, or memory policy change. No broad #173
acceptance gate is closed by this checkpoint.
