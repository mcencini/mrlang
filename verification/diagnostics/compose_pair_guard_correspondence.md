# Dual-ramp planner / #173 source correspondence (#398)

**Target is the exact unmerged PR #398 head** `dc227c25f448e26f4ba50be80f764520d473941b`, not the main branch on which this verification-only checkpoint is based. Do not integrate the diagnostic against older planner headers; it depends on `Factor::CHANGES`, `Factor::GATHERS` and the paired `Phase` fields. Re-check the actual target blob after #398 changes/merges.

Source provenance (Git blob IDs obtained independently from the PR head and verified locally for the compiled header):

| Source | Blob |
|---|---|
| `runtime/common/compose.h` (compiled unchanged) | `22d4307187627e5261314e6e8ff35d827005a37d` |
| `runtime/cuda/lines/any.cu` (source reviewed) | `b00471ed745bacd14cdcc51e7cf251d2dec7861b` |
| `runtime/cuda/lines/any.cuh` (source reviewed) | `d4d646cd06a030f2ace34020b817ae00e15321f6` |
| `runtime/cuda/lines/pair.cuh` (source reviewed) | `43ade33d2379a8e4ea3f0834d999468dd38daa0a` |
| `src/mrlang/_composed.py` (record/between reviewed) | `7bc9938e83b1b6c7ada26fa7b3484d326ac3ae0d` |
| `src/mrlang/_rigid.py` (planned call and missing groups reviewed) | `ecf0ba8a3ab82500ba120386ace71a2900ac1145` |
| `src/tests/test_composed.py` (existing coverage reviewed, not run here) | `da583158ac2516530e76460e3f9e392d0e0b6e71` |

## Reproduce

From a checkout of the exact target head, copy in `check_compose_pair_guards.cpp` from this verification checkpoint. No generated MLIR, CUDA, PyTorch, paid CI or GPU needed. The test compiles the original header directly.

```sh
c++ -std=c++17 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -I runtime verification/diagnostics/check_compose_pair_guards.cpp -o /tmp/pair_guards
/tmp/pair_guards
```

Local G++ 14.2: **PASS** (exit 0; UBSan silent), `accepted=360 refused=528 paired-descriptors=720 logical-address-checks=5580 mathematical-derivatives=75`.

## Correspondence and limits

- Actual `compose::plan` accepts adjacent forward–dual ramp–inverse transforms along each nontrivial axis of six volume shapes, including singleton *other* axes. Check both kinds, both values of `Limits::phases`, repeated identical axes (must not lose a pair), multiple passes, and one-/three-/five-row basis groups. Assert whole grid, correct frequency direction, exact pair cardinalities and endpoint indices/strides, phase `row`, `other`, `gathers`, `axis`, origin, sign and scale. Row IDs are deliberately synthetic, including nonadjacent IDs to detect misplaced fields; Python's _DualRamp typically uses adjacent rows for changes.
- The standalone planner rejects reversed/same-direction transforms, missing surrounding transform, wrong non-singleton axis, adjoint dual ramps, mismatched centering and an additional intervening ordinary weight, without returning partial executable parts. The unmerged header enforces adjacency and `turns_back` around lines 1084–1094 and 1190–1199; `placed` around lines 1443–1456 enforces ROUND/same-axis/no ordinary middle even with `limits.phases`.
- Check work volume routing against independent expected indices, including surrounding basis matrix group boundaries and sentinel identifiers for separated and absent whole input/output groups. A single standalone pair has no intermediate array; a multi-pass or basis-attached pair has one intermediate array of exactly two volumes. This checks **logical indices**, not actual addresses, pointer subtraction, missing-pointer runtime behavior, CUDA shared memory or launch legality.
- The mathematical check evaluates a dual-ramp derivative from the actual planner descriptor on a small direct unnormalized DFT and compares against centered finite differences of an independently implemented moving operator. For GATHERS compare all three components to finite differences of a real inner product with one moved operand fixed. This is a finite-dimensional oracle reference only: it does **not** call either `paired` or `pair_mid`, and does not prove equivalence of the native fused kernels, floating point behavior or precision across devices.
- The actual optional-pointer contract begins in `Composed.between` and the `mrlang_lines_any_images` entry (any.cu lines 2991–3000), outside the standalone planner. `Any::holds` requires exactly one part and exactly one intermediate array with matching image count (lines 1511–1515). `Any::sides` picks actual pointers with `Place.image` and `Place.step` (lines 1540–1585). `Any::run` rejects missing first input/second output of a pair and missing phase rows (lines 1907–1936); both actual host and card pair loops zero the missing second input and omit the first output when not requested (any.cu lines 1353–1418; pair.cuh lines 314–366). A missing whole group next to a basis is handled through the separate MATRIX pass, before joining the pair. These are source-review observations, not execution evidence. PR #398's existing `test_a_volume_or_two_through_shears` compares stepped and general passes in random shapes with optional endpoints, basis and phase (tests/test_composed.py lines 992–1037). Do not count those tests as run by this checkpoint.
- One **unreproduced portability concern** for follow-up: `Any::sides` computes `next - one` (line 1573) where the independent image pointers can belong to distinct allocations, stores the difference as `size_t`, and the CPU `pair_trip` forms pointers with that distance (lines 1305–1306). ISO C++ pointer subtraction/arithmetic across unrelated allocations is not portable. The user's image lists may also be in descending address order. Exercise separately allocated and reversed-address operands on native CPU and A40; consider resolving each actual pointer directly rather than relying on cross-allocation pointer arithmetic. This is a code-review concern, not a confirmed numerical failure; this diagnostic uses symbolic identifiers and cannot exercise that behavior.

No production modifications, theorem-completion claim, actual paired kernel validation, or A40/spend. No broad #173 acceptance checkbox is justified by this diagnostic alone. Exact head/native validation and optional-pointer execution remain with the implementation owner before merging.
