# MRLang completion checklist

[CPU results and reproduction commands](cpu-integration.md) cover the first
integration examples. This is the work still owed for the seven parent
issues at the review after #902. The baseline has **65 original parent
requirements**. Each numbered item maps to one initially open GitHub item
in its issue, in the order those items appeared at review. For example,
`254.10` is the tenth open item on #254. Phase 2 contains the requirements
whose deliverable is an evaluation. The numbers stay fixed when boxes
close. Links in the headings lead to the original scope and the evidence
already available.

Tick a numbered box only when the whole requirement has merged evidence
or an explicitly agreed scope decision. Link the PR, reproduction command
or decision beside it. Check partial steps under it without advancing the
parent. For a conditional method, a documented negative result can end the
investigation. Keep a required capability open if it still lacks evidence.
When scope changes, record the issue link and reason and append new IDs.
Do not reset the baseline each round or combine proof counts, experiments
and closures into a percentage.

| Parent | Phase 1 IDs | Phase 2 IDs | Open at baseline |
|---|---|---|---:|
| #294 Derivatives | 01–03 | 04 | 4 |
| #254 Precision | 01–09, 11–12, 14–15, 17–19 | 10, 13, 16, 20 | 20 |
| #259 Solver selection | 01–09 | 10 | 10 |
| #290 Numerical methods | 01–02, 04–10 | 03, 11 | 11 |
| #287 Stencils | 01–07 | 08 | 8 |
| #173 Verification | 01–03 | 04–05 | 5 |
| #412 Scheduling | 01–06 | 07 | 7 |
| **Total** | **53** | **12** | **65** |

## Completion mandate and CPU/GPU handoff (1 January 2027)

Matteo's current assignment: Claude is unavailable until Monday morning
(4 January, Rome). Codex owns the active development lane in the interim.
The broader [#151 roadmap](https://github.com/mcencini/mrlang/issues/151)
defines the architectural scope; this section is the shared execution and
handoff ledger, not a second acceptance baseline. It supersedes earlier
ownership instructions for the duration of this assignment.

**Status at handoff:** 53/53 phase 1 CPU scopes, 12/12 phase 2 CPU scopes,
and 7/7 CPU reviews have evidence on their stated domains. Full original
requirements remain 42/53 implementation and 8/12 evaluation (50/65);
15 are open. This does not certify arbitrary programs or all CUDA paths.
Do not reset, broaden or tick the original IDs merely because the host
scope is complete.

### One continuous completion plan — Codex

- [x] Inventory current #151 architecture, linked outstanding issues, open
  PRs and the component gaps below; maintain one dependency-ordered TODO
  list here or in a linked versioned ledger. Assign each action an owner,
  evidence and blocker, update it as work lands, and execute until exhausted.
- [x] Complete CPU-verifiable #151 architecture: general composable passes
  and generated alternatives to handwritten kernels, native application of
  layout and execution-order decisions, native iteration/slab execution
  (reuse existing `mri.each`, do not reimplement completed work), whole-program
  optimization across encoding, signal model, solvers and priors, and shared
  scheduling, cost and memory planning. Verify actual current code before
  treating earlier gaps as still open.
  This records implementation of the compiler mechanisms on the domains
  below. It does not certify kernel retirement. Explicit dispatch
  fallbacks remain for unsupported shapes, effects and hardware.
  See #1061, #1064, #1069, #1072, #1083, #1092, #1111, #1114 and
  #1132–#1135 plus the checked per-place arguments below.
- [x] Complete the CPU-executable or compile-only portions of the residual
  matrix below. Develop CUDA-targeted code and tests offline when possible;
  compile, inspect generated IR/PTX, run emulation, independent references,
  static proofs and negative controls. Do not equate CUDA-targeted code with
  work requiring a GPU. Do not add handwritten kernels or kernel-catalogue
  entries.
- [x] Review open PRs and subordinate trackers, repair regressions, and merge
  validated CPU-only work under the established review/CI rules. GPU-sensitive
  changes lacking required hardware acceptance must remain clearly marked
  and staged for that check; no bypass of required checks. Parallelize
  independent work and keep progressing while CI or another task is blocked.
- [x] Close each tracker as soon as its **original** acceptance criteria have
  merged evidence or an agreed scope decision. Prioritize #259 and #290
  (all numbered requirements checked, final parent gates still open), and
  review other in-scope trackers independently of #151. A justified negative
  result may close a conditional investigation, not erase a required feature.
  No premature closure, no new roadmap expansion, no redundant experiments.
  At af2ca6ce none of the 22 trackers qualified. GitHub auto-closed
  #151 via the wording of 12e24dfa. It was reopened. No original
  device gate has been marked complete by this review.
- [x] Prepare executable GPU workloads and exact commands for the four
  remaining phase 2 cross-target rows (294.04, 173.04, 173.05, 412.07),
  including reference, tolerance, cold/warm timing, device peaks, provenance
  and failures. Reuse shared CPU checks; leave final #412 cases untouched.
- [x] Produce the Monday handoff: for every remaining item, link the exact
  commit/PR, implementation status, reason physical hardware is indispensable,
  runnable command, workload, numerical/memory/performance acceptance criteria
  and known limitation. Explicitly identify unsupported targets. Only
  conclude CPU completion when no known in-scope offline implementation,
  static verification or experiment preparation remains.

Treat the list as a single ongoing assignment. Use focused commits and PRs,
not separate requests for permission after each microchunk. Continue
autonomously across the list; pause only for genuinely unavailable resources,
scientific/scope decisions or a required approval. Until the GPU returns,
do not start speculative new features, public API redesign or broad docs work.

### Dependency order and closure decisions

Codex owns the unchecked implementation and offline checks below. Each
line refers to the original tracker, including its validation section.
Physical checks transfer to Claude once the relevant build is available.

1. [x] Inventory at 43480d24. #992–995 and #997 are merged. Reuse
   #1005 slab loops, #1008 final stores, #1022 joint reductions,
   #1025 scalar steps, #1030 fits, #1035/#1043 sampling and #1048 place
   comparisons. Reconcile older local branches against these first.
2. [x] Integrate validated compiler and runtime changes. Check #1050
   map packing against unrestricted and constrained solves. Review #1051
   solver staging and #1053 trial workspace counts together. Stage #1049
   pending real-image TV parity, #1052 pending the changed stencil tile.
   Compare #369 → #378 → #383 patch kernels and #422 shears before
   replacing existing routes. Keep #1011 separate until independently
   measured. Audit #610 against current dispatch. #618 is historical
   protocol work, excluded from current acceptance.
3. [x] On matching libraries, finish native layout and execution-order
   application, grid transfer composition, prior and signal boundaries,
   budget rejection and general alternatives. Check #173 ownership and
   asynchronous lifetime obligations against those actual paths.
4. [x] In parallel use the residual matrix below for #254, #294,
   #287 and #412. After integration verify compiler-free packaging,
   numerical pipelines, launch attribution and cross-target commands.
5. [x] Review all open trackers for independent closure. No tracker
   qualifies on the numbered CPU decisions alone. Recheck each affected
   row after integration or new physical evidence.

| Tracker | Original gate still outstanding |
|---|---|
| #259 | Matched setup, convergence, time and host/device peak under both A40 budgets for automatic and locked choices. [CPU evidence](solver-workload.md) covers the host decision. |
| #290 | [A40 baseline](https://github.com/mcencini/mrlang/issues/290#issuecomment-8258484879) needs the constrained replay with corrected counts (#961), true residuals, state and total peaks. Keep explicit solver locks. |
| #151, #173, #254, #287, #294, #412 | Implementation and device gates in the matrix and parent decisions below. #590 separately needs AMD and Apple query, build and execution evidence on each backend. |
| #257 | #993, #1071, #1086 and #1091 cover coordinate and Gram reuse. General dependency tracking and benefit across complete edited reconstructions remain open. |
| #230 | Reusable sensitivity and full nonlinear fallback passed host controls (#1075). Statistical contracts across composed solves and device validation remain open. #881 needs volume variance peaks. |
| #258 | Legal partitioning, communication and placement costs, equivalence and scaling on multiple devices. |
| #283 | End-to-end training graph, memory scheduling and matched loss, gradient and optimizer-state evidence under budgets. |
| #256, #291 | Selectable recurrence scans and general state integration respectively, with derivatives, event semantics and comparison against direct evolution. |
| #260, #261 | Net benefit on related systems with safe recycling, and independently checked bounded global rewrite search, respectively. |
| #288, #289, #295 | Composable sparse representation selection with duplicate semantics, shared conservative property inference, and safe transparent and opaque extension contracts. Each requires validation in consuming passes. |
| #297 → #232 | Cross-feature integration precedes a locked manuscript protocol and independent end-to-end experiments. Neither is satisfied by unit tests. |

The broader feature decisions under #297 are separate from physical
acceptance of #151. They include software and scientific scope decisions,
not just hardware runs. No complete implementation of arbitrary user
callbacks, an unrestricted fusion search, a proof for every kernel or
a portable replacement for every solver backend is claimed here.
The physical replays below concern implemented candidates. Validate the
actual route before interpreting a timing. A skip, a refusal, a missing
symbol or two arms calling the same implementation provide no parity
evidence. The full #151 retirement and #412 independence gates remain open.

### Offline evidence and physical replay

- [x] #1050 and #1058. Fourteen matching-library map packing checks and
  an old ABI refusal. Rebuild the lines library together with Python.
  #1051 passed all 126 item tests on the integrated host library.
- [x] #1053. 102 choice tests passed with the two relevant generated
  host line forms. 14 focused checks passed again on the integrated
  runtime. Check the fine-grid charge on device with
  `python bench/samples_in_passes.py --device cuda`. Report retained
  driver workspace separately from tensor peaks.
- [x] #1061. [Native layout pass and exact commands](step-layout.md).
  117 tests on the rebuilt extension, 54 hardware skips. Python still
  binds candidates and unsupported paths. The #151 parent stays open.
- [x] #287 offline edge coverage. The #1052 three-step 16 × 32 tile
  passed periodic and clamped 7 × 17 × 35 controls under host-emulated
  AddressSanitizer. Both generated libraries built for asymmetric 2D
  and 3D stencils and CPU replay passed with JIT disabled. On CUDA run
  `python -m pytest -q src/tests/test_stencil_bundle.py -k plane_and_volume_bundle`
  with LLVM 18 and mrlang-opt installed for the build phase. Require both
  input and weight adjoints and values within 3e-5 relative, 3e-6 absolute
  of independent double references. The device measurement boxes remain open.
- [x] Staged #369 → #378 → #383 together at
  [f686cbfc](https://github.com/mcencini/mrlang/blob/f686cbfc/docs/design/steps-on-patches.md).
  Use that revision's paired commands and thresholds. The previous
  32 × 128³ rank result regressed from 17.89 to 20.01 ms. Keep the
  existing route until the new integrated candidate matches accuracy,
  peak and time. #422 at a3350bae uses
  `python -m bench.rigid_rows --device cuda --shape 128 160 192`,
  requiring both paths and relative L2 error below 2e-6. Compare peaks
  and medians on the same A40. #1011 at bec67e44 contains the isolated
  ordering rule without changes to the protocol archive. Its three
  enumeration checks passed. Compare only under a separately qualified
  development protocol, never on previous final cases.
- [x] #1056. Native copies, sampling, tensor boxes and eligible smooth
  map programs. 37 host tests passed, eight device skips. CUDA 13.2
  compiled sampled and solver objects for sm_86. Unsupported transforms
  still use the host step. Run the four test files below on the card.
- [x] #1057. 137 host checks, 42 hardware skips. Use the
  [derivative commands and limits](phase-response.md#cuda-handoff-for-294-m2-and-m4)
  for 294.02 and 294.04. A skip does not demonstrate backend support.
- [x] #1055. Four-format experimental screen and installed-artifact checks.
  The isolated two-module CUDA wheel passed hash, capacity and symbol
  checks with plain sampled and compressed formula artifacts built by
  CUDA 13.2 for sm_80. The full distribution still needs installation
  and execution on a card. 23 CPU tests passed. Clustered INT8 missed 55 of 64 before correction. Use
  [the wheel and matching commands](dictionary-arithmetic.md#cuda-comparison-and-package-check-25405-07-08-14).
  Exact mode still exhausts because GEMM rounding order is uncertified.
  Reject any missed winner or unbounded score storage. Verify executed
  Tensor Core instructions, wide accumulation and end-to-end benefit on
  device before selecting lower precision.
- [x] #1059. Offline launch records, build stamps, queried limits and
  invalidation tests. 43 checks and 37 subtests, one device skip. Follow
  [the attribution commands](schedule-audit.md#cuda-launch-attribution-and-calibration-412-s1-s2-s6).
  Only a hardware trace can establish which image and kernel ran.
- [x] #1060. Copy event publication, storage alias and retirement checks,
  plus 1,024 transpose edge extents and five negative PTX controls.
  SM80 compilation of packed-map and FP64 reduction probes succeeded.
  The host reference covers 16,490 input pairs and three partition counts.
  The barrier audit is scoped to the emitted transpose reduction with
  valid buffers. Concurrent execution, packed words, reduction accuracy,
  transform error and moment identities must also pass on the card.
- [x] #610 audit. The operator probe already matches main byte for byte.
  The other probes remain individually runnable. Leave the historical
  execution branch unmerged as requested by its author.

- [x] #1064 and #1066. [Generated samples and coefficient map banks](fused-line-transforms.md).
  Five generated sampling compositions passed on the host. A mixed-basis
  composition compiled for sm_86. 72 host measurements with map banks
  had maximum small-volume relative L2 error 9.01e-5 against 8e-4.
  Compare separate and fused execution on the card, including time
  and peak limits per call. Keep the optional traversal disabled pending
  actual-device accuracy and resource checks.
- [x] #1065. Mandatory scratch refusal and budget restoration. All six
  insufficient-budget Cartesian basis calls refused with 18,432 bytes
  required. Run `python -m pytest -qs src/tests/test_working_budget.py`
  for forward, adjoint and normal at relative error below 2e-5. Record
  advisory minimum-slab warnings separately from hard refusals.
- [x] #1067. No omitted-score bound violation in 16 audited comparisons.
  Only Mix and FP32 met both strict host subspace thresholds.
  Run `python -m bench.subspace_cuda --rounds 9` with
  [the profiler and fitting controls](subspace-arithmetic.md).
- [x] #1068. [Packed transforms](real-filters.md#generated-transform-control-151).
  68 forms each under CPU and CUDA emulation with ASan, eight sm_86
  images assembled. Includes a full complex-weight filter. Retains the
  full intermediate spectrum and requires explicit IR opt-in.
- [x] #1069. [Pointwise priors and momentum](solvers.md). 17 CPU tests
  and 18 emulated checks passed. Both solver and composed CUDA units
  compiled to compute_86 PTX. Run the two commands in that section on
  matching libraries with and without `MRLANG_STEP_INSIDE=1`. Require
  the pre-proximal carry and six-step FISTA parity at 2e-5. Compare time,
  scratch and registers before enabling the new CUDA stores by default.

- [x] #1071. Coordinate-specific reuse, including mutation and device
  invalidation. 33 host tests and three device skips. Compare
  `python -m bench.point_updates --device cuda` with the same command
  plus `--rebuild` in fresh processes. Require correct changed images,
  reuse only for identical dependencies and report misses as well as hits.
- [x] #1072. Native frame grouping, stride checks and local remapping.
  [834 host tests and 54 skips](step-layout.md). Test the same shapes
  and peak limits on a card with the matching call library.
- [x] #1073. Guarded grid submission, owner and budget, masks and
  signed sizes. Four symbolic and PTX controls, five linked SM80 forms.
  Run `python -m pytest -q -rs src/tests/test_gridded.py::test_cuda_standalone_sample_pass`
  with LLVM 18, mrlang-opt, nvcc, g++ and CUDA PyTorch. Require all
  20 results across two streams within 3e-4 relative of complex128,
  and exact touch masks. Host checks cannot exercise device races.
- [x] #1074 and #1076. [Portable outline and AMD commands](schedule-audit.md).
  The same complex diagonal compiled to gfx90a and gfx1100 and through
  validated SPIR-V to Metal 2.1. Eight paired backend tests passed.
  Follow [the Metal build and execution commands](../../bench/metal_image.py)
  on Apple hardware. Require relative L2 at most 2e-6 and intact tails.
  Neither offline translation nor LLVM emulation verifies target execution,
  thread occupancy or the full operator inventory.
- [x] #1075, #1080 and #1081. [Sensitivity and bounded covariance](uncertainty.md)
  and [descriptor checks](uncertainty-correspondence.md). 459 host
  sensitivity tests, four hardware skips. 60 ABI checks, 138 Lean witnesses,
  506,846 arithmetic comparisons, SM86 compilation and 66 focused planner
  checks. Eight region means under a 2 MiB advisory target gave identical
  36 signed covariance entries with two live gradients instead of eight.
  Added RSS fell from 19 to 9 MiB, time rose from 0.66 to 2.36 s. This
  target excludes opaque solver storage. Confirm peak and retirement
  across actual CUDA streams, including the negative controls.
- [x] #1077. A diagonal between two [half-size transforms](real-filters.md)
  passed 96 cases on CPU and 96 under CUDA host emulation. Compare the
  full and compact routes on device before changing production dispatch.
- [x] #1078–79. The compiler-free catalogue check passed with 30 CPU
  and eight CUDA libraries installed from split wheels. 24 checkout
  and 14 isolated installation tests passed. Run
  `python -I tools/check_precision_cuda.py --distribution` on complete
  release wheels, then add `--device`. Missing full FFT and NUFFT
  artifacts invalidate distribution evidence. The subset is insufficient.

- [x] #1083 and #1092. The native list visits overlapping slabs in the
  chosen order, including tangents and adjoints. Newton iterations can
  call an opaque update and retain the differentiable tail. Two Lean
  results establish unique prefix ownership and index bounds under the
  [stated premises](step-layout.md). 30 integrated checks passed.
  Rebuild the call extension and replay the split tests above and
  `python -m pytest -q src/tests/test_random_solves.py` on device.
  Arbitrary user callbacks remain Python boundaries.
- [x] #1084, #1087 and #1090. Pin wide reductions and correct double
  precision rescoring. 1,632 tie and near-unit checks, including a
  rank-511 failure control. The budgeted workload now measures plain
  and replayed gradients separately. At 8 MiB on the host the BF16
  subspace residual was 1.28e-7 and Hessian drift 4.71e-5. Require
  the device comparison below before promoting any format.
- [x] #1085 and #1088. Repeat the portable commands above with
  `--normal` on both backends. 527 entries, 128 threads, 20 checks
  and 14 subtests offline. Verify both compiled artifact replay and
  cold and warm execution. Neither target has full solver coverage.
- [x] #1086 and #1091. Reusing the Gram on a map edit reduced host
  median from 32.93 to 15.77 ms on 17 frames of 96², rank six and
  two coils. 516,096 bytes retained at 64 MiB were refused at 2 MiB
  with identical output. Recheck basis misses separately on device,
  including setup and peak. No claim of faster cold execution.
- [x] #1089. Grouped and pair-stored diagonals passed 120 CPU and 120
  emulation cases with nine assembled SM86 images. Apply the same
  [real-filter](real-filters.md) device comparison as for #1077.
- [x] #1093 and #1096. Grouped sensitivity probes and two to eight
  reduction lanes passed 111 host and emulation checks, 66 ABI and
  651,844 numerical comparisons. SM86 reports 32 registers, no spills
  and 128 bytes of stack. Repeat the #230 device checks above, including
  the actual peak of the grouped reduction.
- [x] #1094. Required narrow cuts survived the host JIT path. All 31
  memory cases passed with JIT both off and on using matching libraries.
- [x] #1095, #1097–99 and #1101. Fixed FP32 allocation, operand lengths,
  stream borrowing and invalidation of device copies. 76 network checks,
  74 map checks, 41 voxel and solver checks, 228 simulation tests and
  205 cache checks in overlapping suites. Follow [denoiser checks](denoisers.md)
  and run `python -m pytest -q -rs src/tests/test_{voxel_abi,between,pulse,pools,epg_profile,rigid,composed}.py`.
  Include temporary image bindings and nested partial plans. Require
  reference agreement under allocator reuse on separate streams.
  The caller orders producers. Writes bypassing version counters
  cannot be detected by the cache.
- [x] #1100. 30 checks plus offline CUDA 12.6 assembly and packaging.
  Run the [launch audit](schedule-audit.md) with `--calibrate` on each
  target and verify invalidation across devices, modes and processes.
  Static limits alone cannot establish sustained throughput.

- [x] #1103, #1105 and #1110. 128 host and emulated shear checks,
  85 direct and solver checks, then 60 launch checks after exception
  handling changes. Run
  `python verification/diagnostics/check_solver_order.py --lean` for
  832 failure traces, 25 distinct signatures and four Lean results.
  Verify actual events, partial launches, borrowed-weight reuse and
  output values under side-stream allocator pressure with
  `python -m pytest -q -rs src/tests/test_{launch_lifetime,voxel_abi}.py`.
  Default-stream handoff during side-stream graph capture is unsupported.
  A failed event destruction or failure of both drains cannot certify
  retirement. Stop using the affected context. Rebuild the solver and
  call libraries together.
- [x] #1104 and #1108. Shared-memory estimates now use per-target
  capacities for planes, volumes, layout and stencils. 77 checks passed,
  including all 29 length cases after compiling two actual catalog
  forms with CUDA 13.2. Four hardware skips. Follow the #1100 replay,
  record any difference between predicted and reported occupancy and
  time the complete calls on the intended GPU.
- [x] #1106 and #1111. [Native volume selection, shifted blocks and
  first-use slot replay](step-layout.md#volume-axis-selection-and-first-use).
  A 29-place, width-26, shift-six failure now agrees with full FISTA.
  309 integrated checks before the final native width change, 46 series
  checks after. Run both commands for #956, including the deliberate
  zero-filled slot. Use the complete line catalog with matching call ABI.
- [x] #1107. All six zero-start training comparisons below passed.
  The stopped TGV case on 5 × 7 × 9 took 16 forward and 15 backward
  steps for both implementations.
- [x] #1109. The offline `--distribution` check passed with three
  installed local manylinux_2_41 wheels, 25 CUDA libraries (190,368,136
  uncompressed bytes), all six cuFFTDx signatures for SM86/89, and 16
  cuFINUFFT ABI entries. Empty PATH, JIT off, no driver initialization.
  15 installed-library tests passed. This used a bounded catalog,
  including real CUDA 12.6 and MathDx 25.6.0 artifacts. Rebuild current
  production wheels in release CI before the #1078–79 device commands.
- [x] #1112. The #1057 ten-file command now places branch refusals,
  saved buffers and checkpoint controls on both targets and keeps the
  independent reference fits on the host. 139 host tests passed, 69
  hardware skips. All 21 affected host controls passed JIT-free too.
- [x] #1114 and #1116. Native frame cuts, replay admission, queue
  pricing and singleton removal. 247 frame, list and item checks
  passed, 54 hardware skips. With [the independent layout reference](step-layout.md),
  300 new CG/FISTA/POGM controls and 100 ADMM controls passed (input
  seeds 56000–56299 and 57000–57099). Maximum relative errors were
  8.02e-6 and 6.00e-7 respectively. The cyclic two-block guard matched
  7,080 signed traces against eight additional Lean results. The proof
  assumes successful ordered callbacks and cloned inputs.
- [x] #1115 and #1118. Rebuild the call, CPU, CUDA and NUFFT libraries
  together. Linux modules need the system libgcc_s unwinder. Both
  ordinary and private C++ kernel exceptions reached Python with
  cleanup intact. 119 tests passed, eight skipped. The CG submission
  probe checks the ordered callback and generated 29 passing Lean
  examples. [Full formal verification passed](https://github.com/mcencini/mrlang/actions/runs/53135865481).
  Device FIFO and actual stream completion remain hardware obligations.
- [x] #1117. Eight fixed-point split controls passed per CPU FFT
  library. At the original primal tolerance the two wavelet scalar
  derivatives differed by just over 3%. Refining the state to 3e-6
  before differentiating reduced that discrepancy below 0.08% while
  retaining the 3e-5 primal and adjoint checks. Production tolerances
  are unchanged. Compare support changes before judging a device VJP.
- [x] #1119 and the readout dependency pass in this revision.
  One native padded-grid policy for the full supported range 1–1024.
  46 checks passed with the corresponding generated forms. Native
  selection follows adjacent row-local operations through views and
  checks phase axes and density using exact integer arithmetic. 49
  acquired-line, ramp and readout controls passed, including one rerun
  after building the missing four-fold form. Use a matching full
  catalog and verify fused execution as well as numerical agreement.
- [x] #1121. The solver comparison below retains setup high-water
  marks across trial resets and checks the timed method lock. 26
  host controls passed. Keep the per-call work and total CG slab
  counts alongside the longest solve. Run one process per GPU.
- [x] #1120 and #1122. Full-graph PyTorch compilation of normalization
  with local attention passed for FP32 and BF16 with nine gradients
  against independent sliding windows, including CPU Inductor. The
  separate generated sampled RF recurrence passed matrix-exponential
  references (16 pulse tests passed, one device skip). It is FP32,
  first derivative only, in groups of four with a host binding per
  group. A small host case favored the existing kernel. Neither result
  authorizes replacement. Compare the same warmed forward/backward
  workloads with synchronized times and the allocation trace below.
  Require no time or peak regression before retirement. The attention
  graph may materialize neighborhoods in backward. Require relative
  norm errors below 1e-4 for FP32 and 0.03 for BF16. For the RF
  comparison use the script's 1e-4 reference norm plus 2e-6 gate.

- [x] #1124. The generated pool tables use compiled FP32 expressions
  for rates and pullbacks and double-precision library exponentials.
  27 CPU tests passed. Check the seven exchanging and dipolar
  configurations at 2e-5. Include mixed reverse and the complete MRF
  workloads. Keep the existing route unless both time and peak match.
- [x] Random solver verification at 4330cae1 (merged in #1119).
  `MRLANG_JIT=1 python src/tests/test_random_solves.py 9151000 9151400`
  checked 383 solves with no numerical failure. 17 explicit scratch
  refusals were retested separately using the same inputs with only
  `at["budget"] = None` in the input callback to `gap`. All 17 passed,
  maximum scaled error 6.95e-7 against 4e-3. Include the long gradient
  every fourth seed. Some minimum-slab estimates warned during the
  original run. The numerical count does not certify budget compliance.
- [x] #1125. Fixed-protocol comparison. All 35 existing protocols executed
  forward, adjoint and normal on CPU. One adjoint needed an isolated
  rerun after a cache file disappeared. Guard JIT load and eviction,
  stage parallel builds separately and retain live handles. Four
  concurrent host compilers produced the right diagonal products with
  one retained library. Five cache and frontend checks passed.
  These 105 calls check executable coverage. Use the independent
  references above for absolute accuracy.

- [x] #1126. Coalesce only contiguous copy axes in the solver
  descriptor. The earlier CPU FISTA penalty did not reproduce across
  128 pinned pairs. The [paired controls and separate-process peaks](step-layout.md)
  show timing spread and do not establish device parity.
- [x] Motion and map planning at 2406ff71 and c38eeb03. 128 shear
  comparisons (64 emulated), 26 additional processor checks, 25
  device skips and five map checks including a complex128 reference.
  The rebuilt integration passed 158 checks with 54 device skips.
  Rebuild the call extension together with Python. Compare pose
  gradients and tangent costs on device before replacing any path.
- [x] Place comparison at 05040203. All six 20 × 48 × 40 controls
  with four coils ran CG and FISTA for 100 iterations in four modes.
  Maximum relative difference to whole was 7.38e-7. The comparison
  now records the actual routes per solver and exercises distinct
  general and specialized arms on a plain image. Exclude fallbacks
  and identical routes from replacement evidence. Compare peak and
  synchronized time on the same device with the same coil count.

- [x] #1128–#1131. Reject missing motion results and unusable peak
  measurements. #1129 exercised 208
  public calls on 26 fixtures. #1130 checked the full and packed filter
  chains in both precisions under CPU and emulated CUDA execution and
  assembled SM86 images. The 128³ production CPU control differed from
  double NumPy by 6.00e-7 relative. #1131 compared first and warm calls
  with a coil-at-a-time double reference (below 1.4e-7 on 16³).
- [x] #1132 and #1135. Native copies, full clears, checked paired
  transpose strides and ADMM split cycles. The host solver suite passed
  288 checks with seven skips. Both CUDA precisions compiled for the
  copy change. The subsequent transpose check passed 16 tests including
  all 5,040 permutations of seven components, 1,024 tile extents and
  five PTX mutation controls. The FP32 solver compiled again for SM86.
  Mirror shifts, empty tensors and copies needing over four residual
  axes decline this fast path. Python binds tensor storage and invokes
  user callbacks. The original implementation remains available.
- [x] #1133. All 36 audited high-rank FFT forms have a general route.
  24 use one grid and 12 use consecutive views. 33 host tests and 160
  subtests passed. The staged path handles complex64 and preserves
  existing kernel precedence. This does not retire any catalogue form.
- [x] #1134. Both CPU Echo routes passed at both sizes with the two
  listed forms built. Maximum relative error 1.57e-7. The split route
  needs a card for execution. The combined build through #1135 passed
  240 tests and 160 subtests with 61 skips. The separate layout, solver
  copy and TGV run passed 234 checks with 61 skips. Counts overlap.
- [x] #1136 and #1137. Two synthetic register trace checks and 24 CPU
  step-bound checks. At 32 × 64 × 96 the automatic step used two
  products for FISTA and zero for primal-dual on normalized weights, twelve
  on the loose controls. Maximum relative image difference 1.12e-4.

- [x] [33e26ab8](https://github.com/mcencini/mrlang/commit/33e26ab8).
  Dense block partitions and per-place argument steps are checked by
  the native planner. Two weights can start at the same address with
  different broadcast axes. Refuse that traversal before submitting
  the kernel. 200,000 malformed and boundary descriptors ran under
  ASan and UBSan. The block, item and solver run passed 523 tests
  with 64 skips. The algebra and budget run passed 71 with 24 skips.
  Exercise the same
  addresses and noncontiguous views on the installed build with
  `python -m pytest -q -rs src/tests/test_{place_moves,working_budget,algebra,items}.py`.
  Verify the underlying tensors stay live for the complete call.
- [x] At af2ca6ce, after native copies and FFT splitting,
  `MRLANG_JIT=1 python src/tests/test_random_solves.py 9151400 9151700`
  checked 289 further CPU solves without a mismatch. The same uncapped
  control passed for all 11 scratch refusals (maximum scaled error
  1.13e-6 against 0.004). Keep those refusals and minimum-slab warnings
  in the memory assessment. Eight small #683 and #685 host references
  were also saved successfully.

For the #151 no-regression gate use the same runner on the matching base
and candidate builds. Use a fresh shared directory outside both trees
and the same host, package options and driver. From each checkout set
`PYTHONPATH` to its src directory and the directory containing the
runner's bench package. Use identical one_kernel.py sources. Point
MRLANG_KERNELS at that checkout's rebuilt libraries. Each command
starts a fresh process per protocol and direction and returns failure
if any call failed. Keep the JSON lines, including any refusal. Replace
the second invocation with `--compare` as shown after switching builds.

```bash
export MRLANG_JIT=0 MRLANG_WISDOM=0
refs=$(mktemp -d)
python -m bench.encoding_replay --device cuda --save "$refs/open" > "$refs/base.jsonl"
python -m bench.encoding_replay --device cuda --budget 64MiB --save "$refs/tight" > "$refs/base-tight.jsonl"
# Now use the candidate and matching libraries in the same shell.
python -m bench.encoding_replay --device cuda --compare "$refs/open" > "$refs/current.jsonl"
python -m bench.encoding_replay --device cuda --budget 64MiB --compare "$refs/tight" > "$refs/current-tight.jsonl"
```

For example, isolate the last adjoint with `--case 34 --direction H`
and a file argument instead of a directory. Require relative L2 at
most 1e-4 on grid and 4e-2 for the default off-grid approximation.
These are screening bounds. Apply any tighter per-protocol accuracy
gate as well. Inspect both plans, synchronized first and warm calls,
RSS, peak allocated and reserved bytes plus the driver trace below.
Report each regression individually. Investigate noise with repeated
matched runs. A fallback to the same kernel in both arms provides no
kernel retirement evidence. The 64 MiB replay is a stress control,
separate from the original application budgets.


For **173.04 and 173.05**, run the numerical replay below as well as the
device probe and pytest cases. The new runner passed both CPU controls
cold and warm, using [the original bounds](cpu-numerical-audit.md).
It reruns the dense transform, trajectory gradient, ridge, source,
moment, calibration and fixed-point references and fails on skips.
Keep each JSON line including SHA, library hash, comparisons and peaks.
Time includes the reference and transfers. Cold means the first suite
after loading the library. There is no speed threshold for these audits.
Use the separate allocation trace below for memory outside PyTorch.
For **294.04** use the [phase response sweep](phase-response.md).
For **412.07** the development command below remains conditional on
independent review. No fresh final command is authorized.

Use matching library builds, an otherwise idle A40, and fresh processes.
The following are fixed development workloads. Do not mix their timings
with independent acceptance. Record the SHA, package and driver versions,
target identity, compiler flags and raw JSON per run.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
python -c 'import torch; assert torch.cuda.is_available()'
python -m bench.numerical_replay transforms --device cuda > transforms.jsonl
python -m bench.numerical_replay sources --device cuda > sources.jsonl
python verification/diagnostics/check_turned.py --nvcc nvcc
python -m verification.diagnostics.check_device_numerics --nvcc nvcc --device
python -m pytest -q src/tests/test_{async_retirement,cpu_transform_envelope,cpu_moment_reference,keeping}.py
python -m pytest -q src/tests/test_architecture_device.py src/tests/test_solver_{copies,joint_maps,sampled,tensor_bounds}.py
python -m pytest -q src/tests/test_{partial_fourier,few_places,places,items,epg_profile,models}.py
python -m pytest -q -rs src/tests/test_{pulse,lengths,lattice,launch_lifetime,step_layout,joint_series}.py
MRLANG_TEST_GRAPH_BACKEND=inductor python -m pytest -q src/tests/test_denoiser.py -k network_reductions
python src/tests/bench_compiled.py cuda reductions=1 patch=16
python src/tests/bench_pulse.py cuda --generated
MRLANG_JIT=1 python -m pytest -q src/tests/test_pools.py
MRLANG_JIT=1 python src/tests/bench_pools.py cuda 8 tables
MRLANG_JIT=1 python src/tests/bench_pools.py cuda 8 generated
python bench/places_by_rule.py --device cuda
python src/tests/bench_stream.py 16 256
python src/tests/bench_fits.py cuda 128
python src/tests/bench_motion_generated.py --device cuda
python src/tests/bench_motion_solves.py --device cuda
python src/tests/bench_real_filter.py cuda 192,192,192
python src/tests/bench_training.py how=unrolled net=unet steps=300 rate=1e-3 device=cuda seed=0
MRLANG_JIT=1 python bench/stencil_walk.py --sizes 64 128 192 256 --steps 6
```

For #259 and #290 reproduce the six #854 controls with corrected counts
from #961. First use the unrestricted comparison, then repeat under the
specified working-memory limit. These limits stress the working set, not
the resident data. Direct intentionally excludes irregular sampling.

```bash
for p in random every both mix volume volume-both; do
  shape=256x256
  cap=8MiB
  if [[ $p == volume* ]]; then shape=128x192x192; cap=512MiB; fi
  for method in auto timed cg lsqr lsmr direct; do
    if [[ $method == direct && ( $p == random || $p == volume ) ]]; then continue; fi
    cmd=(python bench/architecture.py "$method" "$shape" --pattern "$p" --device cuda --repeat 9)
    "${cmd[@]}"
    "${cmd[@]}" --budget "$cap"
  done
done
```

Require convergence, unchanged explicit methods, and independently
recomputed relative normal residual at most 1e-4 at damping 0.1. Compare
the image with CPU LSMR at 3e-6 for planes. Record refusals separately.
Compare setup including tuning, first call, warm median, spread, operator
counts, state, host RSS, device allocation and reservation. The driver
snapshots and retained scratch are **not** transient peaks. Use an isolated
CUDA allocation trace for non-PyTorch allocations and overlap before
accepting a budget. A refusal or unexplained excess is not a successful run.

For a separate allocation replay on the same candidate, use the matching
method, shape, pattern and budget from each timed command. For example,

```bash
trace=$(mktemp -d)
nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-memory-usage=true \
  -o "$trace/solver" python bench/architecture.py lsmr 256x256 --pattern random \
  --device cuda --repeat 9 --budget 8MiB
nsys export --type sqlite --output "$trace/solver.sqlite" "$trace/solver.nsys-rep"
python -m bench.architecture_memory "$trace/solver.sqlite"
```

Record the high-water mark of overlapping device allocations, including
retained allocations. The parser checks one process, one GPU and matching
releases. It rejects unsupported storage kinds. Eleven synthetic checks
passed. Confirm the export schema, trace completeness and operation codes
on the installed Nsight version before using its output. Dropped events
invalidate the measurement. Check context, code and pool residency separately
against the device trace. Do not add a tensor peak to the backing allocations
or use profiled latency in the performance comparison.

For #643, #685, #735, #881, #1018, #1041 and gradients #410/#421/#453,
compare complete calls. Run #1049 on its branch and its base separately.
Use separate output directories for different builds.

```bash
out=$(mktemp -d)
for c in real-l1 real-admm-tv real-admm-tgv fista admm-tv admm-tgv pridu-tv pridu-tgv grad-cg grad-fista grad-tv grad-tgv variance echo; do
  shape=192x192x192
  if [[ $c == echo ]]; then shape=64x96x128; fi
  python bench/architecture.py "$c" "$shape" --device cpu --repeat 1 --save "$out/$c.pt"
  python bench/architecture.py "$c" "$shape" --device cuda --compare "$out/$c.pt"
  python bench/architecture.py "$c" "$shape" --device cuda --budget 256MiB --compare "$out/$c.pt"
done
python bench/architecture.py grad-tgv 256x256x256 --device cuda
```

Require finite outputs, real constraints, elementwise agreement within
2e-4 relative and 2e-5 absolute for these controls, and variance 1/64.
Retain tighter original test tolerances. Compare time per iteration and
peak against the same case on the baseline. For #1049 retain pairs if
TV loses (historical 39.98 ms per iteration on its original setup).
For #1052 verify periodic and clamped halos against the double reference,
then compare one through six steps, tile resources, peak and synchronized
times. Keep both drafts staged until the matched measurements are available.

For #308, #331 and #339–341, run the zero-start primal-dual
training steps below in fresh processes. These pair finite unrolling
with its own control, and the implicit gradient with its own control
both at a fixed cap and with a 0.05 change tolerance to exercise early exit. They do not compare a
finite derivative with a stationary one. Each pair uses the same
synthetic eight-coil input and trainable penalty. Check the recorded
iteration counts, loss, right-hand side and penalty gradients. The
script checks elementwise agreement at 2e-4 relative and 2e-5 absolute.
Investigate differences in stopping counts before comparing costs.
An iteration cap does not establish convergence. Use the same memory
trace procedure as above and compare first call, warm median and peak
against the matching base. Report regressions and keep the baseline
if the candidate loses. The native option requests compilation and
can fall back. Verify the actual path in the trace.

```bash
out=$(mktemp -d)
for c in unroll-tv unroll-tgv point-tv point-tgv stopped-tv stopped-tgv; do
  python bench/architecture.py "$c" 32x64x96 --device cpu --recorded --repeat 1 --save "$out/$c.pt"
  python bench/architecture.py "$c" 32x64x96 --device cuda --recorded --compare "$out/$c.pt"
  python bench/architecture.py "$c" 32x64x96 --device cuda --compare "$out/$c.pt"
done
```

For #1005 compare the slab script against 157a0a61, including the
single-stream and two-stream cases. For the place rule compare against
43480d24. For #405, #454, #591 and #598 retain the original pose,
shot and field-map comparisons. Record the path taken, including
fallbacks. Run the operator tests and benchmarks separately on
each revision with its own rebuilt libraries. Reuse the same answer
directory for the pose comparison. Empty wisdom for each first call
is essential for #442. The original issue's per-case gates still
apply, including parity of peak memory and time before retirement.

```bash
python bench/slabs.py --device cuda
python bench/places_by_rule.py --device cuda
python src/tests/bench_motion_generated.py --device cuda
python src/tests/bench_pose_kernels.py --device cuda --answers "$out/poses"
python -m pytest -q -rs src/tests/test_{models,epg_profile,composed}.py
for mode in 0 1; do
  MRLANG_PLACES=$mode python -m pytest -q -rs src/tests/test_{places,few_places}.py
  for c in cartesian subspace igrog cine wave shuffling wavesegments stack; do
    MRLANG_LINES=$mode python src/tests/bench_encodings.py --case "$c" --only 192 --coils 8
  done
done
```

For #1131 run each cold case in a fresh process. For #442 compare the
first incremental allocation with the warmed peak and with the original
matched build. Require every full input trial to borrow the caller's
storage and no duplicate coil stack. A call without an observed trial
cannot establish that result. For #428 check the chosen plan and include
the other readout routes in the group measurements. Require relative
error below 1e-4 for **both** outputs. The independent operator replay
uses 2e-5 absolute and relative tolerances and bitwise input preservation.
Require a real regular join and both two-image controls. #1133 uses
5e-6 absolute and relative against double transforms. The filter
chain requires 2e-5 in single and 1e-11 in double. Inspect cold device
allocations separately from the reported warm cache and allocator peak.
For #1018 require each named route, including the listed AOT symbols,
and agreement within 2e-4 relative and 2e-5 absolute with the complex128
reference. Keep all routes until synchronized time and total peak meet
the existing per-workload limits.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests MRLANG_JIT=0 MRLANG_WISDOM=0
python -c 'import torch; assert torch.cuda.is_available()'
python -m bench.check_operator_device --device cuda
python -m pytest -q -rs src/tests/test_{many_axes,axis_rule_contract,stencil,composed,rigid,lattice,coils}.py
python -m pytest -qs compiler/test/test_packed_transform.py -k chain
out=$(mktemp -d)
MRLANG_WISDOM="$out/shifted.json" python -m bench.first_peak shifted --device cuda
for planes in 0 1; do
  MRLANG_PLANES=$planes MRLANG_WISDOM="$out/readout-$planes.json" python -m bench.first_peak readout --device cuda
done
for arm in listed staged apart; do
  python -m bench.echo_routes "$arm" --device cuda
  python -m bench.echo_routes "$arm" --device cuda --volume
done
```

For #351 leave the step unspecified. Verify the estimate against the
counted replay within 1e-4, no repeated search on a retained normal
with another right-hand side, and relative image error below 0.02 in both calls. Compare
fresh and reused time and peak separately with the full search. For
#683 and #685 include the smaller TV and TGV calls with their gradients
using the accuracy gates above. Use physical allocation traces and
unprofiled medians. A slower or larger candidate fails parity.

```bash
for method in fista pridu; do
  for extra in '' --loose; do
    MRLANG_HALVES=0 python -m bench.step_bounds "$method" --device cuda --shape 32 64 96 --pairs 6 $extra
  done
done
out=$(mktemp -d)
for s in 256x256 30x65x65; do
  for c in pridu-tv pridu-tgv grad-tv grad-tgv; do
    python bench/architecture.py "$c" "$s" --device cpu --repeat 1 --save "$out/$c-$s.pt"
    python bench/architecture.py "$c" "$s" --device cuda --compare "$out/$c-$s.pt"
  done
done
```

For #416 compare the same source with only the former single-pool
register calculation restored in a disposable control. Build from the
repository root with matching mrlang-opt, nvcc and the installed CUDA
package. Use the same toolkit, machine and flags for both. The control
is local to this measurement. Do not put its binaries in the package.

```bash
set -e
out=$(mktemp -d)
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests MRLANG_JIT=0 MRLANG_WISDOM=0
export MRLANG_OPT=$PWD/build/compiler/mrlang-opt
git archive HEAD runtime tools src/mrlang pyproject.toml | tar -x -C "$out"
sed -i 's@return MRLANG_FILE_PARTS \* (l.file / MRLANG_FILE_PARTS / warp);@return l.file / warp;@' "$out/runtime/cuda/fitted.h"
diff -u runtime/cuda/fitted.h "$out/runtime/cuda/fitted.h" || test $? = 1
grep -q 'return l.file / warp;' "$out/runtime/cuda/fitted.h"
python tools/build_lines.py --emit "$out/units"
for arm in before after; do
  root=$PWD
  if [[ $arm == before ]]; then root=$out; fi
  mkdir -p "$out/$arm/objects"
  (cd "$root" && MRLANG_OBJECTS="$out/$arm/objects" python tools/build_lines.py --units "$out/units" "$out/$arm")
  export MRLANG_LINES_LIBRARY="$out/$arm/lines_cuda.so"
  sha256sum "$MRLANG_LINES_LIBRARY"
  for n in 128 192 256; do
    target="$out/$arm-$n"
    cmd=(python bench/groups.py --device cuda --size "$n" --coils 8)
    "${cmd[@]}" --json "$target.jsonl"
    nsys profile --sample=none --cpuctxsw=none --trace=cuda -o "$target" "${cmd[@]}" --repeat 2
    nsys export --type sqlite --output "$target.sqlite" "$target.nsys-rep"
  done
done
unset MRLANG_LINES_LIBRARY
for n in 128 192 256; do
  python -m bench.register_blocks "$out/before-$n.sqlite" "$out/after-$n.sqlite" --symbol 'mrlang_lines' > "$out/blocks-$n.json"
done
```

Record missing register classes across all three reports. Only count
a changed block for the same symbol, register count and number of
launches. Check the grid and shared bytes against the chosen plan.
The report groups actual register counts by their allocation in eights.
A register class that never ran is unverified. Confirm the tested
library provided the symbol. Additional generated modules need the
same control if the symbol comes from outside the line library. Require
no dropped events and one CUDA context. No profile time substitutes
for the unprofiled medians. A missing comparison, a row with `why`,
a nonfinite result, relative error above 1e-4 or a time or memory
regression prevents parity credit for that call. Preserve tighter
individual gates. In particular retain the [separate, public and fused
bank comparisons](fused-line-transforms.md#samples-off-the-grid-as-one-kernel-and-coil-maps-that-are-never-written)
for #186 and #1010 at their original accuracy and memory settings.

For #1111 use a fresh directory, a Linux host with scratch space and
the same number of CPU workers for each process. The script keeps
frame preparation on the CPU and measures complete file-to-file
execution with the requested solve device. Include physical memory
traces as above. The working-set target covers image payloads with a
minimum of one iteration. Compare time and peak to the matching base.
Keep the three-step CG timing control separate. Different per-slab
CG coefficients gave 8.24e-4 relative difference on a small CPU case
and about 1% in the [original comparison](solvers.md). For accuracy
use the longer inner solve. Require the error field against the CPU
whole image and report any failure of 3e-4 relative L2 for TV or 2e-5
for low rank. The smaller host FISTA regression retains its 2e-6 gate.

```bash
series=$(mktemp -d)
for way in llr tv; do
  opts=(--folder "$series" --way "$way" --case mb1mm --frames 17 --iters 20)
  if [[ $way == tv ]]; then opts+=(--cg-iters 60); fi
  python bench/joint_series.py "${opts[@]}" --device cpu
  python bench/joint_series.py "${opts[@]}" --device cuda
  python bench/joint_series.py "${opts[@]}" --device cuda --memory 64
done
```

### Residual phase 1 ownership matrix

The second column records the offline scope and supporting changes.
A check here applies only to preparation and offline controls. The
numbered parent boxes still require their own physical evidence.

| ID | Codex before handoff | Claude on physical hardware |
|---|---|---|
| 294.02 | [x] #1057, #1112. Complete/verify device-compatible finite and stationary products, branch/checkpoint/replay test parametrization and native tape gaps within scope. | Execute device products, independent derivative references, replay and branch checks. |
| 254.05 | [x] #1078–79, #1109. Extend CPU-only installed-package checker to CUDA; inspect exported AOT symbols, bounded variant coverage and compiler-free package contents. | Install/run CUDA wheel without compiler or JIT, verify real device results and peak. |
| 254.07 | [x] #1055, #1084. Extend CPU-only four-format dictionary benchmark to GPU-compatible FP32/FP16/BF16/scaled INT8 contractions, using vendor libraries or general generated passes, with independent references and bounded memory. | Verify actual Tensor Core arithmetic, accurate outputs, synchronized time, peak and any benefit; retain wide path when not justified. |
| 254.08 | [x] #1067, #1087. Audit/complete GPU candidate exclusion, near-tie FP32 rescoring, conservative guard and exhaustive fallback; test ranking and adversarial ties offline. | Measure device-specific omissions, actual fallback, arithmetic and performance. |
| 254.14 | [x] #1067, #1084, #1090. Prepare native low-precision GPU experiment with wide accumulation and matched-accuracy reference; do not assume storage-only conversion is native arithmetic. | Measure Tensor Core/other native arithmetic, full-program impact and whether a rewrite is justified. |
| 287.02 | [x] #1063. Generated CUDA stencils/adjoints, offline build and emulation already exist; complete only missing static/test/package coverage. | Run generated 2D/3D routes/adjoints on GPU; numerical, timing and peak checks. |
| 287.05 | [x] #1063, #1052 staged. Existing halo/time-blocking generation, formula and benchmark: preserve offline checks, coordinate with #1052 and avoid duplicating it. | Run and validate changed tiles, resource use and measured direct/separable/FFT or repeated-step comparisons; hardware tuning. |
| 173.03 | [x] #1060, #1073, #1105, #1110. Extend applicable static correspondence for emitted device memory access, ownership, synchronization, atomics, stream visibility and retirement; state premises and refusals. Hardware stress tests alone do not prove ordering. | Run concurrent, multi-stream and asynchronous lifetime tests with real driver/runtime; confirm actual execution and investigate observed defects. |
| 412.01 | [x] #1059, #1100. Complete/verify offline codegen resource extraction, plan identity/trace linkage, ordered finalists and launch attribution. Retain unknowns explicitly. | Verify actual library, launched symbols, registers, stack, shared memory and execution against the plan. |
| 412.02 | [x] #1059, #1100, #1104, #1108. Complete CUDA target facts, cache/calibration identity and invalidation on architecture, compiler/flags, driver/runtime, variant and calibration changes; remove unjustified fixed resource assumptions, mock queries offline. | Measure hardware calibration and verify live queries, choices and cross-run invalidation. |
| 412.06 | [x] #1074, #1076, #1085, #1088, #1109. Audit/complete offline backend lowering, packaging, library and regression coverage. Track AMD/Metal gaps in #590 without claiming hardware evidence. | Verify physical CUDA lowering/runtime, numerical, capacity, calibration and performance; other targets only with hardware or agreed scope. |

The precision experiments must preserve the original error contract,
explicit user locks, reference checks and no voxel-by-atom score array
requirement. A low-precision path need not become a production default if
matched-accuracy measurements do not justify it. Existing CPU evidence
and scoped negative results remain intact.

### Claude's return — Monday 4 January 2027: GPU acceptance and closure

Matteo assigns Claude primary development responsibility when the weekly
limit resets on Monday morning (Rome). Read #151, this ledger and its
linked offline evidence, all active parent issues and outstanding PRs.
The Codex completion check marks above cover scoped offline work, not
physical execution or universal architecture completion. Reconcile current
main against the handoff and coordinate any remaining offline tasks with
Codex. Claude owns the A40 and physical GPU validation, observed failure
repair, calibration, profiling, tuning and acceptance. Codex may help with
independent CPU work and retains the independent #412 judge role.

**Objective:** one continuous, dependency-aware completion assignment,
not a new roadmap expansion or a succession of permission requests.
Maintain the existing shared ledger and one coordinated GPU queue. Use
focused PRs, parallel independent CPU tasks and existing CI/review rules.
Continue around builds, CI, blocked measurements and judge review. Pause
for Matteo only for a genuine scientific/scope decision, unavailable
resource or required authorization.

#### Execution sequence and deliverables

- Establish a reliable GPU baseline on current main: rebuild matching
  compiler, call, solver, line, CUDA and NUFFT libraries and full release
  artifacts together; verify ABI, build identity and actual execution
  paths. Run the previously skipped hardware regressions, compiler-free
  installation checks, numerical references, odd shapes, layouts, memory
  budgets, concurrent streams, allocator pressure and lifetime controls.
  Fix general causes of wrong answers, invalid memory use, unreported
  fallback, broken ABI or concurrency before interpreting performance.
- **Prioritize #259 and #290 for closure.** Run the six documented
  unrestricted and constrained comparisons, with explicit locks,
  independently computed residuals, iteration and operator counts,
  setup/tuning, synchronized first/warm calls, host/device peaks including
  non-PyTorch allocations. Meet the original gates and close each parent
  independently when justified. If not, repair or document a specific
  blocker; negative evidence can resolve conditional investigations only.
- **Complete all 15 residual numbered cross-target rows** (as of this
  handoff; recompute from the unchanged baseline and current evidence).
  Use the exact commands, reference tolerances, workload and memory
  contracts in the preceding matrix and Offline evidence and physical
  replay, plus the linked per-issue acceptance documents. Do not invent
  new pass criteria after observing results.
- #294 (294.02, 294.04): physical finite versus converged solver products,
  mixed Hessians, branch/checkpoint/replay and independent complete
  estimation pipelines. Distinguish algorithm and stationary derivatives.
- #254 (254.05/.07/.08/.14): full compiler-free CUDA packages, FP32,
  FP16, BF16, scaled INT8 experiments, actual Tensor Core instruction
  evidence where claimed, wide accumulation, near-tie rescoring,
  conservative exclusion/exhaustive fallback, numerical contracts and
  matched end-to-end time/peak. Keep wide precision where preferable;
  never select a low-precision default merely because a path exists.
- #287 (287.02/.05): generated device stencils, all supported adjoints,
  boundaries, decimation, time blocking and shared-memory halos; measure
  equivalent direct/separable/transform paths and resolve staged #1052.
- #173 (173.03/.04/.05): real runtime ownership, atomics, synchronization,
  streams, retirement, numerical bounds, moments and uncertainty.
  Static premises, negative controls and physical tests complement
  each other; absence of observed races is not a universal proof.
- #412 (412.01/.02/.06/.07): actual launch provenance, target queries,
  resource estimates, calibration identity/invalidation, packaging,
  execution and memory accounts. Repair general faults; keep independent
  acceptance separate, under the explicit rules below.
- **Finish #151 architectural acceptance.** Replay all documented
  base-versus-candidate workloads for native layout/order/slabs, solver
  lists, copies and reductions, composable encoding and sampling/map
  passes, fused priors, real/high-rank transforms, motion and gradients,
  training, simulation, RF and pools. Confirm that comparison arms
  exercise distinct routes; identical fallbacks are not parity evidence.
  Resolve genuine architectural failures revealed by the GPU. Keep
  production defaults and staged PRs unchanged until their required
  numerical, time and memory checks pass.
- **Qualify a new #412 candidate** once the agreed development artifacts
  are independently reviewed. Run the full three-start development
  campaign on that exact candidate; publish all raw rows, clocks,
  provenance and proposed freeze. Only the independent judge can approve
  the freeze, draw and final release. Continue other validation meanwhile.
- **Only after the required #412 final pass**, compare and retire
  handwritten kernels family by family on actual hardware. Apply the
  existing numerical, memory and parity/justified-gap rules; profile
  remaining losses, improve general compiler mechanisms rather than
  tuning by named product. Do not introduce new handwritten kernels or
  catalogue entries. No retirement based on offline or shared fallback
  evidence.
- **Review and close eligible trackers continuously.** Inspect original
  criteria for each in-scope issue, including subordinates, not just
  the seven parents. Link merged evidence or approved scope decisions;
  distinguish CPU coverage, GPU correctness, performance and parent gates.
  Keep unresolved requirements explicit. Do not allow reliance on #151
  as a reason to postpone otherwise justified closure.

#### Measurement and integration discipline

The A40 is the primary card. Schedule one timed GPU workload at a time,
isolate other device activity and record overlaps; avoid profiling jobs
concurrently with timing. Use idle CPU resources for independent analysis,
references, proofs, compilation and CI without contaminating GPU timing.
Report exact source and library hashes, build/toolchain/driver/device
identity, seeds, route selection and raw rows, including refusals, skipped
or failed cases and numerical uncertainty. Use matched baselines, fresh
processes where required, synchronized timing, separate setup and
steady-state counts and actual overlapping allocator/driver peaks. Do not
add backing allocations and their tensor suballocations or treat logical
workspaces as observed peaks. Keep profiling latency separate from
unprofiled comparisons. Preserve all original contractual tolerances
and user locks; do not cherry-pick or silently retry failing final cases.

Use RTX 4060 or other available hardware when required for an agreed scope.
The #412 verdict remains A40-only under the current agreement; AMD/Metal
and physical multi-device/scanner evidence stay separate unless available
and required. Record unavailable targets without claiming validation.

#### Completion and handoff back to Matteo

Continue until no actionable in-scope validation, optimization or repair
remains; all eligible issues are closed; #151 architecture has its
required physical correctness, memory and performance evidence; #412 has
an independent verdict (pass only if supported); eligible kernels have
been retired under their gates; and remaining blockers or scope limits
are explicit. A failed gate triggers general repair and a valid new
qualification where needed, while other independent tasks progress.
If the weekly quota, equipment, mandatory review or scientific decision
blocks progress, publish one prioritized residual list with exact commit,
reproducer, acceptance requirement and reason. Do not claim completion
just because one PR, experiment or phase has ended.

Defer speculative #297 expansion, frontend/API redesign, new roadmap
issues and broad documentation work. Existing required functionality and
original acceptance criteria are not deferred by this instruction.

### #412 independence and closure

The first final verdict remains **not passed**. The second test is deferred
pending the independent judge; main is open for development as announced
in [8262181014](https://github.com/mcencini/mrlang/issues/412#issuecomment-8262181014).
Do not time or tune on 104, 112, 208 or 232, inspect unreleased cases,
draw a seed/manifest or acknowledge a freeze on the judge's behalf.
Do not delete handwritten kernels before the required independent
acceptance. Preserve previous records, criteria and exact artifact
provenance; the next candidate needs its own three-start development
qualification and judge-approved freeze. Runner/scorer proposals require
independent review; no change to frozen artifacts is authorized here.

For **412.07**, the [earlier development runner and scorer](https://github.com/mcencini/mrlang/issues/412#issuecomment-8261715296)
were subsequently [withdrawn by their author](https://github.com/mcencini/mrlang/issues/412#issuecomment-8262666547)
after further off-grid reference and timing-isolation findings. The
[stable bin ordering measurements](https://github.com/mcencini/mrlang/issues/412#issuecomment-8264768895)
are development evidence, not a fresh approval, and retain the disclosed
double-precision discrepancy. Prepare replacement artifacts for independent
review; no new development qualification with the withdrawn runner is
authorized. The runner at 35aeb442 was checked against its posted SHA-256;
the following commands are retained **only as historical documentation,
not instructions to execute**. Use only newly reviewed artifact identities,
matching dependencies and the published development manifest in the
separate candidate checkout.

```bash
set -e
runner=bench/schedule_data/frozen_v2/runner.py
printf '%s  %s\n' 03e6bebb7c0d3f5676fc6bd85c48170cfad12c3627c9143531196d115e9cafcc "$runner" \
  652b8672f8f2f385b81970a3235bf6eeba3c71e6d9a6c9f8acf63aadceb19199 "${DEV_MANIFEST:?}" | sha256sum -c -
out=$(mktemp -d)
python "$runner" "$out/pilot.jsonl" --manifest "$DEV_MANIFEST" --device cuda --of A40 \
  --starts 1 --only c00-53,c00-55,c10-54,c10-55 --public
```

Historically, the proposed next step after reviewing pilot references,
clocks, input digests, replay and cold peaks was `python "$runner" "$out/dev.jsonl" --manifest "$DEV_MANIFEST" --device cuda --of A40 --starts 3 --public`.
Retain all rows, refusals, companion run files and unchanged library
hashes. The proposed isolated 16-call reference and scoring changes
require independent audit. The [historical replay](scheduling-acceptance.md)
cannot qualify a new candidate. No final command is authorized.

### CPU ownership and next decisions

For a requirement that also calls for hardware measurements, check the
host work independently. Its numbered box still needs all evidence in
the original scope. Keep the 65 baseline IDs fixed. **15 remain open**
after completing 173.01–02, 254.01–04, 254.06, 254.09–13, 254.15–20,
259.01–10, 287.01, 287.03–04, 287.06–08, 290.01–11,
294.01, 294.03, 412.03–05.
Of these, 11 are in phase 1 and 4 in phase 2. The [CPU delivery review](solver-delivery.md)
for #290 is complete. Its hardware requirements remain separate.

These checks follow the original requirements. Checked examples apply
only to the paths named. The phase 1 review separates CPU decisions from the remaining device requirements.

- [x] (294.02 → 294.04) [Compare finite and stationary mixed products](gauss-newton-steps.md#cpu-comparison-on-a-common-objective)
  on the same trainable non-Cartesian fit with four step sizes, independent
  direct Fourier refits and checkpoint replay (#914).
- [x] (254.11 → 254.03) [Account for the encoding before allocating BF16](jacobian-precision.md#encoding-costs-and-matrix-reuse)
  and compare setup peaks and reuse at matched accuracy (#913).
- [x] (173.03 → 173.02) [Check CPU repeat and sequence adjoint profiles](formal-verification.md#handwritten-cpu-profile-gathers)
  and verify their shared C++ gather against Clang 18 and Lean (#916).
- [x] (173.03 → 173.02) [Check EPG rotation freshness and host guards](formal-verification.md#cpu-profile-guards-and-rotation-freshness)
  for tracked edits, shape extrema and storage bounds (#920).
- [x] (173.03 → 173.02) [Bound EPG floating-point knot conversion](formal-verification.md#indirect-gathers-and-scatters)
  through the CPU clamp and signed conversion, including NaN and the
  largest admitted table endpoint (#923).
- [x] (173.03 → 173.02) [Verify the four-lane CPU pulse loop](formal-verification.md#cpu-epg-pulse-loop-control-flow)
  across all 50 branch edges, 13 pulse loads and 16 gathers (#928).
- [x] (173.03 → 173.02) [Verify the four-lane launch and B1 reads](formal-verification.md#cpu-epg-launch-arguments-and-b1-reads)
  through the OpenMP capture and reload under stated premises (#936).
- [x] (173.03 → 173.02) [Check exclusive full and masked signal writes](formal-verification.md#cpu-epg-signal-writes-across-vector-widths)
  for CPU EPG launches with four, eight and sixteen lanes.
- [x] (173.03 → 173.02) [Check static and stolen group assignments](formal-verification.md#cpu-epg-group-assignment-and-atomic-tickets)
  with Lean ticket bounds and a concurrent CPU runtime probe.
- [x] (173.03 → 173.02) [Verify projected forward profile writes](formal-verification.md#projected-cpu-epg-profile-writes)
  and guard empty CPU bases before dispatch and steady-state sizing.
- [x] (173.03 → 173.02) Verify [T1/T2 Jacobian writes](formal-verification.md#cpu-epg-jacobian-writes-for-t1-and-t2)
  at three widths with and without projection. Check both host argument packers.
- [x] (173.03 → 173.02) Verify [CPU derivative sets, physics indexing and accumulation](formal-verification.md#cpu-profile-ownership-across-calls),
  reverse signatures, input guards, output ownership and conflicting host calls.
  Check [upstream sizing and staged solver lifetimes](solver-access.md).
- [x] (412.04 → 412.05) [Compare the full reported set, executable ways and shortlists](scheduling-acceptance.md#cpu-coverage-at-equal-trial-budgets)
  on six CPU development grids at matched trial and workspace budgets
  (#915). Unavailable schedules have no assigned timing.
- [x] (412.04 → 412.05) [Separate timing scope and call grouping](scheduling-acceptance.md#four-worker-call-timing)
  using the same four finalists and independent public evaluation (#921).
- [x] (412.04 → 412.05) [Measure adaptive trials on GCC and Clang builds](scheduling-acceptance.md#adaptive-trials-across-cpu-builds)
  including projected payback at 100 and 1,000 applications (#926).
- [x] (412.04 → 412.05) [Measure the cost of switching plans](scheduling-acceptance.md#trial-payback-in-repeated-cpu-solves)
  at ten and 100 additional solves with retained public normals (#931).
- [x] (412.04 → 412.05) [Measure 1,000 additional solves](scheduling-acceptance.md#measuring-1000-additional-solves)
  and compare the earlier projection method with observed outcomes (#938).
- [x] (412.04 → 412.05) [Compare coil and pass ownership](scheduling-acceptance.md#cpu-work-distribution-on-matched-graphs)
  on the same transform graphs and recheck the four-worker result on
  new synthetic shapes (#941).
- [x] (412.04 → 412.05) [Measure worker waits and logical FFT traffic](scheduling-acceptance.md#worker-waits-and-fft-buffer-visits)
  separately on matched CPU graphs with clean controls (#944).
- [x] (412.04 → 412.05) [Separate FFT batching from worker ownership](scheduling-acceptance.md#fft-batching-and-ordered-cpu-writes)
  and compare spinning, parking and serial traversal with fixed output order.
- [x] (412.04 → 412.05) [Recheck serial traversal in complete CG solves](scheduling-acceptance.md#retained-cg-comparison)
  with two right-hand sides and independent iterates.
- [x] (412.04 → 412.05) [Test serial admission on fresh CPU shapes](cpu-serial-admission.md) including
  trial costs. Compare additional transformations under matched memory,
  build and binary costs.
- [x] (290.06 → 259.07) [Check singular periodic systems and gradient fits](periodic-poisson.md)
  before automatic admission. Verify whole-component masks, range
  compatibility and the chosen gauge against independent SVDs (#918).
- [x] (290.07 → 259.07) [Check bounded field splits and Schur recovery](field-split.md)
  before automatic admission. Keep the original objective and compare
  with unscaled CG at matched accuracy (#925).
- [x] (290.08 → 259.06) [Compare two-level and fine solves](screened-poisson.md#cpu-development-comparison)
  on masked face diffusion and check the original system (#930).
- [x] (290.01 → 290.04) [Compare square MRI systems with direct and SciPy solves](square-mri-solvers.md).
  Use explicit GMRES for eligible nonsymmetric equations. Reduce the tested
  Fourier constraint to CG (#936).
- [x] (290.09 → 259.07) [Bind one CPU program for restarted GMRES](square-mri-solvers.md#cpu-execution)
  and compare native execution with the previous loop and LSQR.
- [x] (290.09 → 259.07) [Compare converged GMRES data derivatives](square-mri-solvers.md#converged-right-hand-side-derivatives)
  with a direct inverse on fixed invertible CPU chains. The direct method
  won every request on this family. Keep GMRES explicit.
- [x] (290.09 → 259.07, 294.02) Differentiate converged CPU GMRES in
  [trainable gains and mixing](square-mri-solvers.md#trainable-gains-and-mixing) and data. Compare joint Hessian
  products and shared parameters with direct inverses and finite differences.
- [x] (290.09) [Check finite PCG derivatives](solver-execution.md) including the initial iterate, preconditioner and replay after mutation.
- [x] (259.07) Compare [additional square feedback systems](solver-planning.md#methods-kept-explicit). Keep GMRES explicit after iteration-limit and incompatible cases.
- [x] (287.01 → 287.02) [Lower channel routes and shared coefficients](local-sparse-contract.md#channel-routes-and-shared-coefficients)
  and compare CPU boundaries and both adjoints independently (#919).
- [x] (287.01 → 287.02) [Lower products of shifted fields](local-sparse-contract.md#products-of-two-local-samples)
  with mixed boundary conditions, three pullbacks and bundle replay (#924).
- [x] (287.01 → 287.02) [Lower decimated CPU stencils](local-sparse-contract.md#decimated-cpu-stencils)
  with boundary and adjoint checks and a one-level Haar bundle (#929).
- [x] (287.01 → 287.02) [Lower local polynomial expressions](local-sparse-contract.md#local-polynomial-expressions)
  and independently check all factor pullbacks, including tied inputs (#936).
- [x] (287.01 → 287.03) [Lower smooth robust responses](local-sparse-contract.md#smooth-robust-stencil-responses)
  on real and complex CPU stencil sums with checked boundary rules.
- [x] (287.01 → 287.02) [Mix polynomial degrees and route independent factor channels](local-sparse-contract.md#mixed-degrees-and-independent-factor-channels)
  through the CPU IR, generated adjoints and prebuilt bundles.
- [x] (287.01 → 287.02) Generate [bounded derivative bundles](local-sparse-contract.md#bounded-derivative-bundles)
  for independently omitted terms. Measure library size and mixed derivative cost.
- [x] (287.01 → 287.02) [Check nonlinear stages, generated derivatives and deployment costs](stencil-stages.md).

The live observer merged in #737 after the first campaign judgment.
Actual GPU execution, device memory peaks and asynchronous behavior need
hardware evidence. These dependencies do not delay the CPU checks.

## 1. Complete implementation and integration

### CPU implementation review

The CPU implementation has evidence for all 53 rows within the supported
paths below. **42** meet the original requirement in full. The other
**11** have a separate checked CPU scope and an open parent box.
Run `python tools/check_acceptance.py` to audit the original IDs, their
phase assignments and separate CPU decisions. It checks bookkeeping.
Use the linked tests to reproduce the evidence.

| Workstream | Full requirements | Additional CPU scope | What the open rows still need |
|---|---:|---|---|
| #294 | 2/3 | 02 | Device solver products and replay |
| #254 | 12/16 | 05, 07, 08, 14 | Device deployment, Tensor Core arithmetic and candidate checks |
| #259 | 9/9 | — | No remaining numbered implementation row |
| #290 | 9/9 | — | No remaining numbered implementation row |
| #287 | 5/7 | 02, 05 | Device AOT passes, tile resource costs and backend comparisons |
| #173 | 2/3 | 03 | Device concurrency and retirement. CPU correspondence is conditional on the specified program, access and storage contracts |
| #412 | 3/6 | 01, 02, 06 | Live device provenance, target integration and execution |

The [integrated examples](cpu-integration.md#1-connect-the-existing-implementations)
and the scoped results below apply to the documented operator families.
For example, the solver memory check traces actual CG image accesses.
It cannot certify arbitrary callbacks or every compiled program.
The CPU checklist makes no claim of an overall performance win.

The CPU tree at [#977](https://github.com/mcencini/mrlang/pull/977)
passed the following compiler-free checks after installation with the
development x86-64-v4 native libraries. The 333 precision checks exclude
five compiler-only cases. The access suite selects 69 host guard and
argument tests. These runs verified zero JIT compilations with
[the wheel checker](../../tools/check_solver_wheel.py).

```sh
python -I tools/check_solver_wheel.py              # 301 solver tests
python -I tools/check_solver_wheel.py --precision  # 333 precision tests
python -I tools/check_solver_wheel.py --access     # 69 access tests
```

A separate source run with JIT disabled passed 127 checks across
all seven issues. Run it from a CPU build with the kernels available.

```bash
MRLANG_JIT=0 MRLANG_WISDOM=0 OMP_NUM_THREADS=1 python -m pytest -q src/tests/test_{root_response,gauss_newton_steps,stationary_signal,tune_solve,stencil_steps,stencil_stages,subspace_precision,precision_defaults,retained_normal,retained_temporal,cpu_target,sense_slabs}.py
```

### Differentiation · [#294](https://github.com/mcencini/mrlang/issues/294) · [evidence](derivative-acceptance.md)

- [x] **294.01** M1. Compile requested nested JVPs, VJPs, Hessian products and mixed derivatives through supported compositions without default dense matrices.
  - [x] [Share compiled CPU signal products](signal-products.md) across contrast partitions, joint tissue and encoding perturbations and Hessian products.
  - [x] Reuse sparse structure, shared expressions, caches and derivative workspace in native passes with #289.
  - [x] Compose registered higher rules from #295 and reject missing rules with an actionable diagnostic.
- [ ] **294.02** M2. Distinguish finite-step derivatives from sensitivities of converged solutions throughout the solver stack.
  - [x] CPU scope. [Verify CPU finite and stationary responses](solver-responses.md) for smooth contractions, group IST and relative-ridge calibration, alongside the CG and Gauss–Newton checks. Card products remain open.
  - [x] [Differentiate converged CPU GMRES in the data](square-mri-solvers.md#converged-right-hand-side-derivatives) through fixed invertible products. Check the adjoint, tangent and quadratic Hessian against explicit Fourier solutions.
  - [x] [Differentiate non-Cartesian weights and bases](signal-equations.md#stationary-fits-with-non-cartesian-weights-and-bases) alongside trajectories and coil maps (#905).
  - [x] [Differentiate a stationary fit twice](signal-equations.md#mixed-second-responses-at-a-stationary-fit) and verify the detached product against independent 2D and 3D refits (#909).
  - [x] [Differentiate finite CPU SignalModel steps](gauss-newton-steps.md#finite-and-stationary-responses-with-non-cartesian-sense) in reverse mode through a trainable non-Cartesian acquisition (#914).
  - [x] Generalize higher implicit products through nonlinear, calibration, proximal and fixed-point solves with residual curvature and parameter dependence.
  - [x] Cover [finite proximal](solver-responses.md) and [nonlinear iterations](gauss-newton-steps.md), checkpointing, recomputation and the declared treatment of line searches and [adaptive steps](adaptive-stages.md) on CPU.
  - [ ] Device scope. Check finite and stationary products, checkpointing and branch treatment on a card.
  - [x] Exercise [refusal or explicit solution selection](solver-responses.md#evidence-and-boundaries) at rank loss, poor conditioning, changing active sets, nonunique roots and nonconvergence.
- [x] **294.03** M3. Carry the same derivative request through uncertainty, training, dynamics, partitioning, custom extensions, preconditioners and precision. Report coverage, assumptions, tolerances and fallback. Keep discrete, continuous and event sensitivities distinct.
  - [x] [Verify predictor curvature, correlated noise, event times, preconditioning and precision on one CPU representation](signal-products.md). Supports fixed event topology and explicit smooth readout rules.
  - [x] [Check reuse in training loss, uncertainty, discrete dynamics and preconditioned solves](signal-products.md).

### Precision · [#254](https://github.com/mcencini/mrlang/issues/254) · [evidence](precision-acceptance.md)

- [x] **254.01** M0. Represent logical, stored, arithmetic and accumulator types in IR with rounding, complex layout, scale granularity, range, overflow and saturation rules.
  - [x] [Lower typed shared operands to generated CPU products](precision-program.md).
- [x] **254.02** Audit existing implicit conversions and enforce the agreed storage defaults, explicit approximation budgets and user pins through every rewrite. Preserve rank, regularization and solver and NUFFT tolerances.
  - [x] [Check full storage with MRLANG_HALVES=0 and the default half-storage policy](precision-policy.md), including derivative and grouped Toeplitz paths. Check storage pins across batch expansion and GRAPPA folding (#977). The [#979 decision](https://github.com/mcencini/mrlang/pull/979) preserves default rounding without an error guarantee. The denoiser has its own dtype setting.
- [x] **254.03** Rank general IR alternatives using measured setup, conversion, scaling, arithmetic, reuse, metadata, temporary lifetimes, memory and device capabilities.
- [x] **254.04** Expose all four precision roles, approximation sites, choice reasons and fallbacks in the compiler plan.
- [ ] **254.05** Verify a bounded set of selected CPU and GPU AOT variants in a package that runs without the compiler.
  - [x] CPU scope. [Verify installed CPU precision paths](precision-acceptance.md#compiler-free-cpu-precision-deployment) without JIT or a compiler. GPU deployment remains open.
- [x] **254.06** M1. Lower matching and dictionary priors through common passes. Preserve complex correlation, normalization, amplitude, phase, ties and active-set derivatives.
  - [x] [Expose CPU refinement](dictionary-refined.md) through matching, projection, saved-label derivatives and accuracy-constrained automatic selection. [Deploy compact rows via common match and projection formulas](dictionary-deployment.md).
- [ ] **254.07** Compare exhaustive FP32, FP16, BF16 and scaled INT8 at fixed rank, including Tensor Core matching. Consider INT4 only with supporting evidence.
  - [x] CPU scope. [Compare four CPU formats at common rank](dictionary-arithmetic.md) and decide on INT4. GPU Tensor Core checks remain open.
- [ ] **254.08** Check hardware candidate selection and near-tie FP32 rescoring. Require conservative exclusion or exhaustive fallback for any exact guarantee. Measure approximate misses separately.
  - [x] CPU scope. [Compare eight-way rescoring with exhaustive fallback](dictionary-arithmetic.md) on near ties, measuring omitted winners and changed reductions separately. CPU evidence only.
- [x] **254.09** Bound dictionary search and refinement including originals, packed tables, scales, candidates, calibration, regeneration and transfers. Verify peak use without a voxel-by-atom score array.
  - [x] [Tile reference calibration](dictionary-calibration.md) when ordinary storage cannot fit. Compare live storage, peak RSS and the uncapped control.
  - [x] [Regenerate requested rows from borrowed atoms](dictionary-memory.md#refine-from-the-callers-atoms) and release rejected public dictionaries before trying compact storage. Verify all ten digests against the first driver.
  - [x] [Count live CPU arrays](dictionary-memory.md) under wide and tight budgets, including original rows and second scans. Measure calibration separately and report the net cost of refinement.
- [x] **254.11** M2. Fuse decoding and scaling into consumers. Compare FP16, BF16 and scaled INT8 with FP32, including heterogeneous ranges and group or block scales.
  - [x] [Stream uneven panels, fuse INT8 scaling and compare four formats](tiled-mix.md). General cost ranking remains under 254.03.
  - [x] Check split Jacobian workspace against live buffers and per-worker scratch at one, two and four CPU workers in `test_jacobian_precision.py` (#936).
  - [x] [Reduce duplicate Jacobian storage under an explicit cap](jacobian-precision.md#regenerating-a-compact-matrix-in-tiles) and charge the live buffer (#904).
  - [x] [Stream tight-cap setup and measure conversion and peak tensor allocations](jacobian-precision.md#setup-and-execution-peaks) separately for setup and execution (#910).
  - [x] [Bound simultaneous copies for late tiling and exact BF16 references](jacobian-precision.md#encoding-costs-and-matrix-reuse) on eligible grids. Include Linux process high-water marks alongside tensor peaks (#913).
  - [x] [Rank generated alternatives including setup, workspace and reuse](precision-program.md).
- [x] **254.12** Check forward, adjoint, normal and derivative consistency across formats, including Toeplitz error, Hermitian and positivity guards and fallback.
  - [x] [Check the paired map, derivative and normal bounds](tiled-mix.md) and reject unsafe Toeplitz replacements on independent fixtures.
- [ ] **254.14** M3. Compare justified native low-precision arithmetic with higher-precision reductions on dictionary, subspace, calibration or dense local work. Leave sensitive operations at adequate precision.
  - [x] CPU scope. [Compare native BF16 accumulation into FP32](subspace-arithmetic.md) on three temporal subspaces. Retain FP32. Tensor Core measurements remain open.
- [x] **254.15** Use conditioning, residuals and cost to adapt precision in eligible ADMM, FISTA and nonlinear steps. Preserve or explicitly renegotiate numerical and derivative contracts.
  - [x] [Check adaptive proximal steps and Look-Locker fits](adaptive-stages.md), keeping stationary derivatives on the original equation.
- [x] **254.17** M4. Select storage, arithmetic and accumulation jointly with fusion, layout and scheduling under whole-program accuracy, memory and device constraints.
  - [x] [Select layout, storage, arithmetic and accumulation together](subspace-program.md) for eligible CPU temporal programs. Check drift against the trusted example.
- [x] **254.18** Propagate error through supported compositions to requested outputs. Distinguish certified, empirical and unsupported estimates, including nonlinear bias and #230 sensitivities.
  - [x] [Propagate fixed-map error to data, loss and correlated noise](precision-propagation.md).
- [x] **254.19** Expose one accuracy policy and a report of legality, budget use, estimated errors, refusals and actual recovery for the complete program.
  - [x] [Check measured recovery through the tuned plan](precision-propagation.md).

### Solver selection · [#259](https://github.com/mcencini/mrlang/issues/259) · [evidence](solver-acceptance.md)

- [x] **259.01** M0. Extend the opt-in problem description to supported objectives, constraints, priors, known and fitted parameters, derivative intent and certified structure. Preserve unknown properties.
  - [x] [Describe supported mathematics, parameters and unknowns](solver-planning.md#admission) before execution.
- [x] **259.02** Lock formulation, algorithm, preconditioner, stopping, precision, partition and replay independently. Test explicit, custom and unrolled programs and refusal of invalid pins.
  - [x] [Check explicit controls, exact panels and replay](solver-planning.md#control-and-replay), including derivatives and invalid requests.
- [x] **259.03** M1. Infer valid diagonal, block, Cartesian alias and batch separations. Compare small direct and iterative solves including preprocessing. Reject coupled splits.
  - [x] [Evidence](solver-decisions.md#structural-checks-and-reconstruction-error) — Compare diagonal, batched block and alias solves with CG, including factorization and memory. Refuse coupled splits.
- [x] **259.04** Check variable projection and Schur elimination against coupled references, including invertibility, constraints, recovered variables and differentiation.
  - [x] [Check amplitude recovery and coupled elimination](elimination-decisions.md) against complex128 and constrained solves. Keep unverified spatial reductions out of automatic selection.
- [x] **259.05** Lower equivalent formulations through general normal, axis and packed rules. Preserve conditioning and solution correspondence without global dense normals.
  - [x] [Lower packed Hermitian blocks](packed-solve.md) with arbitrary mixing axes, verified unitary factors, original residuals, implicit derivatives and bounded local expansion. Refuse divergent broadcast weights and global expansion.
- [x] **259.06** M2. Select among no preconditioner, diagonal, block, circulant and justified low-rank or coarse options using setup, memory, spectral evidence and original residuals.
  - [x] [Compare circulant selection with plain Krylov solves](preconditioner-selection.md), including setup, directional screening, residuals, losing cases and the decision on low rank.
  - [x] [Select plain or preconditioned CG for masked diffusion](screened-poisson.md#selection-and-cost) under a workspace cap and verify the residual after rounding (#930).
  - [x] [Compare plain CG, independent field splits and Schur elimination](field-split.md#selection-and-memory) on eligible fixed Cartesian mixtures, including trial cost, explicit pins and plan replay (#925).
- [x] **259.07** Admit only compatible direct, iterative, proximal, projection and coarse methods in auto mode. Require explicit choices for unsupported or ambiguous nonconvex semantics.
  - [x] [Admit compatible methods and keep others explicit](solver-planning.md#methods-kept-explicit), including proximal, variable projection, finite and square programs.
  - [x] Admit only compatible direct Fourier solves for [fixed periodic gradient problems](periodic-poisson.md) and reject unsupported pins (#918).
- [x] **259.08** Price setup amortization, convergence uncertainty, derivative work, movement and total memory at matched accuracy. Bound and explain retries.
  - [x] [Skip 56 likely failed single attempts](echo-selection.md#avoiding-repeated-precision-failures) without removing numerical checks. See [whole-process memory and movement pricing](solver-workload.md).
- [x] **259.09** M3. Provide a pre-execution recommendation, overrides and replay across primal and derivative plans. Report eliminations, assumptions, stopping status and fallback.
  - [x] [Inspect the proposed method and derivative panels](solver-planning.md) before solving. Check rejections, stopping and locked replay.

### Numerical methods · [#290](https://github.com/mcencini/mrlang/issues/290) · [evidence](solver-acceptance.md)

- [x] **290.01** M0. Map remaining rectangular, deficient, indefinite, nonsymmetric and changing-preconditioner workloads to current solvers, tapes and independent references.
  - [x] [Audit MRI systems, tape semantics and references](square-mri-solvers.md#which-equation-is-being-solved) including fixed versus changing preconditioners (#936).
- [x] **290.02** Specify applicability, real and complex pairings, residual and constraint tests, fixed or flexible preconditioners and failure status. Require evidence for symmetry and definiteness.
  - [x] [Evidence](solver-decisions.md#admission-and-failure) — Specify operator, pairing, positivity, preconditioner, stopping and failure contracts for the admitted equations.
- [x] **290.04** M1. Decide from measured workloads whether MINRES and restarted GMRES or flexible GMRES are warranted. For admitted methods bound storage, enforce metric and preconditioner rules, test orthogonalization, breakdown and true residuals.
  - [x] [Bound explicit restarted CPU GMRES](square-mri-solvers.md#explicit-restarted-gmres) and check breakdown and true residuals. [Defer MINRES and flexible GMRES](square-mri-solvers.md#indefinite-hard-constraints) for these workloads based on reduction to CG and fixed preconditioning (#936).
- [x] **290.05** Use #258 topology and reduction profiles to decide whether pipelining is justified. If so, test stability and residual replacement as an explicit algorithm.
  - [x] [Evidence](solver-decisions.md#communication-decision) — Decline pipelining for replicated image vectors after counting Gloo collectives. Revisit for distributed Krylov vectors.
- [x] **290.06** M2. Expose null spaces, range compatibility and explicit mean-zero, minimum-norm or constrained gauges. Exercise singular and incompatible right-hand sides without silent projection.
  - [x] [Certify the null space from active axes and whole-component masks](periodic-poisson.md) for systems and rank-deficient gradient fits. Check range before inversion and the gauge and original residual on return (#918).
- [x] **290.07** Implement bounded field-split and Schur preconditioners with checked coupling and recovery. Keep the fine objective intact.
  - [x] [Recover coupled fields](field-split.md#coupling-and-recovery) with bounded tiled setup, native CG and a residual check on the original damped problem (#925).
- [x] **290.08** Evaluate mask- and boundary-aware transfer, smoothing and coarse correction on eligible problems. Verify convergence against the fine system.
  - [x] [Check connected aggregates and symmetric smoothing](screened-poisson.md) on fixed 2D face operators with positive shift and periodic or closed boundaries (#930).
- [x] **290.09** M3. Integrate native tapes, fused vectors, basis memory, precision and communication. Check converged and exposed finite-step derivatives including preconditioner dependence.
  - [x] [Check native bindings, solver state and derivatives](solver-execution.md) including invalidation and two-rank reductions.
  - [x] [Guard the implicit GMRES contract](square-mri-solvers.md#converged-right-hand-side-derivatives) with tiled rank checks, saved weight versions and independent convergence checks for each solve.
  - [x] [Run explicit restarted GMRES on one CPU operator program](square-mri-solvers.md#cpu-execution) with caller-owned basis storage and a checked residual on the returned iterate.
- [x] **290.10** Expose explicit methods and legal #259 choices, with #260 sharing where compatible. Report breakdown, restart, gauge, work, memory and refusal reasons.
  - [x] [Project onto prior solutions on explicit request](mix-acquisitions.md#explicit-recycled-cg) and report the active preconditioner, basis actions, work, bytes and residuals. Preserve independent iterative pins.

### Stencils and mechanics · [#287](https://github.com/mcencini/mrlang/issues/287) · [evidence](mechanics-acceptance.md)

- [x] **287.01** M0. Complete the common local IR across differences, convolution, wavelets and learned priors. Encode offsets, channels, varying coefficients, boundaries, masks, spacing, nonlinear expressions and reach.
  - [x] [Represent omitted factors and independent channels](local-sparse-contract.md#mixed-degrees-and-independent-factor-channels) in CPU stencil terms, including derivative masks and malformed IR refusal.
  - [x] [Route channels and share coefficient slots](local-sparse-contract.md#channel-routes-and-shared-coefficients) in static local terms (#919).
- [ ] **287.02** M1. Generate CPU and GPU AOT passes for general 2D and 3D stencils, arbitrary offsets, derivatives and Laplacians. Reuse compatible libraries.
  - [x] CPU scope. [Generate strided CPU gathers](local-sparse-contract.md#decimated-cpu-stencils) on 2D and 3D grids and replay odd Haar bands with JIT disabled (#929).
  - [x] Generate CPU gathers for routed field and coefficient adjoints, including prebuilt bundle replay with JIT disabled (#919).
  - [x] [Generate the same stencils for a card](local-sparse-contract.md#stencils-on-a-card), with every adjoint, and check them on an emulated card and with NVIDIA's assembler.
  - [ ] Device scope. Run them on a card and record time and peak memory.
  - [x] [Generate products of two samples](local-sparse-contract.md#products-of-two-local-samples) and all three CPU adjoints. Compare quadratic fields, mixed derivatives and prebuilt forms (#924).
- [x] **287.03** Generate race-free adjoints with boundary multiplicities, nonlinear and coefficient derivatives, weighted normals and linearizations without avoidable intermediates.
  - [x] [Check generated real and complex responses and adjoints](stencil-stages.md).
  - [x] [Check real and complex pseudo-Huber derivatives](local-sparse-contract.md#smooth-robust-stencil-responses), including prebuilt CPU bundles with JIT disabled.
  - [x] [Check four-field polynomials](local-sparse-contract.md#local-polynomial-expressions), tied cubic higher derivatives and JIT-off bundle replay (#936).
  - [x] Verify the decimated transpose with clamped and periodic preimages, routed products and coarse coefficients (#929).
- [x] **287.04** Integrate TV, TGV and other eligible priors and solver steps. Retain independent comparisons with existing implementations.
  - [x] [Compare TV, packed TGV, wavelets and learned filters](stencil-adapters.md) and retain optimized defaults.
- [ ] **287.05** M2. Propagate reach, fuse and tile with halos. Price overlap, layout, traffic, cache, shared memory and registers. Compare direct, separable and transform routes only for equivalent operators.
  - [x] CPU scope. [Fuse periodic taps, plan routed tiles and reduce energy](stencil-stages.md#composing-periodic-taps). Device shared memory remains open.
  - [x] [Plan repeated scalar CPU stencils and tiled energy](stencil-planning.md). Compare direct, separable and FFT routes. Broader native fusion remains open.
  - [x] [Take several steps in one launch](stencil-planning.md#several-steps-in-one-launch-on-a-card) on a card, halos in shared memory, tile and depth by a formula. Checked on an emulated card.
  - [ ] Device scope. Run it on a card, compare its time and peak memory with a launch for each step, and correct the formula.
- [x] **287.06** Validate #258 halo exchange, ownership, synchronization and time blocking without changing the update order or treating coupled tiles as independent solves.
  - [x] [Exchange owned rows and transpose their communication](stencil-halos.md) for finite CPU Jacobi updates. Check blocking and preserve ordering.
- [x] **287.07** Integrate memory, solver and derivative planning with reach, legality, tiling and fallback diagnostics and explicit scheduling controls.
  - [x] [Expose reach, legal schedules, fallback, memory after solver reservations and derivative checks](stencil-planning.md).

### Compiler verification · [#173](https://github.com/mcencini/mrlang/issues/173) · [evidence](verification-acceptance.md)

- [x] **173.01** Extend exact rewrite correspondence outside the normal rules to remaining gather, scatter, basis, map, sparse and local passes with checked premises.
  - [x] [Compare signed routed terms from lowered CPU loops with Lean](formal-verification.md#exact-routed-stencil-products-from-the-compiler). This checks the prototype and six emitted examples. Later planner transformations still need guard checks per application.
- [x] **173.02** Attach theorem identifiers and guard certificates to MLIR rewrites. Evaluate MLIR hooks, SMT for shape, alias and index checks and Alive2 for supported LLVM fragments. Document trust boundaries.
  - [x] [Replay theorem and guard certificates at the Gram pass](gram-certificates.md) and evaluate MLIR verification, Z3 and Alive2 with negative controls.
- [ ] **173.03** Establish memory and concurrency correspondence for emitted programs and schedules.
  - [x] [Verify exclusive CPU stencil stores](formal-verification.md#parallel-access-to-buffered-stencil-operands) and [reject profile buffer collisions](formal-verification.md#cpu-epg-jacobian-writes-for-t1-and-t2) while retaining legal padded interleaving.
  - [x] [Bound projection rows and private scratch](formal-verification.md#projected-cpu-epg-profile-writes) for the phased CPU profile worker at three widths. Test public empty projections and zero Jacobians.
  - [x] [Prove disjoint atomic tickets](formal-verification.md#cpu-epg-group-assignment-and-atomic-tickets) under explicit team and counter assumptions. Check actual fork and dispatch with simultaneous workers.
  - [x] [Prove coverage and exclusive signal writes](formal-verification.md#cpu-epg-signal-writes-across-vector-widths) for three CPU vector widths and test 59 tail and full lengths with Clang.
  - [x] [Verify routing of 84 ABI words and the voxel count](formal-verification.md#cpu-epg-launch-arguments-and-b1-reads) and inspect concrete native and ctypes launch packets (#936).
  - [x] [Prove pulse row and profile bounds](formal-verification.md#cpu-epg-pulse-loop-control-flow) for the four-lane CPU worker under the stated descriptor and conversion assumptions (#928).
  - [x] [Verify EPG profile gathers and a disjoint scatter fixture](formal-verification.md#indirect-gathers-and-scatters) in LLVM 18 (#906).
  - [x] [Check the EPG profile shape, descriptors and knot inputs](formal-verification.md#indirect-gathers-and-scatters) before generated CPU forward and reverse launches (#911).
  - [x] [Validate native CPU profile loads](formal-verification.md#handwritten-cpu-profile-gathers) in repeats and sequence adjoints. Prove the shared gather bound under the stated input premises (#916).
  - [x] [Check the integer guard expressions and prove storage bounds](formal-verification.md#cpu-profile-guards-and-rotation-freshness) for gathered profiles and rotation rows. Invalidate stale CPU artifacts on tracked edits (#920).
  - [x] [Check the EPG knot clamp and index conversion](formal-verification.md#indirect-gathers-and-scatters) in LLVM and Lean through 2²⁸ bins under the stated floating-point assumptions (#923).
  - [x] Cover [CPU profile access and concurrent calls](formal-verification.md#cpu-profile-ownership-across-calls). Reject invalid sample indices, check worker ownership and atomic reservations, and require callers to exclude external writes.
  - [x] CPU scope. Check [all logical field combinations](solver-access.md#logical-field-coverage) and connect solver last use, host staging, borrowed buffers, reuse and aliases to [complete image arena traces for the CPU CG fixtures](solver-access.md#solver-lifetimes-and-machine-accesses).
  - [x] Reconcile the vector and mask certificate mismatch seen in [Ubuntu CI](https://github.com/mcencini/mrlang/actions/runs/52950738760/job/163954316207) with the exact emitted instructions.
  - [x] Check [CPU byte arithmetic, alignment, capacity, headroom and rejection paths](solver-access.md#optimized-byte-checks) through production optimization and machine code.
  - [ ] Device scope. Validate device lowering, concurrent ownership, barriers, atomics, stream visibility and asynchronous retirement against actual execution.

### Scheduling · [#412](https://github.com/mcencini/mrlang/issues/412) · [evidence](scheduling-acceptance.md)

- [ ] **412.01** S1. Reconcile plan identity, transformations, refusal evidence, costs, choices and cache provenance with execution.
  - [x] [Replay ordered CPU finalists](scheduling-acceptance.md#replay-the-actual-finalists) and check cache provenance on one and four workers with the draft producer.
  - [x] CPU scope. [Integrate the observer and ordered finalists](scheduling-acceptance.md#production-trace-integration) and verify CPU cache hits across restarts (#737).
  - [ ] Device scope. Check the actual library and per-launch symbols, registers, stack and shared memory on a development device. Retain missing facts as unknown.
- [ ] **412.02** S2. Complete CPU and CUDA target queries and cost integration. Invalidate cached evidence on changes to architecture, compiler, flags, driver, runtime, variant or calibration.
  - [x] CPU scope. [Qualify host calibration and trial choices by CPU context](cpu-serial-admission.md#which-cpu-can-reuse-a-trial). CUDA remains separate.
- [x] **412.03** S3. Connect versioned resource diagnostics to build feedback across supported toolchains.
  - [x] [Check exact and maximum block dimensions](scheduling-acceptance.md#cuda-126-block-dimensions) with an offline CUDA 12.6 compiler fixture (#903).
  - [x] [Compare CPU stack and offline CUDA resource cliffs](scheduling-acceptance.md#compile-only-build-feedback) with GCC 14.2, Clang 18.1 and CUDA 12.6 for sm_80 and sm_86 (#908). Keep static counters separate from measured traffic.
- [x] **412.04** S4. Enumerate legal fusion, ownership, reduction, tiling, storage, recomputation, specialization, vectorization and unrolling alternatives, including mixed slab execution. Deduplicate and test bounded search against exhaustive small spaces and resource cliffs.
  - [x] [Execute mixed slab schedules and enumerate compiler choices](cpu-serial-admission.md#executable-search-space) with independent storage decisions and package limits.
  - [x] [Check mixed CPU slabs with stored and regenerated maps](cpu-serial-admission.md#mixing-passes-and-kernels-by-slab).
  - [x] [Force and validate all 156 runnable choices](scheduling-acceptance.md#cpu-coverage-at-equal-trial-budgets) in 24 synthetic runs and distinguish screening from final choice loss (#915).
- [x] **412.05** S5. Compare calibrated, diverse and pruned portfolios at equal build, binary, startup, workspace and trial budgets. Perturb calibration and preserve a legal fallback.
  - [x] [Replay all ten portfolios with shared build and memory costs](cpu-serial-admission.md#matched-resource-and-search-budgets) and nine calibration settings.
  - [x] [Separate FFT buffer visits and worker waits](scheduling-acceptance.md#worker-waits-and-fft-buffer-visits) across two compilers and two affinity settings (#944).
  - [x] [Measure work distribution](scheduling-acceptance.md#four-worker-recheck) on two CPU builds with full trial costs. Keep the formula choice after the unstable 2D result (#941).
  - [x] [Check the 1,000-solve forecast](scheduling-acceptance.md#measuring-1000-additional-solves) against measured totals on both CPU builds, separating wins with and without a changed plan (#938).
  - [x] [Test a reuse threshold on complete CG solves](scheduling-acceptance.md#trial-payback-in-repeated-cpu-solves) across two CPU builds. It did not improve aggregate cost at either measured horizon (#931).
  - [x] [Compare cost ranking and greedy and exhaustive feature coverage](scheduling-acceptance.md#three-name-comparison) over 408 fallback-preserving subsets in one CPU build (#915).
  - [x] [Compare internal and public CPU calls](scheduling-acceptance.md#four-worker-call-timing) at matched call counts. Neither grouping nor entry point consistently explained the observed losses (#921).
  - [x] [Compare adaptive trial targets on two CPU builds](scheduling-acceptance.md#adaptive-trials-across-cpu-builds) with minimum and median selection on the same samples. Record costs and projected payback (#926).
- [ ] **412.06** S6. Verify CPU and CUDA lowering, packaging, runtime, calibration, numerics and performance separately. Record hardware gaps and track AMD and Metal in #590.
  - [x] CPU scope. [Verify host deployment, compilation, timing and retained solves](cpu-serial-admission.md). No device claims.

## 2. Validate complete programs

The supported paths have **12/12** CPU evaluations and **8/12** full
evaluations. The four remaining cross-target rows are 294.04, 173.04,
173.05 and 412.07. All five shared checks have separate host evidence.

The [five CPU comparisons](cpu-integration.md#2-compare-complete-programs)
are available as development evidence. Use the same objectives, operator
conventions, tolerances and memory allowances across alternatives. Record
negative results. Each item below links back by issue number to phase 1.

- [ ] **294.04** M4. Verify an MRI estimation pipeline through signal, acquisition and solver with independent high-precision references, finite differences across step sizes, adjoints, mixed products and justified Hessian symmetry. Compare finite and converged solutions separately, including shared parameters, calibration, discontinuities and refusal cases. Report derivative counts, scaling, time and memory on CPU and A40.
  - [x] CPU scope. [Measure gradients and both Hessian columns](phase-response.md#independent-checks) against independent finite and implicit references. Device runs remain open.
- [x] **254.10** M1. Run realistic 3D MRF or subspace reconstruction with the #150 dictionary workloads under unrestricted and tight budgets, including preprocessing, final fitting and projection in the loop.
  - [x] [Measure 39 quantitative reconstructions](volume-mrf.md) with the #150 dictionaries, iterative projections and final tissue fitting.
- [x] **254.13** M2. Check phase, quantitative outputs and model sensitivity on Cartesian, non-Cartesian, subspace and off-resonance compositions. Use known truth, multiple SNRs and raw data where available. Report bias, RMSE, complex errors, residuals and convergence.
  - [x] [Compare phase and quantitative output drift](phase-response.md) on 32 matched pairs with two noise levels and four acquisition families.
- [x] **254.16** M3. Check implicit gradients and dictionary active sets. Verify deterministic recovery on divergence, cancellation, near-singularity, underflow, overflow and unsupported hardware.
  - [x] [Verify CPU recovery, label transitions and implicit derivatives](precision-recovery.md), including repeated rejected updates and a failed rescue.
- [x] **254.20** M4. Compare automatic precision against the best fixed alternatives at matched accuracy and measured peak memory on complete MRI programs including quantitative reconstruction. Identify whether any substantial workload improves in time or peak memory.
  - [x] [Compare automatic and eligible fixed plans](volume-mrf.md) on MRF and Cartesian SENSE at both allowances. No general improvement was established.
- [x] **259.10** M3. Compare manual, pinned, custom and automatic choices for regular Cartesian, realistic non-Cartesian or subspace quantitative, and eligible nonlinear joint fitting problems. Include poor conditioning and default wins. Verify solution recovery and gradients.
  - [x] [Compare complete MRI programs](solver-planning.md#imaging-comparisons) and [84 joint fits](echo-selection.md) against independent references, including poor conditioning and faster custom choices.
- [x] **290.03** M0. Prioritize a small set of methods from measured scientific benefit, established implementations, license compatibility and deployment cost. Record why alternatives were retained or declined.
  - [x] [Evidence](solver-decisions.md#methods-retained-and-declined) — Record workload, library and deployment decisions for the retained and declined methods.
- [x] **290.11** M3. Compare ill-conditioned rectangular, eligible indefinite or coupled block and masked elliptic cases against small FP64 direct or SVD references, trusted external solvers and the strongest current path. Report true residuals, application counts and ordinary CG or circulant wins.
  - [x] [Evidence](solver-decisions.md#structural-checks-and-reconstruction-error) — Compare ill-conditioned SENSE, coupled fields, constrained recovery and masked diffusion with independent SVD, direct and SciPy solves.
- [x] **287.08** M3. Benchmark general local operators in realistic MRI applications against current primitives and optimized stencil or library paths. Vary grids, radii, coefficients, masks and compositions. Report programmability, halo and intermediate bytes, time and memory. Check manufactured solutions separately from discrete equivalence.
  - [x] [Compare 21 full CPU reconstructions](stencil-mri.md) including library convolution, FFT, tiled and automatic choices.
- [ ] **173.04** Bound precision, reduction order, library and NUFFT error separately from exact proofs. Verify CPU and device sums, packed ranges, approximation guards and gradients at unchanged tolerances.
  - [x] CPU scope. [Check Fourier, NUFFT, reduction and ridge errors](cpu-numerical-audit.md#fourier-and-reconstruction-error) at fixed tolerances. Device arithmetic remains open.
- [ ] **173.05** Connect #230 estimator, tangent, adjoint, calibration and fixed-point identities to implementation, source partitioning and backend arithmetic. Check conditional assumptions and independent references.
  - [x] CPU scope. [Verify source partitions](cpu-numerical-audit.md#source-and-partition-correspondence), finite moments, coupled fixed-point responses and calibration. Device correspondence remains open.
- [ ] **412.07** S7. Complete the independent #151 host and A40 evaluation under the agreed protocol.
  - [x] [Replay one repaired-choice development start](scheduling-acceptance.md#repaired-choice-on-one-development-start). Count all 248 primary hits, 184 with zero allowance and 246 at 1% sensitivity. Keep the aggregate open.
  - [x] CPU scope. [Measure fresh trials and independent full solves](host-solve-audit.md) across the entire runnable small space, including accuracy, adjoints, time, process peaks and packaging.
  - [ ] Device scope. Report correctness, adjoints, whole solves and measured peaks. Compare a tractable exhaustive subset, top-k coverage, median and tail losses, randomized repeated timings, spread, build, size and first use.
  - [x] Record the [independent campaign judgment](https://github.com/mcencini/mrlang/issues/412#issuecomment-8252435771). Candidate `e74adb02` failed acceptance with 238 of 248 hits. The result stands. No evaluation inputs or rows are used for CPU development.

### CPU evidence for the evaluations

- [x] (294.04) [Separate finite and stationary responses](derivative-acceptance.md#comparing-the-requested-derivative-targets) for the Cartesian echo example and check the new [non-Cartesian stationary product](signal-equations.md#mixed-second-responses-at-a-stationary-fit) against independent refits.
- [x] (254.20) [Reproduce the two four-coil development grids](jacobian-precision.md#setup-and-execution-peaks) and check the residual under the same execution cap.
- [x] (294.04) [Compare two and six finite updates with a stationary solution](gauss-newton-steps.md#cpu-comparison-on-a-common-objective) on one common noisy non-Cartesian problem (#914).
- [x] (254.20) [Compare one and eight uses](jacobian-precision.md#encoding-costs-and-matrix-reuse) with identical normal products and independent step residuals (#913).
- [x] (294.04, 254.20) Compare [whole estimation pipelines and derivatives](phase-response.md) and [quantitative reconstruction and projection pullbacks](volume-mrf.md) with synchronous CPU timings and peak RSS under both budgets.
- [x] (290.11) [Check masked periodic systems and deficient fits against FP64 pseudoinverses](periodic-poisson.md#reproduce-the-checks) and a 96 × 128 manufactured image with the public normal (#918).
- [x] (259.10, 290.11) [Check coupled field recovery against a small complex128 DFT](field-split.md#development-evidence) and compare with ordinary CG at three grid sizes. Include the two smaller plain-CG wins (#925).
- [x] (259.10, 290.11) [Compare two shifts on a noisy masked image](screened-poisson.md#cpu-development-comparison) including setup, fine products, planned bytes and the plain CG win (#930).
- [x] (290.03, 290.11) [Compare fixed-point coil completion and hard Fourier constraints](square-mri-solvers.md) with complex128 and SciPy references. Report the LSQR time and memory win despite more products (#936).
- [x] (290.11) [Compare native and prior GMRES, LSQR and LSMR](square-mri-solvers.md#nonsymmetric-coil-consistency) on the same two calibrated equations. Include GMRES's larger workspace.
- [x] (294.04, 290.11) [Measure CPU GMRES primal, forward, reverse and Hessian requests](square-mri-solvers.md#converged-right-hand-side-derivatives) against a direct complex128 solve at two grid sizes.
- [x] (294.04, 290.11) Check the joint Hessian product for [trainable gains and mixing](square-mri-solvers.md#trainable-gains-and-mixing) against complex128 on two grids, including solve counts and modeled state.
- [x] (290.03, 290.11) [Decide which methods earned inclusion](solver-decisions.md#methods-retained-and-declined) and document the independent CPU comparisons.
- [x] (259.10) Compare manual, pinned and automatic choices on complete CPU programs, including [nonlinear joint fitting and derivative costs](echo-selection.md).
- [x] (287.08) [Measure halo, intermediate storage and process peaks](stencil-mri.md) in masked CPU reconstructions, with separate continuum convergence tests.
- [x] (173.04–05) [Check CPU numerical and uncertainty bounds against the implementation](cpu-numerical-audit.md).
- [x] (412.07) Record the [independent host evaluation](host-solve-audit.md) with a fresh decision before measuring each alternative. The final fresh-case campaign is A40-only.

### Shared evidence required by the parents

These cross-checks apply to the relevant numbered rows above. Link one
report to all affected requirements. They are not additional features.

- [ ] Check the actual transformation guards against #173 proofs or independent certificates for derivative rules, precision error bounds, candidate exclusion, solver applicability, gauges, block recovery, stencils, boundaries and halo equivalence. Keep safety decisions outside lossy reduction without conservative guarantees.
  - [x] CPU scope. [Compare implementation guards with dense references and adjacent refusal cases](cpu-guard-correspondence.md).
- [ ] Run fresh independent real and complex development regressions for supported APIs, including small or odd shapes, random compositions, layout, training, gradients, full solves, failure paths and pinned choices.
  - [x] CPU scope. [Check 17 new real and complex API cases](fresh-cpu-regressions.md) with JIT disabled.
- [ ] Report synchronized cold and warm times and measured peak host and device memory under unrestricted and tight budgets on CPU and A40. Include setup, metadata, copies, scratch, transfers, communication and iteration counts. Keep planned tensor bytes separate from measured peaks.
  - [x] CPU scope. [Measure cold and warm reconstructions](volume-mrf.md), [derivative costs](phase-response.md) and [solver peaks](solver-peaks.md). Process peaks include setup and live buffers. Device transfers are outside the host runs.
- [ ] Test actual multi-device and peer or host-staged execution where available. Record unavailable targets and limitations explicitly, including optional scanner hardware.
  - [x] CPU scope. [Exercise two Gloo ranks and halo exchange](stencil-halos.md#cpu-checks) and [count CPU solver communication](solver-decisions.md#communication-decision). Loopback only. No physical device pair, peer link or scanner was available.
- [ ] Check AOT package deployment with native C++ or MLIR planning and kernels and no required end-user compiler. Record tested revision, environment, commands, thresholds and known exclusions for each parent.
  - [x] CPU scope. [Check isolated installed solver, precision and access suites](solver-delivery.md#installed-execution) with the #977 counts and exclusions above. [Replay the generic lines bundle](host-solve-audit.md#reproduction) without a compiler. Coverage applies only to the named builds and families.

## 3. Review evidence and close the seven parents

Record the CPU decision separately from the whole-issue decision.
A CPU review covers the corresponding phase 1 and 2 rows, including
the applicable shared checks, reproducible commands, limits and negative
results. Hardware observations remain separate. All seven CPU reviews cover
the original 65 requirements on the stated domains. The broader
[#151 architecture work](https://github.com/mcencini/mrlang/issues/151)
includes native application of layout decisions and whole-program
lowering outside this baseline. These reviews do not close that work.

- [x] CPU review for #294 [differential products and solver semantics](derivative-acceptance.md#cpu-review)
- [x] CPU review for #254 [storage, arithmetic and error budgets](precision-acceptance.md#cpu-review)
- [x] CPU review for #259 [selection, locks and replay](solver-workload.md#cpu-selection-review)
- [x] CPU review for #290 [solver applicability and recovery](solver-delivery.md), including installed execution and [matched peak measurements](solver-peaks.md).
- [x] CPU review for #287 [local rules and deployment](mechanics-acceptance.md#cpu-review)
- [x] CPU review for #173 [proof coverage and runtime correspondence](cpu-numerical-audit.md#cpu-review)
- [x] CPU review for #412 [host planning, resources and evaluation](scheduling-acceptance.md#cpu-review)

### Parent decisions

- [x] Inventory the existing CPU evidence and the agreed scope decisions in the [parent reviews](cpu-integration.md#remaining-requirements).
- [x] Map all 65 open parent boxes to the fixed baseline above. Implementation has 53 and evaluation has 12. Nested steps and shared checks do not change these counts.
- [ ] Close [#294](https://github.com/mcencini/mrlang/issues/294) after the independently validated composed pipeline supports explicit finite and converged derivative contracts.
- [ ] Close [#254](https://github.com/mcencini/mrlang/issues/254) after composable storage and arithmetic policies have guarded accuracy and fallback plus measured benefit on substantial workloads.
- [ ] Close [#259](https://github.com/mcencini/mrlang/issues/259) after opt-in selection shows a practical advantage and explicit choices, custom steps, locks and replay remain available.
- [ ] Close [#290](https://github.com/mcencini/mrlang/issues/290) after validated methods broaden the supported systems and preserve user-specified mathematics and algorithms.
  - [ ] Verify on-device behavior of the [native solver choices](https://github.com/mcencini/mrlang/pull/854) with synchronized A40 measurements and report multi-device coverage or limits.
- [ ] Close [#287](https://github.com/mcencini/mrlang/issues/287) after reusable local rules deliver correct derivatives, compositional fusion, memory-aware execution and measured MRI benefit.
- [ ] Close [#173](https://github.com/mcencini/mrlang/issues/173) after the agreed proof obligations, compiler correspondence, numerical boundaries and deployment checks are documented and verified.
- [ ] Close [#412](https://github.com/mcencini/mrlang/issues/412) after S1–S7 have linked integration and independent acceptance evidence within the agreed hardware scope.
