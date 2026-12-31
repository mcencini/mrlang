# Precision acceptance review for [#254](https://github.com/mcencini/mrlang/issues/254)

**Keep the parent open.** At b8147966 the CPU implementation supports
bounded coefficient rounding, compact dictionary projection and verified
mixed-precision corrections for specific problems. The general compiler
and hardware acceptance criteria remain open. The original milestone and
short requirement names below identify the tracker rows independently of
later insertions. “Met” applies to the explicit CPU domain in that row.
“Partial” leaves the original requirement open.

## Reproduce the CPU checks

Use a development checkout with native CPU lines, solvers and formula
support and set `MRLANG_OPT` to a built compiler for the lowering tests.
From the repository root in Bash, with one CPU worker, run the following.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0
python -m pytest -q src/tests/test_precision_cancellation.py \
  src/tests/test_{adaptive_cg,adaptive_grad,adaptive_pcg,tune_adaptive,operator_precision,jacobian_precision,compact_dictionary,tune_dictionary,sense_storage}.py \
  bench/test_quantitative_integration.py
python -m pytest -q bench/test_{toeplitz*,cg*,dictionary*}.py
c++ -std=c++17 -O3 -fopenmp-simd -I runtime verification/diagnostics/check_bfloat_pairs.cpp -o /tmp/check_bfloat_pairs
/tmp/check_bfloat_pairs
```

This review passed 401 API and integration checks and 99 benchmark tests,
plus all 65,536 bit patterns per BF16 lane in the host diagnostic. Some
benchmark tests check archived measurements. Use the linked experiment
commands to regenerate them. No hardware run is implied. Python modules
below are under [src/mrlang](../../src/mrlang), tests under
[src/tests](../../src/tests) or [bench](../../bench).

## M0 — Representation, semantics and cost model

| Original requirement | Evidence and remaining work |
|---|---|
| Distinguish logical, storage, arithmetic and accumulator precision | **Partial.** `_operator_precision.py` records four roles. The MRI [verifier](../../compiler/lib/Dialect/MRI/MRIDialect.cpp) checks pair shapes and [lowering](../../compiler/lib/Dialect/MRI/LowerToLinalg.cpp) widens BF16 lanes. `test_operator_precision.py` checks MLIR and overflow. FP16 directions and per-coil INT8 scales have separate contracts. No general accumulator, block scaling or saturation policy in IR. |
| Separate exact rewrites from approximation | **Partial.** [Operator planning](operator-precision.md) defaults to zero coefficient error, permits exact masks and respects full pins. Compact solvers and approximate dictionary selection require opt-in. This does not audit every existing implicit storage choice, including the slice path documented on `_linop.Multiply`. |
| Extend the cost model | **Partial.** `expected_uses` accounts for setup and repeated coefficient reads. Byte caps check actual retained allocations and pass scratch. `test_operator_precision.py` enumerates constrained choices. Calibration, conversions, lifetime overlap, hardware arithmetic and device capabilities lack one shared cost model. |
| Expose chosen precisions and fallback | **Partial.** Inspect `PrecisionPlan.weights`, `arithmetic`, `accumulation`, `error_bound`, `refusals` and adaptive correction histories. These reports are local to the APIs. A combined compiler trace remains open. |
| Keep AOT deployment, CPU and GPU | **Partial.** CPU plans bind existing generated passes and export MLIR. The lowering checks require a developer compiler. [Compiler-free CPU deployment](#compiler-free-cpu-precision-deployment) passes for a bounded set. GPU coverage remains unverified. |

## M1 — Quantized dictionary matching

| Original requirement | Evidence and remaining work |
|---|---|
| Extend the compiled match and prior | **Partial.** `_compact_dictionary.py` and `priors.InDictionary` use the [CPU scorer](dictionary-cpu-native.md). `test_compact_dictionary.py` covers real and complex correlation, scale, original-index ties, saved-label JVP and pullback. FP16 directions can switch active sets. [Refined dictionary](dictionary-refined.md) rescores survivors from borrowed rows under an explicit example tolerance. Deployment through the general compiler remains open. |
| Compare FP32 exhaustive with FP16, BF16 and INT8 | **CPU comparison complete.** [Common-rank four-format selection](dictionary-arithmetic.md) favors exhaustive FP32 on all four fixtures. [Half storage](dictionary-half.md) and [scaled INT8](dictionary-int8.md) keep coefficient count fixed. CPU comparisons do not settle INT8 Tensor Core performance. No evidence here justifies INT4. |
| Candidate selection then FP32 rescoring | **Partial.** CPU investigation complete, including near ties and [fallback](dictionary-rescan.md). A fixed prefix can miss winners. Hardware evaluation and machine-certified exclusion intervals remain open. |
| Bound selection and refinement memory | **Met for CPU search and refinement.** [Observed and planned peaks](dictionary-memory.md) include source storage, FP32 references, metadata, calibration arrays, prefixes and second scans. No transfers or regeneration on this path. Keeping the FP32 directions cost more than grouped FP32. Regenerating selected rows from borrowed atoms saved 4 MiB in each compact run on this example. [Tiled calibration](dictionary-calibration.md) reduces peak RSS when ordinary matching cannot fit. The retained limit does not bound process memory. |
| Test final fit and projection inside reconstruction | **Met.** [48 cases](dictionary-reconstruction.md) compare exhaustive FP32 at CG, post-fit and iterative stages with real and complex atoms, noiseless, 40 and 20 dB signals, bias, RMSE, ambiguities, scale, phase and tiled complex128 checks. [Native compact replay](quantitative-integration.md) verifies 41 projections per 40-step FISTA solve and checks the original atoms and acquisition. This covers synthetic 2D subspace SENSE. |
| Benchmark #150 workloads including realistic 3D MRF | **Open.** The 24² experiment uses a 2 MiB dictionary allowance. A realistic volume with paired unrestricted and tight whole-program budgets is missing. |

## M2 — General compressed operator storage

| Original requirement | Evidence and remaining work |
|---|---|
| Extend BF16 to suitable reusable operands | **Met for fixed CPU products.** `_operator_precision.py` handles coils, real bases, masks, complex diagonals and dense or packed real sample matrices. [Voxelwise Jacobian](jacobian-precision.md) checks include complex sensitivities via a real stack. Complex matrix readers stay full. Toeplitz and preconditioner formats have separate evidence. |
| Fuse decode, widen and scale | **Met for supported CPU readers.** Generated BF16 passes widen at use. [SENSE storage](sense-storage.md) also tests FP16 and scaled INT8 with one-coil decoding. [Tiled Mix](tiled-mix.md) streams FP16 panels and fuses row and block scales into generated INT8 consumers using exact BF16 staging. |
| Preserve forward, adjoint, normal and derivative consistency | **Met for supported fixed products.** [Tiled Mix](tiled-mix.md) bounds coefficient and normal changes and checks dense Toeplitz counterexamples. `test_operator_precision.py` checks shared weights, adjoints, normal singular values and #860 range recovery. `test_jacobian_precision.py` checks paired actions and [one encoded correction](jacobian-precision.md#checking-a-complete-gaussnewton-step) against a full plan. [Automatic correction](jacobian-precision.md#automatic-correction-with-a-byte-limit) checks the original equation and includes shared reference storage in its execution budget. [Four-coil checks](jacobian-precision.md#four-coil-memory-check) measure uniform and spatially varying rates at two image sizes. Bit-identical Jacobian blocks can share storage on leading sample axes. The checks include recomputing the right-hand side under tight budgets and [avoiding a full coil stack](jacobian-precision.md#avoiding-the-intermediate-coil-stack) for eligible solves. The 128² varying-rate example costs 1.75 MiB above reference with all compact coefficients resident or 448 KiB with [BF16 matrix refills](jacobian-precision.md#regenerating-a-compact-matrix-in-tiles). The smaller layout is slower. [Streamed setup](jacobian-precision.md#setup-and-execution-peaks) cuts the tight-cap tensor peak on two grids. [Late tiling and reuse](jacobian-precision.md#encoding-costs-and-matrix-reuse) cover one and eight normal products on a fixed grid. The execution cap excludes setup and library overhead. [Toeplitz guards](toeplitz-guard.md) diagnose curvature on small fixtures. Arbitrary quantized normals lack a positivity or differentiation guarantee. |
| Assess phase and quantitative outputs across encodings | **Partial.** [Quantitative replay](quantitative-integration.md) checks phase separately. [Non-Cartesian comparisons](noncartesian-integration.md) and block INT8 experiments do not establish joint precision selection for NUFFT, subspace and off-resonance products. |

## M3 — Mixed arithmetic and adaptive solvers

| Original requirement | Evidence and remaining work |
|---|---|
| Low-precision arithmetic where warranted | **CPU comparison complete.** [Native BF16](subspace-arithmetic.md) beat storage-only. FP32 was faster and more accurate. Native Tensor Core comparisons at matched accuracy remain outstanding. |
| Mixed CG inner solves and reliable updates | **Met for positively damped Cartesian CPU SENSE.** [Adaptive CG](adaptive-cg.md) uses FP32 corrections, optional BF16 maps, optional Jacobi, complex128 accumulation and symmetric Jacobi rescue. `test_adaptive_cg.py` injects stagnation and nonfinite updates and checks ill-conditioned inputs, fallback and refusal. |
| Check the original residual or name the approximation | **Met for these solves.** `_adaptive_cg._solve` checks every proposed correction against original maps in complex128. `image_accuracy` adds a separate image bound. [Released-map replay](sense-storage.md) instead estimates original error using stored perturbation metadata and can refuse. Neither a compact residual alone nor a final dtype cast carries the original guarantee. |
| Extend to ADMM, FISTA and nonlinear solvers | **Met for eligible CPU problems.** [Adaptive stages](adaptive-stages.md) use cost, conditioning and progress against the original data for L1 proximal steps and Look-Locker fits. Differentiated outputs retain full stationary corrections. |
| Verify derivatives, divergence and extreme inputs | **Partial.** `_adaptive_grad.py`, `test_adaptive_grad.py` and `test_adaptive_pcg.py` check implicit responses. Fixed-label derivatives are tested separately. The new cancellation check below complements overflow, range and failure tests. Broader solvers and device reproducibility remain open. |

[Cancellation regression](../../src/tests/test_precision_cancellation.py).
Two constant coils have sensitivities 1 + 2⁻¹⁵ and 1, which both round to
one. Opposite DC measurements would give exactly zero under rounded
maps. On a 4 × 4 grid the original right side is the constant
2⁻¹⁵ times the first DC value divided by four. Divide again by summed
coil power plus damping squared for an independent exact expression.
The test requires relative error at most 10⁻⁶ at scales 2⁻¹⁰⁵, 1 and
2¹⁰⁵, with and without Jacobi. A separate forward derivative test uses
the cancelling direction only in the tangent.

## M4 — Automatic whole-program selection

| Original requirement | Evidence and remaining work |
|---|---|
| Choose formats together with fusion, layout and scheduling | **Partial.** `_operator_precision.py`, `_sense_storage.py`, `_tune_adaptive.py` and `_tune_dictionary.py` apply different budgets. No global optimization jointly varies these decisions or accumulator precision. |
| Error propagation and uncertainty | **Partial.** [Product bounds](operator-precision.md) count every occurrence. #860 retries a positive underflowing recurrence in decimal. Factor norms remain numerical. Execution rounding, objective sensitivity and nonlinear bias need separate checks. Noise or a #230 sensitivity alone supplies no numerical certificate. |
| Explain legality, approximation and fallback | **Partial.** `test_tune_adaptive.py` and `test_tune_dictionary.py` exercise selections and refusals. The small public policies expose local decisions. Their costs, error units and fallback semantics differ. |
| Compare complete MRI programs at matched budgets | **Partial.** [Quantitative integration](quantitative-integration.md) reduced retained table storage by 89% and won three of eight timing pairs. Labels changed on 3,687 of 4,608 voxels. [Repeated adaptive solves](adaptive-cg.md) selected full maps on three sizes. A best-fixed comparison across whole-program memory budgets is still missing. |

## Previously checked CPU studies

The linked designs include commands and data. Their results concern
the specified fixtures and budgets. They do not promote experimental
formats into automatic production choices.

| Tracker rows | Evidence |
|---|---|
| M1 #477, #481, #486, #497, #506, #519, plus the CPU rescoring subitem | [INT8 tiles](dictionary-tiles.md), [half storage](dictionary-half.md), [rescoring](dictionary-rescore.md), [adaptive fallback](dictionary-adaptive.md), [timing](dictionary-timed.md) |
| M1 #522, #535, #545, #553, #559, #566 | [Cone search](dictionary-cones.md), [reuse](dictionary-reuse.md), [single table](dictionary-compact.md), [workspace](dictionary-workspace.md), [streaming](dictionary-stream.md), [queries](dictionary-queries.md) |
| M1 #575, #589, #599 | [Three-byte rows](dictionary-three.md), [near ties](dictionary-three-rescore.md), [second scan](dictionary-rescan.md) |
| M2 #462, #654, #673, #679, #688, #694, #722, #729 | [Toeplitz INT8](toeplitz-int8.md), [map formats](cg-map-formats.md), [FFT reuse](cg-map-reuse.md), [three-byte](cg-map-three.md), [INT16](cg-map-int16.md), [byte scales](cg-map-byte.md), [batching](cg-map-batch.md), [setup](cg-map-setup.md) |
| M3 #470, #615, #621, #628, #635, #646, #712 | [Toeplitz](toeplitz-guard.md), [refinement](cg-refinement.md), [cost](cg-cost.md), [streaming](cg-stream.md), [residual](cg-map-budget.md), [image](cg-image.md), [correction](cg-map-correction.md) |
| M4 #661, #669, #699, #704, #717 | [Map choice](cg-map-choice.md), [pruning](cg-map-prune.md), [first trial](cg-map-direct.md), [sweep](cg-map-sweep.md), [probe](cg-map-probe.md) |

## Validation and delivery gates

- **Independent references and real data.** The synthetic checks use
  dense complex128 systems, spectra, original residuals and quantitative
  task thresholds. Real raw data and transfer across acquisition families
  still need evidence.
- **Proof correspondence.** [BF16 pairs](../../verification/MriVerification/BFloatPairs.lean)
  covers bit decoding and guarded loads.
  [Reranking](../../verification/MriVerification/DictionaryRerank.lean)
  assumes certified intervals. [Residual bounds](../../verification/MriVerification/FixedPointError.lean)
  assume a contraction. Use the [verification workflow](../../.github/workflows/formal-verification.yml)
  to replay these proofs. Machine score intervals, quantization bounds
  and a verified residual-to-image guarantee for these passes remain open.
- **Safety and regressions.** No safety decision is authorized by this
  evidence. Fresh random whole solves, host/card, layout, autograd and
  packaging checks across target hardware remain required.
- **Hardware, memory and timing.** CPU wall times, calibration, iterations,
  RSS and modeled allocations have different scopes. Paired unrestricted
  and tight `mr.memory` runs need synchronized per-kernel and complete
  timings, measured host/device peaks including metadata, conversions,
  references and transfers, primarily A40 and also Ada where available.
- **Compiler and delivery.** The scoped implementations reuse generated
  passes and native libraries. Policy selection still lives in Python.
  General C++/MLIR planning, verified packaging and evidence for the
  remaining formats are open. Continue with scoped PRs and numerical
  checks before adopting each optimization. A substantial matched
  latency or peak-memory win remains a separate completion gate.

## Compiler-free CPU precision deployment

The development wheel built from cc65ca73 on Linux x86-64-v4
passed 277 execution checks with the compiler absent from PATH,
no JIT, an empty cache and zero skipped tests. The
[isolated runner](../../tools/check_solver_wheel.py) checks imports
against wheel metadata. Use the same targeted host libraries and
[package procedure](solver-delivery.md#installed-execution) as the
solver suite. No operator catalogue additions were needed.

```bash
python -I tools/check_solver_wheel.py --precision
```

The check covers operator snapshots, shared and packed blocks,
Jacobian actions, cancellation and recovery, local factor precision,
solve accuracy, FP16 matching and projection, borrowed-row refinement,
and dictionary calibration and storage. It excludes five developer
lowering checks. On the build machine these five passed separately
with the CPU compiler and the following command.

```bash
python -m pytest -q src/tests/test_operator_precision.py \
  -k 'test_selected_form_lowers_with_original_arithmetic or test_block_mlir'
```

The test establishes deployment for this bounded CPU set. It does not
establish GPU, other ISA levels or arbitrary format combinations.
