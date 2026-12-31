# Precision acceptance review for [#254](https://github.com/mcencini/mrlang/issues/254)

## CPU review

**Accept the CPU work in the [baseline](acceptance-checklist.md) for
the domains below. Keep [#254](https://github.com/mcencini/mrlang/issues/254)
open.** Sixteen requirements have CPU decisions that satisfy their
scoped criteria. Four require device evidence as well. A dependable
end-to-end time or peak-memory advantage over the best eligible fixed
plan remains unestablished. Use explicit error budgets and a reference
check when accuracy matters. Keep sensitive reductions wide.

| Baseline IDs | CPU decision and limits |
|---|---|
| 254.01, 254.02, 254.03, 254.04 | Accept [four precision roles and measured planning](precision-program.md) on generated products. [Storage defaults](precision-policy.md) permit unbounded rounding at eligible sites. Use `MRLANG_HALVES=0` for the wide reference and check explicit pins. A storage choice grants no permission to change rank, regularization or tolerances. |
| 254.05 | Accept [bounded CPU deployment](#compiler-free-cpu-precision-deployment). The device package remains open. |
| 254.06, 254.09, 254.10 | Accept [compact projection and retained storage](dictionary-calibration.md) with local fixed-label derivatives and [both reconstruction budgets](volume-mrf.md). Include originals, calibration and preprocessing when measuring the process. |
| 254.07, 254.08 | [Four CPU formats](dictionary-arithmetic.md) and [near-tie rescoring](dictionary-rescan.md) are evaluated. Exhaustive FP32 won all four arithmetic fixtures. Approximate shortlists can drop winners. Use exhaustive fallback for exactness without certified exclusion. Device search and Tensor Core comparisons remain open. |
| 254.11, 254.12, 254.13 | Accept [fused scaling](tiled-mix.md), [guarded normals](toeplitz-guard.md), [Jacobian checks](jacobian-precision.md) and [phase, field and relaxation comparisons](phase-response.md) on the specified fixtures. Preserve or reconstruct the original equation when its residual is contractual. |
| 254.14 | [Native BF16 arithmetic](subspace-arithmetic.md) beat storage-only execution but lost to FP32 on speed and accuracy. Keep the hardware comparison open. |
| 254.15, 254.16 | Accept [adaptive stages](adaptive-stages.md) and [recovery](precision-recovery.md) on their stated problems. The tests distinguish injected faults from genuine precision loss and check deterministic bypass, retry or refusal. No smooth derivative is promised at a dictionary label switch. |
| 254.17, 254.18, 254.19, 254.20 | Accept [joint choices on supported products](subspace-program.md), [error reporting and recovery](precision-propagation.md) and the [complete-program comparison](volume-mrf.md). The policies have different error units. They do not form a universal compiler policy or provide a nonlinear bias certificate. |

### What the measurements establish

* **Output agreement can coexist with a failed equation check.** All
  32 BF16 phase comparisons passed the paired output and sensitivity
  limits at SNR 20 and 80. The largest relative residual in the actual
  solve was 2.02e-7 across 64 records. Every compact result failed the
  same 3e-6 threshold on the original equation, with residuals from
  7.46e-4 to 1.09e-3. BF16 won 18 of 32 warm comparisons on the shared
  host. That timing result cannot justify changing a residual contract.
* **A smaller dictionary can slow every iteration.** In dynamic 3D MRF,
  tight storage cut the selected table from 7.35 to 1.13 MiB. The
  projection grew from 26 to 334 ms and warm reconstruction from 205 to
  1,921 ms. Peak RSS changed from 447.9 to 440.0 MiB with a simultaneous
  switch to streamed atom preparation. The open peak occurred before
  dictionary selection. T1 and T2 RMS relative errors were below 1.681%
  and 1.318% in both automatic runs.
* **Setup matters even when the chosen format is good.** Cartesian
  selection chose the format of the fastest warm fixed run in both
  budgets. Cold time was 587 versus 331 ms open and 450 versus 364 ms
  tight against the fastest fixed cold runs. The 39 MRF and eight
  Cartesian arms all met their declared thresholds. Identical prepared
  methods varied in wall time under host contention.

### Shared checks and reproduction

1. [Guard correspondence](cpu-guard-correspondence.md) compares BF16
   error and byte boundaries with direct calculations and exercises
   candidate retention across tiles. These are implementation witnesses.
   Keep safety decisions outside lossy reduction without a conservative
   bound. See the [proof limits](#validation-and-delivery-gates).
2. [Fresh CPU cases](fresh-cpu-regressions.md) include strided 2D and
   3D coils and gains, comparison with complex128 and refusal under
   zero error allowance.
3. [Reconstruction costs](volume-mrf.md) and [derivative costs](phase-response.md)
   report setup, synchronous cold and warm execution, iteration counts
   and measured host peaks at both budgets. Workspace and retained bytes
   have narrower scopes than RSS. There are no device transfers here.
4. [Two-rank loopback](stencil-halos.md#cpu-checks) and [communication
   accounting](solver-decisions.md#communication-decision) cover the
   shared host checks. Precision trials ran locally. They establish
   nothing about physical peer links, host staging or scanner execution.
5. The [installed suite](#compiler-free-cpu-precision-deployment) tested
   277 cases on the documented wheel. The following source review uses
   developer tools for lowering. It does not repeat wheel installation.

On `a96d4b87` the following focused review passed **116 tests** on Linux
x86-64-v4 with Python 3.12, CPU PyTorch, LLVM 18 and locally built CPU
libraries. Set `MRLANG_KERNELS` to the native library directory and
`MRLANG_OPT` to the compiler. Run from the repository root in Bash.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
export MRLANG_JIT=0 MRLANG_WISDOM=0 MRLANG_HALVES=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -p no:cacheprovider \
  src/tests/test_precision_{recovery,cancellation,policy}.py \
  src/tests/test_{guard_correspondence,fresh_cpu,operator_precision}.py \
  bench/test_volume_mrf.py \
  bench/test_phase_response.py::{test_refuse_branch_and_magnitude,test_sweep_evidence}
python -m bench.volume_mrf --compare docs/design/data/volume-mrf.jsonl
```

These checks validate the archived 64 phase, 39 MRF and eight Cartesian
records. They do not retime those experiments. A broader run encountered
six missing-library failures on the local AOT subset. One storage-default
test needed a RealPart kernel. The Toeplitz policy test and four live
non-Cartesian and off-resonance cases needed NUFFT. After adding the CPU
NUFFT module and enabling development compilation for missing plain
forms, all 24 broader tests passed at `a0439025`. This repeat is a
source check. The isolated package check below has separate coverage.

```bash
MRLANG_JIT=1 python -m pytest -q src/tests/test_precision_defaults.py bench/test_phase_response.py
```

The [#989 regression](https://github.com/mcencini/mrlang/pull/989)
separates cold storage ownership from interning when equal dictionaries
remain live. All eight tests in `src/tests/test_compiled_compact.py` passed.

## Earlier CPU checks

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

The earlier review at b8147966 passed 401 API and integration checks and 99 benchmark tests,
plus all 65,536 bit patterns per BF16 lane in the host diagnostic. Some
benchmark tests check archived measurements. Use the linked experiment
commands to regenerate them. No hardware run is implied. Python modules
below are under [src/mrlang](../../src/mrlang), tests under
[src/tests](../../src/tests) or [bench](../../bench).

## M0 — Representation, semantics and cost model

| Original requirement | Evidence and remaining work |
|---|---|
| Distinguish logical, storage, arithmetic and accumulator precision | **Met for generated CPU products.** [Typed conversions](precision-program.md) record four roles, scaling, ranges, overflow and paired lanes before generated binding. |
| Separate exact rewrites from approximation | **Met in the supported CPU domain.** [Explicit defaults](precision-policy.md) gate lossy operator, solver and derivative paths. [Operator planning](operator-precision.md) defaults to zero coefficient error. |
| Extend the cost model | **Met for generated CPU products.** [Timed selection](precision-program.md) includes setup, metadata, temporary staging, measured replay and reuse on the actual CPU. |
| Expose chosen precisions and fallback | **Met for generated CPU products.** [Program reports](precision-program.md) contain operand types, estimated perturbations, budgets, candidate timings, refusals and selection reasons. |
| Keep AOT deployment, CPU and GPU | **Partial.** CPU plans bind existing generated passes and export MLIR. The lowering checks require a developer compiler. [Compiler-free CPU deployment](#compiler-free-cpu-precision-deployment) passes for a bounded set. GPU coverage remains unverified. |

## M1 — Quantized dictionary matching

| Original requirement | Evidence and remaining work |
|---|---|
| Extend the compiled match and prior | **Met for CPU dictionaries.** `_compact_dictionary.py` and `priors.InDictionary` use the [CPU scorer](dictionary-cpu-native.md). `test_compact_dictionary.py` covers real and complex correlation, scale, original-index ties, saved-label JVP and pullback. FP16 directions can switch active sets. [Refined dictionary](dictionary-refined.md) rescores survivors from borrowed rows under an explicit example tolerance. [Compiled deployment](dictionary-deployment.md) uses shared NEAREST and TAKEN formula lowering. |
| Compare FP32 exhaustive with FP16, BF16 and INT8 | **CPU comparison complete.** [Common-rank four-format selection](dictionary-arithmetic.md) favors exhaustive FP32 on all four fixtures. [Half storage](dictionary-half.md) and [scaled INT8](dictionary-int8.md) keep coefficient count fixed. CPU comparisons do not settle INT8 Tensor Core performance. No evidence here justifies INT4. |
| Candidate selection then FP32 rescoring | **Partial.** CPU investigation complete, including near ties and [fallback](dictionary-rescan.md). A fixed prefix can miss winners. Hardware evaluation and machine-certified exclusion intervals remain open. |
| Bound selection and refinement memory | **Met for CPU search and refinement.** [Observed and planned peaks](dictionary-memory.md) include source storage, FP32 references, metadata, calibration arrays, prefixes and second scans. No transfers or regeneration on this path. Keeping the FP32 directions cost more than grouped FP32. Regenerating selected rows from borrowed atoms saved 4 MiB in each compact run on this example. [Tiled calibration](dictionary-calibration.md) reduces peak RSS when ordinary matching cannot fit. The retained limit does not bound process memory. |
| Test final fit and projection inside reconstruction | **Met.** [48 cases](dictionary-reconstruction.md) compare exhaustive FP32 at CG, post-fit and iterative stages with real and complex atoms, noiseless, 40 and 20 dB signals, bias, RMSE, ambiguities, scale, phase and tiled complex128 checks. [Native compact replay](quantitative-integration.md) verifies 41 projections per 40-step FISTA solve and checks the original atoms and acquisition. This covers synthetic 2D subspace SENSE. |
| Benchmark #150 workloads including realistic 3D MRF | **Met on CPU.** [Volume MRF](volume-mrf.md) runs all four #150 workload families at CPU sizes plus a 500-frame 3D subspace acquisition. All 39 arms pass common end-to-end accuracy limits under open and tight budgets. The dynamic case trades smaller retained tables for slower repeated projections. |

## M2 — General compressed operator storage

| Original requirement | Evidence and remaining work |
|---|---|
| Extend BF16 to suitable reusable operands | **Met for fixed CPU products.** `_operator_precision.py` handles coils, real bases, masks, complex diagonals and dense or packed real sample matrices. [Voxelwise Jacobian](jacobian-precision.md) checks include complex sensitivities via a real stack. Complex matrix readers stay full. Toeplitz and preconditioner formats have separate evidence. |
| Fuse decode, widen and scale | **Met for supported CPU readers.** Generated BF16 passes widen at use. [SENSE storage](sense-storage.md) also tests FP16 and scaled INT8 with one-coil decoding. [Tiled Mix](tiled-mix.md) streams FP16 panels and fuses row and block scales into generated INT8 consumers using exact BF16 staging. |
| Preserve forward, adjoint, normal and derivative consistency | **Met for supported fixed products.** [Tiled Mix](tiled-mix.md) bounds coefficient and normal changes and checks dense Toeplitz counterexamples. `test_operator_precision.py` checks shared weights, adjoints, normal singular values and #860 range recovery. `test_jacobian_precision.py` checks paired actions and [one encoded correction](jacobian-precision.md#checking-a-complete-gaussnewton-step) against a full plan. [Automatic correction](jacobian-precision.md#automatic-correction-with-a-byte-limit) checks the original equation and includes shared reference storage in its execution budget. [Four-coil checks](jacobian-precision.md#four-coil-memory-check) measure uniform and spatially varying rates at two image sizes. Bit-identical Jacobian blocks can share storage on leading sample axes. The checks include recomputing the right-hand side under tight budgets and [avoiding a full coil stack](jacobian-precision.md#avoiding-the-intermediate-coil-stack) for eligible solves. The 128² varying-rate example costs 1.75 MiB above reference with all compact coefficients resident or 448 KiB with [BF16 matrix refills](jacobian-precision.md#regenerating-a-compact-matrix-in-tiles). The smaller layout is slower. [Streamed setup](jacobian-precision.md#setup-and-execution-peaks) cuts the tight-cap tensor peak on two grids. [Late tiling and reuse](jacobian-precision.md#encoding-costs-and-matrix-reuse) cover one and eight normal products on a fixed grid. The execution cap excludes setup and library overhead. [Toeplitz guards](toeplitz-guard.md) diagnose curvature on small fixtures. Arbitrary quantized normals lack a positivity or differentiation guarantee. |
| Assess phase and quantitative outputs across encodings | **Met for the CPU study.** [Paired phase and sensitivity results](phase-response.md) cover Cartesian, non-Cartesian, subspace and off-resonance encodings at two SNRs. These synthetic cases test explicit BF16 map storage. Raw scanner validation and general automatic joint selection are outside this comparison. |

## M3 — Mixed arithmetic and adaptive solvers

| Original requirement | Evidence and remaining work |
|---|---|
| Low-precision arithmetic where warranted | **CPU comparison complete.** [Native BF16](subspace-arithmetic.md) beat storage-only. FP32 was faster and more accurate. Native Tensor Core comparisons at matched accuracy remain outstanding. |
| Mixed CG inner solves and reliable updates | **Met for positively damped Cartesian CPU SENSE.** [Adaptive CG](adaptive-cg.md) uses FP32 corrections, optional BF16 maps, optional Jacobi, complex128 accumulation and symmetric Jacobi rescue. `test_adaptive_cg.py` injects stagnation and nonfinite updates and checks ill-conditioned inputs, fallback and refusal. |
| Check the original residual or name the approximation | **Met for these solves.** `_adaptive_cg._solve` checks every proposed correction against original maps in complex128. `image_accuracy` adds a separate image bound. [Released-map replay](sense-storage.md) instead estimates original error using stored perturbation metadata and can refuse. Neither a compact residual alone nor a final dtype cast carries the original guarantee. |
| Extend to ADMM, FISTA and nonlinear solvers | **Met for eligible CPU problems.** [Adaptive stages](adaptive-stages.md) use cost, conditioning and progress against the original data for L1 proximal steps and Look-Locker fits. Differentiated outputs retain full stationary corrections. |
| Verify derivatives, divergence and extreme inputs | **Met for the CPU study.** [Recovery and active sets](precision-recovery.md) cover cancellation, near-singularity, underflow, overflow, divergence, unavailable backends and label switches. `test_adaptive_grad.py` and `test_adaptive_pcg.py` check implicit responses. Device reproducibility remains open. |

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
| Choose formats together with fusion, layout and scheduling | **Met in the supported CPU domain.** [Whole temporal products](subspace-program.md) compare generated, library and folded execution with FP32, BF16 and INT8, using a representative output budget. These measurements do not certify new inputs. |
| Error propagation and uncertainty | **Met for fixed CPU products.** [Output, objective and noise checks](precision-propagation.md) distinguish numerical bounds from observed drift. [Product bounds](operator-precision.md) count every occurrence. #860 retries a positive underflowing recurrence in decimal. Factor norms remain numerical. Execution rounding, objective sensitivity and nonlinear bias need separate checks. Noise or a #230 sensitivity alone supplies no numerical certificate. |
| Explain legality, approximation and fallback | **Met for supported CPU products.** [PrecisionPolicy](precision-propagation.md) reports acceptance and observed recovery, including tuned products. `test_tune_adaptive.py` and `test_tune_dictionary.py` exercise selections and refusals. The small public policies expose local decisions. Their costs, error units and fallback semantics differ. |
| Compare complete MRI programs at matched budgets | **CPU comparison complete.** [Quantitative MRF and Cartesian SENSE](volume-mrf.md) compare automatic plans to all eligible default fixed methods at two budgets. Selection found feasible plans but did not establish a Pareto improvement. Search overhead hurts cold solves and the tight long-signal scorer is slow on repeated projections. |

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
  RSS and modeled allocations have different scopes. The remaining device
  comparisons under both budgets need synchronized per-kernel and complete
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
