# MRLang MRM — figure-first workstream

Working title: **MRLang: A Domain-Specific Compiler for Mathematically Composable and Computationally Efficient MRI Reconstruction**.

This isolated paper branch starts at main `63e7fdeef44d680187ca7e5cc1e8fbe8b41aa2b6`. It changes no compiler/runtime/CI file. The paper remains an experiment plan, not an assertion that the development trackers have passed. Do not draw the final #412 cases, change their scorer, or use the A40 while it is reserved for that work. Use the existing #151 validation/ownership policy and a final validated main commit for publication experiments.

The living [main outline](https://docs.google.com/document/d/105gbjx5TqcTxCB-vBvtHk-eubnavVTfW8vx_TjmeM4Q/edit) and [supporting outline](https://docs.google.com/document/d/1vT4okUHwn2ReAchgsQrJk0XVDemdP03TVJxx5CCHSsY/edit) define the panel purposes. This directory owns the layouts, data adapters and reproducibility contract. It does not own the clinical raw scans.

## What is ready to run

From the repository root, Node >=20, no npm dependencies:

```sh
node paper/mrm/test_render.mjs
node paper/mrm/render.mjs --out /path/to/figure-drafts
node paper/mrm/render.mjs --out /path/to/figure-drafts --only fig01
```

The renderer emits all 7 main and 10 supporting figures as editable vector SVG. Figure 1 (and the formal, memory and MRF/cycling schematics) can be inspected without measurements. All measurement panels are labeled DATA REQUIRED until actual results are supplied. Figure 6's group-index display is a toy design diagram, not a reconstruction or measured PSF. Keep schematic panels consistent with the final implementation, not as evidence of tested performance.

Selected draft SVG previews are tracked here; regenerate them with the commands above. Keep personal paths, raw data, binaries, generated maps and measured result trees outside Git. Only small source/manifest and schematic vector files are appropriate in this branch.

### Input panel contract

Each producer writes JSON file `panels.json` in its result directory (schemaVersion 1):

```json
{
  "schemaVersion": 1,
  "panels": {
    "2D": {
      "kind": "xy",
      "provenance": {
        "dataset": "example fixture (not scientific data)",
        "revision": "test fixture",
        "configuration": "test",
        "source": "unit-test only",
        "scope": "fixture"
      },
      "xLabel": "Time (ms)",
      "yLabel": "Relative L2 difference",
      "series": [{"label": "fixture", "points": [{"status": "ok", "x": 1, "y": 0.1}]}]
    }
  }
}
```

This example is intentionally fabricated and is **only a schema fixture**. No fixture or development values may appear in a publication panel. Use a short dataset label, exact source/build revision, case/config ID, artifact path and scope: development, locked-test, public-reference, experimental, simulation or fixture. Set `stand_in: true` for layouts populated by provisional references rather than the intended evidence. In every point, bar or image record, status is one of ok / oom / unsupported / incorrect / nonconverged / missing / failed; every non-ok status requires a reason. Keep failures in the original result manifest.

- xy: one or more measured series, explicit axis units, optional xScale/yScale = log, connect = true for genuinely ordered sweeps (not unrelated cases), optional ylo/yhi for measured intervals. A series contains {label, points}; each successful point contains x and y.
- bars: one or two distinct metrics (never mix units on one axis), each {label, unit, values}; successful rows have {label, value, status, family?}; optional lo/hi give measured intervals. The encoding adapter displays median and min–max range. Do not put unrelated problem sizes on a common time baseline.
- images: tiles with path (PNG/JPEG relative to producer output), label, group, unit, vmin, vmax, cmap and status. Every tile in a comparison group must use identical scaling. Export the same anatomical orientation and coordinate; provide visible color keys and units in the PNG. Never substitute an illustrative stock MRI.
- table: columns and rows (short visual summary; full tabular data are separate). Split crowded layouts, rather than reducing publication-size text.

Read `figures.mjs` for every expected panel ID, type and scientific purpose. Each experiment keeps its own raw records and metadata, not just plotted values. Use `merge_panels.mjs` to combine disjoint panel files from subdirectories of one private results directory; duplicate IDs fail. Tile paths are checked and rebased within that results root.

```sh
node paper/mrm/merge_panels.mjs RESULTS/panels.json RESULTS/encoding/panels.json RESULTS/mrf/panels.json
node paper/mrm/render.mjs --input RESULTS/panels.json --out RESULTS/figures
node paper/mrm/render.mjs --input RESULTS/panels.json --out RESULTS/one-figure --only fig02
```

For publication candidates, use `--strict` per selected figure. It rejects missing required data, fixture/development results and declared stand-ins. It is not a scientific validation oracle: the final manifest and figure content must still be independently reviewed. Optional diffusion panels can be omitted from strict output. A diagram is never a measured execution result.

## First producer: encoding correctness and matched ablation

`collect_encoding.py` is a small explicit-development benchmark using the existing MRI operator API (C, F, optional Mix, Sampling). Separate native PyTorch materialized reference, MRLang factor-by-factor and composed A/H/N calls. Data created consistently in CPU coordinates, complex64 arithmetic, independent explicit complex128 CPU reference. In each process measure warm repeated synchronized calls, setup, RSS and PyTorch allocator peak separately before reference validation. This is **not** the complete compiler-pass ablation or #412 scheduler evaluation. Do not label the three paths “all passes on/off”; inspect what the planner did.

Run each backend separately, preserving matched options. Example *development* case, not a final protocol/freeze:

```sh
REV=$(git rev-parse HEAD)
for backend in torch mr-factors mr-composed; do
  python paper/mrm/collect_encoding.py --case dev-cart2d --revision "$REV" \
    --backend "$backend" --operator normal --device cpu --shape 96 96 \
    --coils 4 --keep 0.35 --seed 3701 --rtol 0.001 --out "RESULTS/encoding/$backend.json"
done
node paper/mrm/assemble_encoding.mjs RESULTS/encoding/panels.json \
  RESULTS/encoding/torch.json RESULTS/encoding/mr-factors.json RESULTS/encoding/mr-composed.json
node paper/mrm/render.mjs --input RESULTS/encoding/panels.json --out RESULTS/encoding/figures --only fig02
```

Repeat with `--operator forward` and `adjoint`, and `--rank 3 --frames 12` on a small subspace case. Test all three paths and shape/axis/normalization using the current locally built wheel **before** adopting this producer. The script records the exact input hash; the assembler refuses different inputs/configuration, incorrect successful results or fake timing. CUDA execution is for Claude only on a provisioned, available GPU; add NVML or equivalent driver-level peak measurements separately. The current CPU RSS is process-lifetime peak, not incremental workspace; the CUDA metrics are allocator peaks, not driver peaks. Do not compare unlike memory metrics. For larger benchmarks pick independent numerical validation strategy; the double-reference element cap deliberately refuses a missing correctness check.

## Deli-CS placeholder for APULEIO

Sources: [Deli-CS upstream](https://github.com/SetsompopLab/deli-cs), [preprocessed release 7734431](https://zenodo.org/records/7734431), [raw testing/shared release 7703200](https://zenodo.org/records/7703200). Permissions/usage terms and checksums must be checked first. Avoid downloading the whole 18/36 GB datasets if a single healthy test-case archive plus shared archive suffice. Use the upstream published archive listing and verify exact files; no patient/raw data in Git. For a real comparison, subsequently reproduce raw calibration / subspace PI-CS from the same raw test case, shared trajectory and basis using the upstream procedure and compare MRLang.

`delics_preview.py` provides a smaller immediate step: take preprocessed `ref_6min.npy` and `ref_2min.npy` for one public healthy test case, load the shared `phi.mat` and `dictionary.mat`, match the five coefficient images for ONE explicitly chosen slice, and export T1/T2 tiles, mask and relative differences. The upstream quantification uses a centered orthonormal basis transform and normalized dictionary matching; verify the adapter against independent upstream quantification for a small selected slice before trusting it. It refuses ambiguous array layouts, rather than guessing. The Deli acquisition uses two actual durations, not APULEIO's seven-minute protocol and not an R6/R8 experiment. No PD without validated amplitude/normalization convention.

```sh
python paper/mrm/delics_preview.py \
  --reference DATA/ref_6min.npy --accelerated DATA/ref_2min.npy \
  --phi DATA/phi.mat --dictionary DATA/dictionary.mat \
  --dataset-label 'Deli-CS case000' --upstream-revision VERIFIED_UPSTREAM_SHA \
  --axis VERIFIED_AXIS --slice CHOSEN_SLICE \
  --dictionary-to-ms VERIFIED_UNIT_FACTOR --min-reference-l2 PREDECLARED_THRESHOLD \
  --t1-limits-ms LOW HIGH --t2-limits-ms LOW HIGH --out RESULTS/deli
node paper/mrm/render.mjs --input RESULTS/deli/panels.json --out RESULTS/deli/figures --only fig06 --only figS08
```

Replace the uppercase placeholders with verified metadata and preselected visualization limits. This is a **public reference only**, explicitly marked stand-in, not independent MRLang reconstruction, APULEIO, bias/accuracy vs truth or completed figure evidence. Map/image comparisons are within a common mask and display range. Full volume and additional cases come after validation.

For real APULEIO data, confirm the acquisition group structure and raw-to-trajectory alignment, same MRF preparation and temporal coordinate, field strength, coil calibration, model/basis, reuse rights, independent quantitative measurements/repeats. The paper reference is Gómez et al., *Rapid three-dimensional multiparametric MRI with quantitative transient-state imaging*, Scientific Reports 10, 13769 (2020), https://doi.org/10.1038/s41598-020-70789-2. Do not import its protocol parameters as facts about this dataset.

`mask_plan.mjs` enables deterministic fixed versus cycled-offset masks on **explicit ordered original readout IDs**. Input JSON: acquisition_id, metadata_sha256, groups [{id, readouts:[{id,index}]}]. The index is the verified eligible undersampling index in each group and the group order is the acquisition-specific order; do not infer them from array shape. It records exact retained counts and effective R, rejects empty groups and signals unequal retained counts. Use R=2,4,6,8 only if physically and temporally valid. Retrospective mask selection cannot establish prospective acceleration. Use actual trajectory-dependent PSF/subspace conditioning at equal retention, ensure transient magnetization history and calibration are appropriate, and measure prospective duration only on scanner with reviewed protocol. Ideal 420/R seconds excludes fixed overhead.

## Producers that have run (30 December 2026)

Each writes its rows, `panels.json` and a finished figure (PDF, PNG) into its own folder; all check their results before they draw. Development runs on 4 cores of a Xeon, main d5961715, none on a card yet.

| Program | Panels | What it does |
|---|---|---|
| `ablation.py` | 2B, 2D | One `A^H A x` by seven stages (PyTorch, simplified by hand, operators one by one, fusion only, algebra only, compiled, compiled in a tight memory budget) for five encodings; time from three processes, memory from one of its own, error against complex128. The four corners of fusion and algebra are ways of calling the public interface; no pass is switched off inside the compiler. |
| `whole.py` | proposed for 2B, table of all cases | Whole programs from data to image or maps: CG, FISTA with wavelets in three dimensions and in planes, ADMM with total variation, low rank on radial data, and two fits of a nonlinear signal model straight from k-space (R2* with field, T1 with wavelets). Four stages: PyTorch, only the encoding compiled, every kernel compiled and called one by one, one call of the solver. Same steps, result compared with PyTorch's. Cases with little gain stay in. |
| `card.sh moba` | proposed for 3B, 3D | Four of BART's `moba` fits by BART and by mrlang (`src/tests/bench_bart_*.py`), whole processes, twice each. |
| `moba.py` | proposed for 3B | Reads what `card.sh moba` wrote: panel 3B and a table with repeated fits and card memory. |
| `delics_cg.py` | proposed for 3A, 3D | One CG solve of the Deli-CS scan in MRLang, bartorch and BART: time against the card's peak, from the file of `delics_against.py`. |
| `delics_maps.py` | 6C, S8A, S8B | Matches the published Deli-CS volumes with `mr.Dictionary` in all voxels and refuses to draw unless T1 and T2 are the published maps. `--recon` adds our own reconstruction, `--matched` maps that it matched itself. |
| `delics_brain.py` | 6C, S8 | The mask of the whole brain (`bart bet`): the authors' own leaves out much of the cortex. |
| `delics_recon.py` | 6C, S8 | The raw scan: whitening, ROVir, alignment with the published volume, sensitivities, FISTA with a locally low rank prior. Its docstring lists what differs from the public pipeline. |
| `validation.py` | S3A to S3C | The random encodings of the test suite on seeds of this figure's own; every seed stays in `rows.jsonl`. |
| `noise.py` | 7A to 7C, S10A, S10B | Standard deviations by `mrlang.uncertainty` against 1,000 full runs. |
| `classical.py` | 3A, 3B, 3D | One simulated 3-D radial subspace scan by BART, bartorch and MRLang (`src/tests/bench_against_bart.py`), with the exact iterate as the reference. |
| `learning.py` | 5C, 5D | An image as a small network, and a training step of an unrolled network, against PyTorch. |
| `selection.py` | 2C | The scorer's output of a final test of #412, every row of it, with the verdict in the footer. A test that did not pass stays a draft. |
| `solvers.py` | 4B to 4D, S6A to S6C | Five regularized problems by LSQR, LSMR, CG and the direct solver; the choice by rules and by timing, and what the timing costs, with the peak memory of each solve. `panels --card DIR` draws the results of a card beside those of the processor. |
| `budgets.py` | S5A (card) or S5B (processor), S5C | One `A^H A x` under memory budgets of 1 to 1/16 of its own working memory; the memory really held is reported, not the budget. |
| `delics_performance.py` | 6D, S8C | Time and peak memory of every step of the Deli-CS reconstruction, from raw samples to T1 and T2. |
| `delics_against.py` | 3, 6D, S8C | The Deli-CS scan as one exported problem (same data, coil maps, rank, prior, step, iterations) for BART, bartorch and MRLang: FISTA with the locally low rank prior, or conjugate gradients with an l2 penalty. |
| `tables.py` | S1, S2, S4 | The tables as CSV, from the results and the theorems that exist. |
| `card.sh`, `build_bart.sh` | all performance panels | The runs on a card as steps that can stop in between, each measurement under a lock that others share; BART with CUDA without admin rights. |

`delics_preview.py` now takes the public dictionary, which has an axis for B1 of length one.

## Experiment handoff and remaining producer work

All rendering panels are ready for a JSON data source, but several scientific experiment adapters remain to implement or complete. Do not attempt to turn the placeholder diagrams into a paper merely by filling arbitrary numbers.

| Panels | Needed data and/or producer | Handoff |
|---|---|---|
| 1A–D, 2A, S1–S2 | Draft vector schematic; real emitted plan, actual proof-to-pass evidence | Replace schematic details with verified final IR/plan, theorem IDs / guards / tests from docs/design/formal-verification.md and #173. |
| 2B/D, S3, S5 | First development encoding producer; extend to NUFFT, field/motion/wave, optimizer ablations and whole solves | Reuse src/tests/bench_subspace.py, src/tests/bench_storage.py and existing compiler controls. Implement actual selective pass settings; matched objective, numerics, memory and setup. |
| 2C, S4 | Frozen schedule evaluator exports | Reuse bench/schedule_regret.py and accepted #412 scorer outputs. No draw, selection, threshold, or freeze changes in this branch. Align by exact workload, budget and device; separate development/final. |
| 3A–D | PI-CS/CG-SENSE and cross-framework reference wrappers | Select public cases, compare BART/MRIReco.jl/MRpro where equivalent, capture setup, convergence, RSS/allocator/driver peaks, actual images and differences. See src/tests/bench_bart_t1.py and bench_bart_bloch.py as examples, not evidence for the classical cases. |
| 4B/C, S6 | Automatic vs pinned solver/preconditioner at same residual and objective | Use supported least-squares planning/tuning interfaces and record decisions, reject reasons, tuning costs, repetitions and break-even. CPU-only if appropriate. |
| 5A–D, S7 | PnP, zero-shot and INR PyTorch baseline/reconstruction adapters | Select established source methods, preserve source data/splits/checkpoints/optimizer/stopping, compare forward/backward, gradients, total optimization, memory and outcomes; not a new method tournament. |
| 6C/D, S8–S9 | Deli-CS public stand-in, then raw MRLang Deli-CS and actual APULEIO | First run slice adapter and validate five coefficient conventions. Raw reconstruction uses matching trajectory units, weights, ROVir/calibration, rank, LLR, dictionary and accuracy. Deli-CS upstream already alternates parity in its 2-min subsampling; do not call it the proposed APULEIO mask. |
| 7A–C, S10 | Validated uncertainty, against independent replicas | Start from bench/uncertainty.py and `mrlang.uncertainty`; capture maps/statistics/error/time. Explicit derivative assumptions, conditioning and shared noise sources. Hard atom switching needs full replicas or validated differentiable inference. |
| 7D/S10D | Optional diffusion posterior | Separate posterior uncertainty from acquisition-noise propagation. Only include after validation of the sampler, prior, likelihood and known-truth calibration. |
| Tables S1–S4 | Dataset/config/verification and acquisition manifests | Export as independently readable CSV/JSON; report precise metadata, failures, permissions and verified revisions. |

### Next concrete actions for Claude

1. Keep #412 freeze and #151 priorities intact. Branch is isolated; rebase/merge only after reviewing the validated main revision. Do not reserve the A40 for unapproved exploratory paper runs. CPU verification and public input inventory now.
2. Run Node tests plus Python syntax and focused unit tests in the real lab environment. Validate the first encoding producer on CPU against direct double reference and confirm actual MRLang APIs. Correct any integration drift. No widening tolerances to obtain agreement.
3. Inventory Deli-CS archives and check permissions/digests; obtain one healthy public case's two preprocessed reference volumes and the shared MAT data; validate a slice against the upstream script. Create draft Fig 6/S8 input and send me SVG + underlying manifest. This is deliberately the first image result, before expensive raw MRF reconstruction.
4. On approved hardware, run matched small benchmarks and capture reliable result records; extend each remaining producer according to the table and main Google Doc. Do not silently drop unsupported, inaccurate or OOM results. Pin final commit, settings and cases only after development; no tuning on held-out results.
5. Send the first figure renders and machine-readable data for scientific/editorial review before assembling prose. Exact evaluation and final submission remain gated on accepted development results and dataset permissions.

Local validation of this branch: the Node renderer, matched-record adapter and deterministic mask selection smoke/regression tests pass and all seventeen generated SVGs parse as XML. The current Windows execution environment has no usable Python interpreter/WSL access, no MRLang build and no local Deli-CS dataset: **Python producers are written but not executed or integration-validated here**. No measurements or claims of final empirical results are included. Perform rendering at publication size and vector/PDF export inspection on actual completed figures; the draft SVGs are not final typesetting or submitted figures.
