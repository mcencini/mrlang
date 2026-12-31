# Structured-grid operators and mechanics acceptance

## CPU review

Accept the documented host paths for [#287](https://github.com/mcencini/mrlang/issues/287).
Keep the parent open for device lowering, tiling costs and measured
benefit. Test names below refer to `src/tests/test_<name>.py`.

| Rows | CPU decision and limits |
|---|---|
| 287.01–03 | [Static local terms and bundles](local-sparse-contract.md) cover explicit offsets, field and coefficient gathers, shared routes and decimation. Clamped boundaries require all preimages. Deployment covers the emitted forms. Arbitrary user code has no such guarantee. |
| 287.04 | [TV, TGV, wavelet and learned-filter checks](stencil-adapters.md) support composition. Retain optimized defaults. |
| 287.05–07 | [Periodic fusion](stencil-stages.md) and [time blocking](stencil-halos.md) require the stated reach and ordering. Two Gloo ranks check blocking exchanges and their adjoints on loopback. Keep coupled solves global. |
| 287.08 | [Masked MRI](stencil-mri.md) and the manufactured refinement below establish separate discrete and continuum results. The fastest warm method was convolution on the smallest grid and FFT on the other two. Tiling reduced visible local storage on all three grids but increased runtime and process peaks. |

The [dense guard checks](cpu-guard-correspondence.md) and
[fresh compositions](fresh-cpu-regressions.md) exercise refusal, gradients
and layout. Recomputing all 21 warm medians from the linked MRI archive
gave the same winners and a maximum relative discrepancy of 1.94e-7 or
less against the reference. The archive used separate JIT-disabled
execution children. No physical peer transfers or scanner were tested.

At `a96d4b87` the following passed 40 tests on Linux x86-64-v4 with
PyTorch 2.16 CPU, Python 3.12 and LLVM 18. Use the environment below.

```bash
MRLANG_JIT=1 python -m pytest -q -rs src/tests/test_stencil_{mri,plan,stages,steps,bundle,products}.py
```

## M0 — Mathematical representation and reuse

- [x] Existing read-region and masked diffusion checks (#471, #460).
  `compiler/include/mrlang/Dialect/MRI/LocalStencil.h` maps requested
  tiles to per-term source regions including adjoint preimages.
  `compiler/test/test_local_stencil.py` checks reach.
  `compiler/test/test_local_operator_contract.py` covers masked flux,
  joint derivatives, two-stage halos and remote adjoint contributions.
- [x] Carry [channel routes and shared coefficient slots](local-sparse-contract.md#channel-routes-and-shared-coefficients)
  from the local term representation into `mri.stencil`, its CPU
  lowering and both generated adjoints (`stencil_routes`).
- [x] [Multiply two shifted field samples](local-sparse-contract.md#products-of-two-local-samples)
  and support quadratic expressions with tied fields (`stencil_products`).
- [x] [Mix polynomial degrees and channel counts](local-sparse-contract.md#mixed-degrees-and-independent-factor-channels)
  in one local sum. Check omitted factors, partial derivatives, decimated
  boundaries and bundles (`stencil_mixed`).
- [x] Generate [bounded derivative bundles](local-sparse-contract.md#bounded-derivative-bundles) for mixed
  degrees and replay higher derivatives without JIT (`stencil_bundle_masks`).
- [x] [Apply real and complex smooth penalties and gradients](local-sparse-contract.md#smooth-robust-stencil-responses)
  to stencil sums. Check nested derivatives and JIT-off replay (`stencil_smooth`).
- [x] [Generate local polynomial terms](local-sparse-contract.md#local-polynomial-expressions)
  with decimation and a pullback for every input (`stencil_polynomials`).
- [x] Audit existing operations and [lower nonlinear local expressions](stencil-stages.md).
- [x] Separate the discrete operator from the continuous equation.
  [Face flux](face-flux.md) distinguishes closed or periodic interfaces,
  prescribed values and outward Neumann or Robin data. `_face_flux.py`
  closes an entire edge if either endpoint is inactive. Weight each
  enabled difference **before** its adjoint. Pointwise weighting of a
  Laplacian gives a different operator. See `face_flux`, `mixed_poisson`
  and `dirichlet_poisson` for holes, disconnected masks, seam changes,
  nonzero boundary loads and an unanchored-component refusal.
  Repeating an endpoint alone implies no continuum boundary condition.
- [x] Define legality of adjoint and normal composition, reach, aliasing
  and fusion. The rules below define admissibility. Implementing general
  fused schedules remains in M2.

### Audit and composition rules

The [local contract](local-sparse-contract.md) specifies arbitrary signed
offsets and duplicate contributions. A `LocalStencil.h` term carries input
and output channels and a coefficient slot. The executable `mri.stencil`
in `MRIOps.td` and `LowerToLinalg.cpp` uses scalar or routed channel
fields, static shape, shared or sitewise weights and per-axis zero,
clamp or periodic extension. `_differences.py` expands schemes with constant spacing per
axis. `_vector_differences.py` stacks channels. Masks, pointwise nonlinear
laws and learnable materials compose in Python around generated stencils.
Products of multiple shifted samples lower directly for the same
input channel. Tied fields currently require a private alias copy.
[Decimated CPU stencils](local-sparse-contract.md#decimated-cpu-stencils)
support explicit per-axis strides, including one level of Haar analysis
on odd grids. General nonlinear expressions, multilevel band packing and
automatic lowering of existing filter banks remain open.

| Existing path | Reuse constraint |
| --- | --- |
| `_linop.Gradient`, `mri.grad` | Preserve periodic wrap, scales and channel order. The lowering shares displacement logic. |
| `nets._Conv`, `_wcrr.WCRR` | Preserve stride, temporal padding and learned filters. WCRR composes padded convolutions with their transposes. Its gradient reach doubles the filter radius. Its summed energy is global. |
| `_wavelet.py`, `runtime/wavelet.h` | Retain band placement, decimation, levels and edge rules. An equal-radius shift is insufficient. |
| `_layout.py`, `_places.py`, [whole steps](whole-step.md) | Remap axes, channel labels, boundary data and weights together. Splitting independent axes requires independence throughout the solve. |

Compose only with matching domains, units, axis conventions and pairings.
Reverse factor order for adjoints. Accumulate all preimages with conjugate
weights at the forward output location. Use the real part of the Hermitian
pairing for real parameters and nonlinear derivatives. An affine lift
contributes to the residual, while its constant part has zero field
derivative. A normal may be singular even with nonnegative weights.

Trace output requests backwards through **every** factor, including masks
and intermediate extensions. A dense transform or global reduction can
make the composite nonlocal. Fuse only if every required value remains
available, each output has one writer or a valid reduction, and precision,
reduction and update-order contracts survive. No in-place overwrite of
live halo reads. `_stencil._Apply` copies overlapping operands before
restricted reads and creates fresh output (`stencil`). Circular FFT
convolution requires translation invariance on periodic axes with matching
origin and normalization. Other extensions require their exact padding,
restriction and transposes. Variable coefficients generally break invariance.

## M1 — Generated lowering and derivatives

- [x] Existing scalar lowering, derivatives and batching (#478–#510,
  #574, #587, #601), differences and flux (#518, #536, #544), strain
  and material derivatives (#550, #557, #564, #614, #620).
  See `compiler/test/test_stencil_lowering.py`, `stencil`, `differences`,
  `vector_differences`, `face_flux`, `elasticity`, `anisotropic`,
  `finite_strain` and `anisotropic_stvk`.
- [ ] General CPU/GPU AOT lowering. CPU JIT supports explicit offsets
  in 2D and 3D compositions. [CPU bundles](local-sparse-contract.md#prebuilt-cpu-stencil-bundles)
  deploy observed forms and their adjoints without a local compiler
  (`stencil_bundle`). Device deployment remains open. See the measured CPU choices above.
- [x] [Generated routed adjoints](stencil-stages.md) and nonlinear derivatives without avoidable
  intermediates. Field gathers and `by_weights` reductions handle
  multiplicities. Nonlinear JVPs and VJPs compose around them. Gradient
  stacks and flux arrays remain materialized. General parallel reductions
  and race freedom need validation.
- [x] [Integrate TV, TGV, wavelets and learned priors](stencil-adapters.md). `smooth_tv` exercises reconstruction
  and implicit gradients. `differences` and `vector_differences` compare
  TV and TGV components. Existing optimized implementations remain.
  General substitution and performance parity are open.

## M2 — Fusion and scheduling

- [x] Existing [finite CG and shifted equilibrium](grid-elasticity.md)
  (#627, #637). See `elastic_steps` and `elastic_equilibrium`.
  [Finite strain](grid-finite-strain.md) adds `mr.elastic_equilibrium`
  with supports and reactions (`elastic_equilibrium_api`).
- [ ] Propagate reach, fuse and tile. [Scalar CPU plans](stencil-planning.md)
  price repeated stencil halos and tiled energy. [Periodic fusion](stencil-stages.md#composing-periodic-taps) eliminates a constant-coefficient intermediate. Device costs remain open.
- [x] Coordinate partitioning with #258. [Synchronous CPU halos](stencil-halos.md)
  use balanced ownership, blocking Gloo exchanges and a shrinking valid
  region for each Jacobi block. Check remote adjoints and one-sided sends.
  No asynchronous overlap, independent tile solves or GPU claim.
- [x] [Generic solver and derivative planning controls](stencil-planning.md)
  for supported scalar recurrences. Account for reserved solver vectors,
  select a legal representation under memory pressure and refuse stale
  weights or infeasible pins. The solver and update order stay fixed.

## M3 — Applications

- [x] Demonstrate the same primitive in reconstruction and variable-coefficient
  diffusion. [Paired test](../../src/tests/test_face_applications.py)
  uses the same generated forward differences, adjoints, face mask and
  spatial weights on a perforated 4 × 6 grid. For `K = Dᴴ W D + 0.125 I`,
  solve `(Aᴴ A + K)x = Aᴴ y` with three-coil Cartesian SENSE and
  `K u = masked_load` with shifted diffusion. The mask only restricts
  regularization in the image solve. Independent complex128 DFT and
  edge matrices check both complex64 original residuals within 5e-6,
  solutions and pullbacks for both the input and the weights. Separately, periodic FP64
  diffusion of `sin(y)+sin(x)` with midpoint conductivity `2+cos(t)`
  in direction t checks second-order refinement on 8², 16² and 32²
  grids. The manufactured solution tests discretization accuracy.
- [x] Evaluate CPU performance and programmability with the [load sequence](mechanics-integration.md)
  and [three MRI grids and radii](stencil-mri.md). Compare equivalent
  library and generated routes under both budgets. Device measurements
  remain separate.

## Reproduce and qualify the evidence

With built CPU libraries, LLVM 18 and `mrlang-opt` available, run from
the repository root. Check for skipped compiler tests.

```bash
export PYTHONPATH="$PWD/src:$PWD/src/tests" MRLANG_JIT=1
export MRLANG_OPT="$PWD/build/compiler/mrlang-opt" CUDA_VISIBLE_DEVICES=''
python -m pytest -q src/tests/test_{face_applications,dirichlet_poisson,mixed_poisson}.py
python -m pytest -q src/tests/test_{stencil,stencil_routes,stencil_products,stencil_polynomials,stencil_mixed,stencil_smooth,stencil_strides,differences,vector_differences,face_flux,smooth_tv}.py
python -m pytest -q src/tests/test_{elastic_steps,elastic_equilibrium,elastic_equilibrium_api}.py
python -m pytest -q compiler/test/test_{local_stencil,stencil_lowering}.py
MRLANG_LOCAL_SEED=287 python compiler/test/test_local_operator_contract.py -v
```

The paired and boundary suite passed nine tests on CPU. The seeded
contract passed six tests and local reach passed 45 subtests. Remaining
commands are pointers to additional coverage. Vary the seed for fresh
reference compositions. These checks cover tiny
and odd grids, complex adjoints, finite differences, nested derivatives,
invalid inputs and complete solves. Spacing varies by axis only.
[Formal checks](formal-verification.md#stencil-reads-and-the-transpose-173-287)
cover single-axis read relations and finite edge sums and partitions.
From `verification` run `lake build` then
`lake env python3 diagnostics/check_stencil_clamp.py`. General composed
halo schedules, nonlinear differentiation through lowering, machine
arithmetic and PDE accuracy do not follow from these proofs.
