# Performance strategies to carry over from bartorch

Source: `pulserver/bartorch` at `f1f90a5`, read on 2026-12-22 (`AGENTS.md`,
`docs/developer-guide/internals/design/composed-encodings.md`,
`nonlinear-fusion.md`, `docs/technical-reference/performance.md`). This is an
inventory of *strategies*, with what each one requires from the mrlang IR and
runtime. Kernels may be rewritten; the strategies should not be rediscovered.
Timings quoted are bartorch's own recorded figures, not re-measured here.

> **Principle (Matteo, 2026-12-22).** Reference code (BART, bartorch,
> FINUFFT, riesling) is used for correctness and so that known performance
> tricks need not be rediscovered. It is the starting point, not the limit:
> bartorch, FINUFFT and PyTorch are the baselines every benchmark compares
> against, and the aim is to beat them.

## 1. One encoding form, one executor

Every supported MRI encoding reduces to

```
y[c, t, k] = sum_a  O[a, t](k) . T_t( I[c, a, t](r) . x[a](r) )(k)
```

with `I` the image-side element-wise factor (maps, segment weights, echo or
shot phase), `T` the transform (FFT, NUFFT, wave), `O` the k-space factor
(pattern, density weights, subspace basis, slice phase) and `sum_a` a
contraction (subspace coefficients, field-correction segments, SMS slices,
map sets). SENSE, subspace, field correction, SMS, echo phase and multishot
are rows of one table, executed by one slab executor (`src/csrc/ops/sense.c`,
`grid.c`, `nufft_finufft.c`).

Needs from mrlang: an `encoding` op in the IR carrying exactly this record
(factors with their axes, the transform, the contraction), and a matching
pass that lowers compositions of diagonals, sums and contractions around a
transform into it. The roles of axes (batch, coil, contraction, frame) are
part of the type, not a convention in comments.

## 2. Matching on the written composition, lazily

`@` and `+` build a description only. The planner sees the whole expression
when the operator is first used, so `sum_l diag(b_l) E diag(c_l)` written by
hand lowers to one encoding with a contraction instead of L chains. A
subgraph that does not fit stays a plain chain and the fused parts around it
are unaffected.

Needs: deferred lowering (already the natural MLIR model) and partial
matching, so a non-matching leaf does not disable fusion elsewhere.

## 3. The plan is never silent

A fallback returns the same numbers several times slower, so `A.plan` names
the transform, the factors, the contraction, the streaming, the normal kernel
and the executor that actually ran, read back from native counters. Tests
assert the plan as well as the value: bartorch's first native field correction
passed every correctness test while silently falling back.

Needs: every lowering decision recorded in the compile report, and runtime
counters per executor path that tests can read.

## 4. Fast normal operator through a precomputed kernel

The normal `A^H A` collapses the k-space side once, at build time:

```
K[a', a](place) = sum_t sum_(k at place) conj(O[a', t](k)) . O[a, t](k)
```

- FFT: a pattern-and-basis kernel per kept grid point.
- NUFFT: a Toeplitz point spread function on the 2x grid, i.e. an adjoint
  transform of the pair weights; packed upper triangle over `(a', a)`, real
  when the pair products are real, optionally stored in bfloat16.
- Cosets: the 2x-grid convolution is applied a coset at a time; an axis whose
  coordinates are all integers is detected as Cartesian and not oversampled
  (4 cosets instead of 8 for stack-of-stars), and decouples into batched 2D
  problems when the in-plane trajectory repeats.
- No kernel exists when an image-side factor varies along a frame axis; the
  normal is then applied frame by frame inside the coil loop.

Recorded effect: on CPU the PSF normal is about 1.4x faster than the
transform pair for 2D radial; on an RTX 4060 the pair is cheap enough that
the two are within each other's scatter. So the choice is a cost-model
decision per device, not a fixed rule.

Needs: `normal` as a first-class derived op with alternative lowerings
(pair, Toeplitz, pattern kernel), a build-time "setup" stage distinct from
per-application execution, and kernel storage attributes (packed, real,
reduced precision).

## 5. Basis placement

A subspace basis `Phi(t, a)` is one number per frame and coefficient, so it
commutes with the transform and is placed on the k-space side: `K` transforms
per coil instead of `T`, and it enters the normal kernel. A per-voxel phase
per frame cannot move. A trajectory that varies across frames is one plan
over the raveled point set, not one plan per frame.

Needs: a commutation rule in the rewrite set (frame-only factors move across
the transform) and trajectories typed by which axes they index.

## 6. Fusion into transform callbacks

A factor adjacent to the transform is folded into the FFT's load and store
callbacks (cuFFTDx-style, linked with device LTO: `fft_callbacks.cu`,
`fft_callbacks_lto.cu`), and consecutive factors on one side merge into one
pass. A factor that cannot be folded becomes one fused element-wise kernel
(`kernels.cu`, `paired.cu`, `octet.cu`), never a separate step.

Needs: this is the main job for generated code. Element-wise chains should
be fused by the compiler (the MLIR spike in `spike/` shows linalg doing
this), and transforms need load/store hooks the generated code can fill.

## 7. Streaming and placement

Any axis that no factor or contraction mixes (coils, batches, kernel-stack
items) is walked a slab at a time; the default slab is the memory-minimal
one. Shared factors are uploaded once, per-coil data is streamed, compressed
factors (coil kernels, coset functions) are inflated per slab. Around each
application staging memory is page-locked, two streams run overlapping slabs
(the "dual stream"), and the cache is handed back afterwards. The
mri2qmap-bartorch README describes the same pattern at scale: a 256^3 MRF
reconstruction on an 8 GB card, with volumes in host memory and the card used
only inside the operators.

Recorded caveat: on the 2D radial benchmark one, two and four streams were
indistinguishable, so the dual stream pays for host-to-device traffic on
large volumes, not for small in-card problems.

Needs: a storage record per resource (host, page-locked host, device;
whole or compressed; shared or per-slab) and a schedule in the execution
plan (slab axis, slab size, number of streams) with a memory budget.

## 8. Stream ordering instead of synchronisation

A torch CUDA tensor crosses the ABI as a pointer. Ordering with torch is two
events per call (`bartorch_cuda_wait_for_stream`,
`bartorch_cuda_signal_stream`), not a device-wide synchronise.

Needs: the runtime ABI carries stream and event handles; equivalent
primitives must be found per GPU API (Metal command buffers, Vulkan
semaphores, SYCL events).

## 9. No torch or Python in compiled code

The library exports a C ABI only; torch owns every tensor and the library
sees pointers and dimension vectors. One wheel per platform serves every
interpreter and torch version. BLAS, LAPACK and FFT are resolved at import
from libraries already in the process (MKL, torch's, SciPy's), and the
OpenMP runtime is torch's, never a second copy.

Needs: the same rule. It also constrains MLIR: generated code must not bring
its own OpenMP or FFT runtime into the process.

## 10. Numerical policy

Everything is `complex64`. NUFFT defaults to tolerance 1e-3 at oversampling
1.25 because a reconstruction is held to its data, not to its transform;
calibration steps run at high accuracy. Reduced precision (bfloat16, or
float16 where a card lacks it) halves transfers and kernel storage. SIMD
levels of FINUFFT are separate modules picked at load (most of the gain is
already at x86-64-v2).

Needs: tolerance and precision as plan attributes with explicit policy
(`strict` forbids changing them), and per-device capability records.

## 11. Nonlinear fusion

Each nonlinear operator supplies its derivative as a bundle at the
linearisation point; compositions follow the chain rule; a planner rewrites a
coil composition so the encoding is applied once per Gauss-Newton step as its
normal operator. Recorded gain: about 1.5x on non-Cartesian, none on
Cartesian.

Needs: `linearize` producing a linop graph that goes through the same
matching as any other, so the encoding normal is reused across iterations
while its resources are unchanged.

## 12. Backward is the adjoint

Torch stores conjugate Wirtinger gradients: the backward of `y = A x` is
`A^H g`, not the transpose. A real-valued test cannot see the difference.

Needs: complex-valued gradient tests for every operator exposed to autograd.

# Learned operators: what made the mri2qmap denoiser fast

Source: `mcencini/mri2qmap-bartorch` at `079d9d1` (`src/mri2qmap/denoiser.py`,
`models/unet.py`) and `bartorch.learning` (`_patches.py`, `_groupnorm.py`,
`_neighborhood.py`, `src/csrc/ops/groupnorm.cu`, `attention.cu`). Figures are
the ones recorded in that code's docstrings, measured on an A40.

Note that this denoiser works on real-valued weighted images, three contrasts
per cube. Nothing in it is specific to complex data.

## 13. The volume stays on the host; the card sees cubes

`bartorch.learning.Patchwise` copies 64^3 cubes to the card a batch at a
time while the 256^3 volume stays in host memory. Cubes that are zero
throughout never reach the network. The patch grid is rolled by a random
circular offset each iteration so seams move, with a seed of its own so two
runs see the same seams. The intensity gain is applied to each piece as it is
sent, not to the whole volume. After the denoiser the card's cache is
released, because the encoding and projection run next and an 8 GB card
would otherwise page.

Needs: this is the slab executor of section 7 applied to a learned operator.
The schedule must express tiles with a shift, a skip predicate, per-tile
pre and post element-wise work, and a memory budget shared by all operators
inside one solver iteration, not one per operator.

## 14. Mixed precision by layer type

Convolutions are held and run in float16; normalisations, embeddings and
attention weights stay in float32. Half the weight memory, same arithmetic
as the reference mixed-precision inference.

Needs: precision as an attribute of each op and each resource, not of the
whole graph, with a policy that says which op kinds may be reduced.

## 15. Fused kernels around the convolutions, not instead of them

- Group norm, its scale and shift, and SiLU run as one pass with float32
  statistics (`group_norm_silu`), in contiguous and channels-last layouts.
- Full attention goes through a fused kernel that never writes the
  `(t, t)` weights out; neighbourhood attention over a 3D window has its own
  CUDA passes with a hand-written backward.
- The convolutions themselves stay cuDNN's.

Needs: learned operators are mostly opaque external calls (cuDNN, a torch
module) with declared workspace and precision. Generated code covers what
sits between them: a reduction followed by an element-wise map (group norm
plus activation) is the pattern, which is more than the element-wise fusion
the spike shows. The fused group norm has no backward and falls back to
PyTorch when autograd is on, so an op needs separate inference and training
lowerings, or a VJP.

## 16. Batch what shares a pass

The three contrasts of a cube go through the network in one pass with their
labels: 109 ms per cube instead of 126 ms, for about 0.8 GiB more
activations. Conditioning tensors are kept on the card so a pass copies
nothing small from the host.

Needs: batching is a schedule choice traded against the memory budget.

## 17. Measured and rejected

- CUDA graphs: idle time between kernels fell from 16 % to 3 % of a call,
  but the stage went from 74.8 s to 72.2 s while peak memory rose by about
  700 MiB, past a 6 GiB budget. Off by default.
- cuDNN autotune: 21 s of search in a 30 s first call, and later calls no
  faster (8.6 s against 8.7 s). Off by default.

Needs: launch overhead is not where the time goes for 3D networks; memory
is the binding constraint. The cost model should weigh memory first, as the
roadmap already says, and optional strategies must be measurable per card.

## 18. A smaller network

The distilled student is 36 MB against the 563 MB teacher. This is a
modelling choice outside the compiler, listed because it is one of the
larger wins.

# Indigo (second-hand, not read here)

From the coordinator's reading of a summary of the IPDPS 2018 paper: Indigo
reorders the operator tree so the matrices around the FFT can be merged, and
uses structure for adjoints. When a merged matrix has at most one nonzero
per row its adjoint can write without atomics; the paper credits that and
an explicit transpose, together, with 10x on that adjoint and 2x overall.
The analogue here would be operator properties in the IR (row and column
sparsity structure of gridding and sampling operators) that let the
lowering pick an atomics-free scatter. The Indigo repository and its
license were not checked.

# Signal models the compiler can see into

Source: `pulserver/blochsim` at `66049a9` (`AGENTS.md`, `_operator.py`,
`_subspace.py`, `sequence/_description.py`). Requirement from Matteo
(2026-12-22): the compiler should be aware of BlochSim models.

## 19. What BlochSim already separates

- **A sequence is data, a kernel is code.** `SequenceDescription` is an event
  stream (`WAIT`, `RF`, `ADC`, with gradient and spoiling actions) in the
  numbering of Pulserver's SEQDESC streams. The EPG kernels interpret it.
  A new sequence does not need a new kernel.
- **Structure is compiled, values are rebound.** A "layout" fixes what is
  compiled (pools, how a pulse is formed, per-voxel maps or not, problems
  per thread, one train or several); every other switch is read at run time.
  The model binding resolves a protocol's structure once and rebinds values
  per call.
- **One source, three modes.** The loops are written once over a number
  type: at `float` they are the forward simulation, at a dual number the
  Jacobian-vector product. Adjoints replay from checkpoints kept every few
  events.
- **Voxel-diagonal operator.** `ModelOperator` maps `(..., channels)` to
  `(..., contrasts)`; `J d` is one forward-mode pass and `J^H v` one
  reverse-mode pass. Proton density and receive phase are one complex
  amplitude multiplying the output. Parameters have bounds with a
  free-variable transform.
- **Card kernels are also compiled for the host**, which is how the GPU path
  is tested on a machine with no card. Physics changes are pinned to
  references outside BlochSim.

## 20. What "aware" should mean in the IR

A `signal_model` op (nonlinear) that carries the sequence description as a
resource, the tissue inputs with their roles (unknown map, fixed map,
scalar), the amplitude channel and the bounds, and declares these
properties:

| Property | What the compiler may do with it |
| --- | --- |
| voxel-diagonal | run it under any slab or tile schedule; commute it with per-voxel operators |
| output axis is the frame axis | compose with a temporal basis so the basis moves to the k-space side (section 5) and only `K` coefficients are encoded |
| linear in the complex amplitude | solve the amplitude in closed form (variable projection) instead of iterating on it |
| Jacobian is voxel-diagonal | in Gauss-Newton, `J^H E^H E J` reuses the encoding's normal kernel across iterations (section 11) |
| structure versus values | a change of flip angles or timings rebinds a resource; only a change of layout recompiles |

`linearize` of the op yields a linop whose apply and adjoint lower to the
JVP and VJP kernels. Lowering in two stages: first call BlochSim's existing
CPU and CUDA kernels as an external op; later, generate the EPG kernel from
MLIR for the GPUs BlochSim does not cover. Because the sequence is data, that
is a handful of kernels per device, not one per sequence. The "one source
over a number type" structure is the thing to preserve: forward, JVP and
VJP should come from one description.

Status: the second stage exists for T1, T2, B1, B0, T2', inversion efficiency,
diffusion and slice profiles. `mri.epg` carries the
sequence as tables and lowers to vector code on the CPU (16 voxels at a time)
and to one thread per voxel on CUDA, with signal and derivatives from one
emitter (`LowerEPG.cpp`). `linearize` stores the Jacobian as a matrix per
voxel, a factor like any other, so `J^H E^H E J` fuses without a special
case. The stored Jacobian replaces the JVP and VJP kernels unless it does not
fit in memory. Exchange and flow are not covered.

Open point: BlochSim's kernels are reached through Python extension modules
today. A native entry point (like bartorch's C interface) is needed before a
native solver loop can call them without returning to Python.

# User-written torch operators

Requirement from Matteo (2026-12-22): keep interoperability with pure torch
operators a user writes for quick prototyping, everywhere.

## 21. Three levels, one operator interface

1. **Opaque (works from day one).** Any callable or `nn.Module` wraps as an
   operator with declared shapes. For a linear one the adjoint is either
   supplied or derived by autograd, and `check_adjoint` is the test that the
   declaration is true. In the IR it is an `external` op: the compiler
   assumes nothing beyond what is declared and never looks inside. The
   reference prototype's `linop.Custom` and `nlop.Function` have these
   semantics.
2. **Registered.** The same operator name gets a compiled kernel through the
   kernel registry. User code does not change; the plan changes.
3. **Captured (to investigate).** An operator written in a restricted torch
   subset could be imported into MLIR through torch-mlir and then fused like
   any other. Not verified: its handling of complex tensors, and whether it
   can be shipped in wheels. Nothing should depend on it.

Execution with an opaque op: the graph runs as native segments with a
callback between them. Tensors are PyTorch's on both sides, so the boundary
costs a call, not a copy. A solver whose model is fully native iterates
natively; one opaque op in the loop means the loop is driven with a callback
per iteration. Gradients need nothing special: native segments are
`torch.autograd.Function`s (as in the spike) and the user's operator is
ordinary torch, so the autograd tape joins them.

The plan report must show each opaque op, what fusion it interrupts
(for example an encoding that can no longer take its normal kernel), and a
runtime counter of callbacks, for the reason in section 3.
