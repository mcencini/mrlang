# Dense contractions at line-pass boundaries (in progress)

A spatial pass chain may have an independent, voxelwise linear map at its
first load or last store. This includes coil-set mixing and the Jacobian of
a voxel model. The spatial coordinates are unchanged at that boundary, so
there is no need to write the result of the contraction to a bank of coil
images before transforming it. On an adjoint, a value that the last pass
writes can be distributed through the conjugate column weights directly.

The first reusable primitive is `runtime/common/line_boundary.h`. It uses
one descriptor for row, column, independent item and contiguous spatial
voxel axes, with independent strides in logical entries. A weight may be
shared along an axis; the image's writable axes cannot overlap. Permuted
leading axes need no copy. The host checks addressed spans and arithmetic
overflow. A pass owns a row and threads own individual voxels; when several
rows accumulate into the same result their stores must be ordered or use
separate partials. The load and store use the caller's native scalar and
weight reader, so there is no expanded map bank or generic table of factors
in an inner loop. They follow the existing voxelwise Mix load/store in
`compiler/lib/Dialect/MRI/EmitLines.cpp`; the narrow-map reader in
`runtime/cuda/lines/lines.cuh::pair_of` will be reused by its consumer.

The byte guard compares the full unpadded intermediate against a padded
bank of row/item tiles and other simultaneously live scratch. A fitting
schedule is not necessarily fast, and this estimate does not replace the
planner's traffic and arithmetic counts or the measured A40 peak. The
first native test checks the arithmetic against independent double sums,
the adjoint identity, gaps, shared/permuted layouts, and byte/overflow
admission. It does not execute a generated spatial transform or prove a
performance improvement.

## First lowering (draft)

The shared rules admit a dense, leading-axis Mix at the start of a
multistage spatial chain, its adjoint at the end, or both around a turned
chain. The line emitter uses the same descriptor in the first load and
last store, before/after any spatial padding/crop. One transformed row is
live at a time; ordered row stores produce the adjoint without a bank of
coil images. The initial lowering accepts complex64 contiguous map banks
and image operands, with no independent item axes. Input/output and map
bank/output overlap, unsupported strides and schedules that do not reduce
the intermediate working set decline before writes. Other forms use the
existing path. The catalog derives boundary variants from already supported
spatial chains, including plain kernels for declined line schedules. The
forward and adjoint of the same operator may have distinct Python handles
(`_linop.bare`); use `_linop.same` to preserve the shared map operand in
normal forms rather than comparing handle identity. Check both parities of
forward, adjoint and normal forms in the catalog.

The CPU library target previously declined a standalone innermost-row
transform (`pass_row` was a stub). The shared line template now implements
that general pass in natural frequency order using the existing `RowAt`,
`load_at`/`store_at`, cache-sized `shared_panel`, `over_threads` and batched
`transformed` helpers in `runtime/cuda/lines/lines.cuh`. Centering signs,
padding/crop and weights retain the same functor semantics as `row_block`.
The extra live storage is one bounded panel per worker, in addition to the
intermediate volume and the FFT backend's working set. No GPU device code
changes and no product-specific transform are needed.

The draft adds fresh randomized checks of the common rule and the native
contraction, as well as generated processor and simulated-card forward,
adjoint and normal tests against complex128 FFT and contraction references.
The latter must pass the full compiler build and host tests before the
draft is ready for the A40. No cut or performance gain is counted as
validated merely because the rule recognizes it.

## Next steps

* Preserve independent item axes through a middle sample matrix; support
  compact/generated maps, live weights and additional layouts without
  expanding them. Keep the existing single-transform model kernels.
* Complete generated host validation and exercise the catalog fallback.
  Then measure full time and peak memory in both unrestricted and
  constrained cases. Recount the actual selected cuts, not just rules.
