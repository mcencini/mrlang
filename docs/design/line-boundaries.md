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

## Integration still owed

* Describe a contraction at either end of the line-chain plan rather than
  recognizing a wave product. The paired single-transform normal already
  knows a voxelwise `Mix`; `runtime/common/rules.h::Lines` must admit the
  one-sided and multistage cases only when the emitter can lower them.
* Connect the two functors to the first and last pass in `EmitLines.cpp`,
  respecting crop/pad coordinates, strides and the writer's row schedule.
  Preserve existing single-transform model kernels. A chain with a sample
  matrix in the middle must preserve the independent item axes at both ends.
* Build and validate the generated processor and simulated card passes on
  forward, adjoint and normal products, with exact-double references and
  fresh seeds. Select only admitted schedules. Reuse AOT pass kinds rather
  than creating a named form for every encoding. Measure full time and peak
  memory in both unrestricted and constrained cases. Compact/generated maps,
  live weights and unsupported layouts stay on the original path until the
  new pass explicitly supports them.

This draft is not yet a change to the selected operator schedule. In
particular it does not yet close the wave-with-map-sets cut in the census.
