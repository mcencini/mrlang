# Map banks at the gridded transform boundary

The gridded transform already streams one coil and one coefficient through
one padded volume. Its first load and last store consume pointwise weights
(`compiler/lib/Dialect/MRI/EmitLines.cpp::emitGridded`,
`runtime/cuda/lines/grid.cuh`). The coefficient stride is selected before the
spatial pass, so a bank which varies with the coefficient can run with the
same fine-grid working set as a bank shared between coefficients. Narrow
complex pairs are read by the existing `pair_of` functor instead of widening
a bank. No new FFT, gridding implementation or table of products at run time
is needed.

The AOT catalogue now completes both layouts of that pointwise boundary
when a temporal basis is present, in full precision and narrow pairs, with
and without a voxelwise phase for each segment. This includes forward,
adjoint and normal forms. The compiler chooses the existing shared gridded
pass; no expanded coefficient map bank is needed. The catalog entry is a
family of layouts of one boundary, not a separate kernel algorithm for a
particular acquisition.

The targeted host simulations compare all three operations against direct
complex128 sums on 16 fresh randomized non-square volumes, coefficients,
maps, samples, and partial-grid masks. A separate set of 256 fresh seeds
checks native CPU transforms against the same independent sums and exercises
the actual card planner against the AOT catalog. The smaller threaded set
keeps the CPU emulation of GPU launches from dominating the host suite. Device performance and actual peak memory remain to be
measured under unrestricted and tight budgets on the A40. Dense mixing of
several input sets across each coil is a separate contraction boundary, which
requires integration of the reusable line-boundary lowering from #179. The
current change makes no claim to close those cuts.
