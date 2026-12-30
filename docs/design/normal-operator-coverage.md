# Which acquisitions have which normal operator

An acquisition is four independent choices.  The normal operator `E.N` follows
from them by rule, and `E.N.plan()` says which rule applied.  "Applications"
means forward then adjoint: correct, but with samples at run time.

## 1. How space is sampled

| Sampling | Normal operator | State |
|---|---|---|
| Cartesian 2-D, 3-D, mask | mask squared between two FFTs, one fused kernel | yes; transforms every axis. Skipping the axes the mask does not vary along (bartorch `_CartesianNative`) is written and tested (`_linop.SKIP_CONSTANT_AXES`) but off: on the CPU the transform along inner axes measured no faster, and 2.6 times slower at 96^3 |
| Cartesian, table of phase encodes or of single grid points (`positions=`) | counts on the image's grid between two FFTs | yes (`mr.Sampled`); gather and scatter of the forward are PyTorch calls |
| Non-Cartesian 2-D, 3-D (`traj=`) | Toeplitz: 2^d frequency sets at image size, or the doubled grid in 1-D and 2-D on a card | yes |
| Stack (2-D non-Cartesian, Cartesian kz) | found from the trajectory: 4 sets instead of 8 | yes; a full stack (every kz, same spokes and weights, bartorch `_stack`) becomes 2-D transforms and an FFT along z, with one 2-D function for all slices; with positions missing, or with a basis, it stays 3-D with 4 sets |
| Gridded samples given as a trajectory (after iGROG) | found from the trajectory: one set, the Cartesian normal | yes |
| Wave | point-spread function along the readout, then Cartesian (bartorch `_WaveNative`) | yes: `mr.Wave`, a product of existing operators, one generated kernel for forward, adjoint and normal; with a pattern, or the acquired phase encodes as `positions=` (the gather of `mr.Sampled` after the chain), and a temporal basis. The normal is the closed form: the pattern, the basis or the positions collapse into one function between the phase-encode transforms (a packed matrix with a basis), one kernel. For whole readouts that function has one value, or matrix, a readout, and a volume's phase is two factors (`_wave._line_normal`); slices with maps, phases and a wave of their own are in the matrix, and the coefficients of a slice share its map |

## 2. Extra axes (frames, contrasts, respiratory or cardiac phases)

Each extra axis is one of three things.

| Axis is | Cartesian | Non-Cartesian |
|---|---|---|
| sampled item by item (cine without a basis, slices) | yes: a mask per item, fused; one alike along the readout without the transform there, in one pass (`_layout.series`) | yes: `basis=(None,)`, a transform per item, one bank of maps. In 2-D the normal is one kernel per frequency set for all the items, their functions side by side under one coil loop (CPU, 8 coils, 6 items, 128^2: 9.1 to 6.5 ms, 4 kernels for 24); in 3-D item by item (equal on the CPU at 48^3; not measured on a card) |
| weighted (soft gating) | yes: a mask with values | yes: `weights=` |
| compressed by a subspace | yes: matrix per k-space place, never the frames; in 2-D, where whole lines are sampled, without the transform along the readout, in one pass (`_layout.series`) | yes: packed upper triangle per frequency, real for a real basis |
| several subspaces at once (multitasking) | yes: `basis=(B1, B2)`, contracted together | yes |
| subspace along one axis, items along another | yes: `basis=(B1, None)`. In 2-D one operator for all the items: the image as (coefficients, items, grid), one coil loop, one kernel with a packed matrix per item and sample (CPU: 0.17 against 0.39 ms at 16^2); the normal of larger ones item by item, as the kernel reads maps written out for every item and coefficient (`_encodings._coefficients_together`; A40, 8 contrasts of 256^2, 4 coefficients, 8 coils, random points: 7.8 to 2.4 ms, 96 to 32 MiB). In 3-D item by item, which is 25 % faster on the CPU (48x64x64); not measured on a card. In 2-D with whole lines in one pass (`_layout.series`; A40, 8 contrasts of 256^2, 4 coefficients, 8 coils: 7.7 to 0.41 ms) | yes: a function per item |

The rule (`_encodings._over_axes`, after bartorch's encoding axes): the
function has one entry per pair of coefficients of all contracted axes
together (packed, real when every basis is), and one such function per item
of the axes that are not contracted.  Still to do: the items run one after
the other, each with its own coil loop and, on a card, its own cuFINUFFT plan
(bartorch shares one coil loop); the image is permuted (a copy) when item
axes are not in front.

## 3. Evolution along the readout (off-resonance, T2*)

Segments: `sum_l diag(b_l) E diag(c_l)`.  Over a NUFFT they are a basis along
the samples and the normal is a Toeplitz function per pair of segments
(bartorch `_SegmentedSense`); on a grid the normal is the applications.
`mr.Segmented(E, b, c)` and `mr.FieldCorrected(E, field_map, readout_time)`
(as few segments as an accuracy needs, or a given number
fitted by mri-nufft, as bartorch; exact and without segments for echo-planar
imaging, `regular-undersampling.md`): over `Sense(maps, traj=...)` the one-operator
form, each frequency set one kernel with the segment weights inside;
elsewhere the sum of the chains.  Over a Cartesian `Sense(maps, mask=...)` the segments go through one coil
loop and one transform (`b` adds them at every sample, a matrix of one row),
forward, adjoint and normal each one kernel. On the CPU that is faster only
while the stack of coils x segments x voxels is small (4 coils, 32^2, 8
segments: 0.2 against 0.8 ms; 8 coils, 192^2: 2 to 3 times slower than the
chains), so it is the default under 1 MiB and `form="basis"` asks for it;
not measured on a card. `mr.Segmented` over `mr.Wave` (no basis) does the
same through the wave's coil loop, transforms and point-spread function,
under the same rule (4 coils, 32x48, 8 segments: 0.28 against 1.34 ms;
8 coils, 192x256: about 2 times slower than the chains).

## 4. Coils

| | State |
|---|---|
| one set of maps, whole or in slabs, in host memory, as bfloat16 | yes |
| maps as k-space kernels inflated per slab | yes |
| several sets of maps, SMS slices | yes: `mr.Sense(maps, sets=True)` (a matrix per voxel from sets to coils before the transform) and `slice_phase=` for SMS (Cartesian: the slices added after the transform by a row of phases; with a trajectory: the phases are a basis along the samples, so the normal is the frequency sets with a function per pair of slices and the maps inside); beside any other axes, frames, contrasts, one basis or several, also with positions and in `mr.Wave`: the image is `(items, sets, coefficients, *spatial)`, and with phases the normal has one packed matrix over sets and coefficients at every sample. In the non-Cartesian normal the matrix stays outside the frequency sets: inside every set (one kernel each, no bank of coil images) measured slower on the CPU (8 coils, 2 sets of maps: 128^2 2.5 against 1.2 ms, 48^3 28 against 12 ms; with 3 coefficients 215 against 146 ms), so it would only be a way to save memory on a card |

## Hand-fused kernels from bartorch (NVIDIA cards)

The rule: a hand-fused combination stays only where it measures clearly faster than the
generated form.  bartorch's octet and pair kernels (`src/csrc/ops/octet.cu`, `paired.cu`)
were here until 2026-12-25 and are not any more: rules-in-mlir.md, "Pairs and octet".

## Function kept only where the samples reach

bartorch's `compress_psf` and `spread_mask` (src/csrc/substitute/nufft_finufft.c).
The compiler's packed matrix takes a table of places (`mri.mix %w at %places
{packed = true}`): weights `(entries, kept)`, an int32 per place of the grid
giving its column, negative where the matrix is zero. One table serves all
the frequency sets.

| Where | State |
|---|---|
| Samples given on the grid (`positions=`) with a basis | yes, exact, and by default: only sampled places hold a matrix, and with whole readouts the plane is no longer repeated along them. Used when the table (4 bytes a voxel) is less than what it saves |
| Non-Cartesian with a basis, sets resident or streamed | yes, `compress=True` or `low_memory=True`. Mask: the cells a kernel of FINUFFT's width covers on each set's grid, marked directly instead of spread by FINUFFT. bartorch's rule decides whether it pays (dropped fraction x entries x element x sets against 4 bytes) |
| Without a basis | no: one real value a place is not worth a table (bartorch's rule says the same) |
| Pair kernels | no: they keep the eight sets whole on the card |

What the non-Cartesian form drops is small but not zero. Measured on the CPU
(3 coefficients): radial through the centre, 64^2 and 32^3, 0.5 to 0.9 % of
A^H A on white noise and 3e-8 on a smooth object; centre-out spokes in one
corner of k-space, 0.7 to 1.2 % with 13 to 26 % of the grid kept. Time is
unchanged (32^3: 4.7 to 3.6 ms, 48^3: 11.0 to 11.9 ms). That is why it is
not on by default here, where bartorch has it on. Not run on a card.

## CPU default in 3-D (2026-12-23)

Off the grid along three axes, without a basis, the normal on the CPU is
now the convolution on the zero-filled grid, run by the compiler's line
kernels as panels (`lines_cpu_<level>.so`; `NUFFT._panels`), where the
frequency sets were: 4 coils 96^3, 4 threads, 70 ms against 117 to 132.
`toeplitz="sets"` asks for the sets. With a basis, in 2-D, with whole
coordinates along an axis and wherever that library is not built, the
sets remain. Source of the schedule and all timings:
`compiler-roadmap.md`, "The CPU schedule".

## Reusing an operator after editing its weights

Keep mutable weights in ordinary PyTorch tensors. It is fine to evaluate
a retained operator under `torch.inference_mode()` when the maps were
created outside that mode and carry version counters. Use `torch.no_grad()`
outside inference mode to create mutable maps without recording a reverse
graph. For a source already producing inference tensors, follow the
[versioned copy example](../../src/README.md#updating-maps-between-reconstructions).
The retained normal tests exercise separate map and mask updates through
this copy, including writes inside inference mode.

Tensors **created inside** inference mode have no version counter. A write
can change what a forward operation reads without invalidating the
operator's derived weights. After editing such maps, reconstruct the
operator and its normal from the current maps. Simply asking the original
operator for `.N` again can still return the old weights.

Run `python -m bench.check_inference_normal` on CPU to check this boundary.
It varies creation of the maps, construction of the operator and evaluation
independently. The three unit maps give a normal of 3I. Doubling one map
must change this to 6I. On c8ea5cee the ordinary maps pass all four
combinations. With inference tensors the retained `A.N`, retained
`A.H @ A` and reacquired `A.N` all still give 3I. Rebuilding from the
current maps gives 6I. Rows with `supports_in_place_updates=false` probe an unsupported edit.
The diagnostic exits nonzero for any stale result, including those rows.
