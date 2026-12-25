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
| Wave | point-spread function along the readout, then Cartesian (bartorch `_WaveNative`) | yes: `mr.Wave`, a product of existing operators, one generated kernel for forward, adjoint and normal; with a pattern, or the acquired phase encodes as `positions=` (the gather of `mr.Sampled` after the chain), and a temporal basis. The normal is the closed form: the pattern, the basis or the positions collapse into one function between the phase-encode transforms (a packed matrix with a basis), one kernel |

## 2. Extra axes (frames, contrasts, respiratory or cardiac phases)

Each extra axis is one of three things.

| Axis is | Cartesian | Non-Cartesian |
|---|---|---|
| sampled item by item (cine without a basis, slices) | yes: a mask per item, fused | yes: `basis=(None,)`, a transform per item, one bank of maps. In 2-D the normal is one kernel per frequency set for all the items, their functions side by side under one coil loop (CPU, 8 coils, 6 items, 128^2: 9.1 to 6.5 ms, 4 kernels for 24); in 3-D item by item (equal on the CPU at 48^3; not measured on a card) |
| weighted (soft gating) | yes: a mask with values | yes: `weights=` |
| compressed by a subspace | yes: matrix per k-space place, never the frames | yes: packed upper triangle per frequency, real for a real basis |
| several subspaces at once (multitasking) | yes: `basis=(B1, B2)`, contracted together | yes |
| subspace along one axis, items along another | yes: `basis=(B1, None)`. In 2-D one operator for all the items: the image as (coefficients, items, grid), one coil loop, one kernel with a packed matrix per item and sample (CPU: 0.17 against 0.39 ms at 16^2, 32 against 34 ms at 192^2 with 8 coils). In 3-D item by item, which is 25 % faster on the CPU (48x64x64); not measured on a card | yes: a function per item |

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
| several sets of maps, SMS slices | yes: `mr.Sense(maps, sets=True)` (a matrix per voxel from sets to coils before the transform) and `slice_phase=` for SMS (Cartesian: the slices added after the transform by a row of phases; with a trajectory: the phases are a basis along the samples, so the normal is the frequency sets with a function per pair of slices and the maps inside); with one basis the image is `(sets, coefficients, *spatial)` and the Cartesian normal stays one kernel with the packed function; not with a phase per set and a basis together, several bases, or positions yet. In the non-Cartesian normal the matrix stays outside the frequency sets: inside every set (one kernel each, no bank of coil images) measured slower on the CPU (8 coils, 2 sets of maps: 128^2 2.5 against 1.2 ms, 48^3 28 against 12 ms; with 3 coefficients 215 against 146 ms), so it would only be a way to save memory on a card |

## Hand-fused kernels kept from bartorch (NVIDIA cards)

The rule: a hand-fused combination stays only where it measures clearly
faster than the generated form.  Both of these do (RTX 4060, 4 coils,
results equal to 1e-6), so both are defaults; `toeplitz="sets"`, `"pairs"`
or `"octet"` decides by hand.

| Kernels | Source in bartorch | Where they apply | Measured against the generated sets |
|---|---|---|---|
| Octet (`mrlang._paired.Octet`) | `src/csrc/ops/octet.cu` | 3-D, all axes off the grid, no basis, each axis at most 256; function on the zero-filled grid fits half the budget | 192^3: 66 ms against 248; 128x160x192: 40 against 107; 64^3: 1.2 against 3.4 The function made from the samples in double precision (`bartorch_octet_create_exact`, through cuFINUFFT's double transform in the NUFFT module) is ported and off (`mrlang._paired.EXACT`) until it has run on a card |
| Pairs (`mrlang._paired.Pairs`) | `src/csrc/ops/paired.cu`, `paired_rank.cu` | 3-D, cubic 32, 192 or 256, real function, 1 or 4 coefficients; eight sets fit half the budget | 192^3: 72 ms against 247; with 4 coefficients 62 against 234 |

Not carried over: streaming the sets through two slots for the pair kernels
when eight do not fit.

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
