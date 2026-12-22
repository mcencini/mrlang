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
| Wave | point-spread function along the readout, then Cartesian (bartorch `_WaveNative`) | yes: `mr.Wave`, a product of existing operators, one generated kernel for forward, adjoint and normal; with a pattern and a temporal basis. The closed-form normal between the phase-encode transforms and positions are not done |

## 2. Extra axes (frames, contrasts, respiratory or cardiac phases)

Each extra axis is one of three things.

| Axis is | Cartesian | Non-Cartesian |
|---|---|---|
| sampled item by item (cine without a basis, slices) | yes: a mask per item, fused | yes: `basis=(None,)`, a transform and a function per item, one bank of maps |
| weighted (soft gating) | yes: a mask with values | yes: `weights=` |
| compressed by a subspace | yes: matrix per k-space place, never the frames | yes: packed upper triangle per frequency, real for a real basis |
| several subspaces at once (multitasking) | yes: `basis=(B1, B2)`, contracted together | yes |
| subspace along one axis, items along another | yes: `basis=(B1, None)`, a function per item | yes |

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
(fit by mri-nufft, as bartorch): over `Sense(maps, traj=...)` the one-operator
form, each frequency set one kernel with the segment weights inside;
elsewhere the sum of the chains.  Not done: segments inside the coil loop of
a Cartesian or wave encoding (bartorch `_grid_contraction`).

## 4. Coils

| | State |
|---|---|
| one set of maps, whole or in slabs, in host memory, as bfloat16 | yes |
| maps as k-space kernels inflated per slab | yes |
| several sets of maps, SMS slices | yes: `mr.Sense(maps, sets=True)` (a matrix per voxel from sets to coils before the transform) and `slice_phase=` for Cartesian SMS; not with a basis or positions yet |

## Hand-fused kernels kept from bartorch (NVIDIA cards)

The rule: a hand-fused combination stays only where it measures clearly
faster than the generated form.  Both of these do (RTX 4060, 4 coils,
results equal to 1e-6), so both are defaults; `toeplitz="sets"`, `"pairs"`
or `"octet"` decides by hand.

| Kernels | Source in bartorch | Where they apply | Measured against the generated sets |
|---|---|---|---|
| Octet (`mrlang._paired.Octet`) | `src/csrc/ops/octet.cu` | 3-D, all axes off the grid, no basis, each axis at most 256; function on the zero-filled grid fits half the budget | 192^3: 66 ms against 248; 128x160x192: 40 against 107; 64^3: 1.2 against 3.4 |
| Pairs (`mrlang._paired.Pairs`) | `src/csrc/ops/paired.cu`, `paired_rank.cu` | 3-D, cubic 32, 192 or 256, real function, 1 or 4 coefficients; eight sets fit half the budget | 192^3: 72 ms against 247; with 4 coefficients 62 against 234 |

Not carried over: the octet's function made from the samples in double
precision (needs FINUFFT's spreading inside the library); streaming the
sets through two slots for the pair kernels when eight do not fit.
