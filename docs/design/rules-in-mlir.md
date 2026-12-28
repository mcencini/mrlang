# Rules out of Python

Matteo, 2026-12-24: the rules managed in Python move to MLIR, and "eventually
the handmade stuff shall disappear and compiler must either match or beat it".
This page lists both, says how a rule can run on a machine without a compiler,
and gives the order. State of the code: 5fe3a0d.

## How a rule runs on the user's machine

Kernels are compiled when the wheel is built, but an operator is put together by
the user. A rule that rewrites the maths therefore has to run there too. Two ways
were built and measured (`bench/rewriter`): the same five rules (a transform
against its adjoint; coils against theirs; mask and basis into one matrix a
sample; the convolution in place of two non-uniform transforms, whole or as
frequency sets; coil maps into every set)

- as MLIR patterns over the compiler's own dialect, linked with MLIR's IR and its
  rewriter and nothing that generates code;
- as plain C++ over a vector of factors, in the manner of `rules.h`.

Both give the same answer for 20 000 random products (all five rules fire).
Linux x86-64, one core of a cloud machine:

| | MLIR | plain C++ |
| --- | --- | --- |
| library | 2.2 MB, 0.8 MB in the wheel | 0.14 MB, 0.06 MB |
| the same with MLIR's text parser | 2.6 MB, 1.0 MB | |
| load, once | 0.5 ms | 0.2 ms |
| set up, once | 0.2 ms | 0.0 ms |
| normal operator, Cartesian | 11 us | 0.8 us |
| normal operator, Cartesian, rank 4 | 14 us | 0.6 us |
| normal operator, radial, zero-filled | 13 us | 0.6 us |
| normal operator, radial, rank 4, eight sets | 65 us | 3.2 us |

For scale: `mr.Sense(...)` with its `.N` takes 220 us in Python today, the CPU
libraries of the wheel are 189 MB before compression, and an operator is put
together once, not once an application.

**Recommendation: MLIR.** Its cost does not matter, and it leaves one
description of an operator instead of three (the dialect, `rules.h`, the Python
classes): the rule that runs on the user's machine is the source file the compiler
links, and a new rule sees the operators, verifiers and tests that are there.
Plain C++ is smaller, but every rule on it needs its own copy of what MLIR has
(identity of operators, uses, nested products), and the compiler an adaptor for
each.

What it still takes, not measured here:

- The libraries of Ubuntu's MLIR cannot ship: they need glibc 2.38 and
  libtinfo. Those of conda-forge can: `tools/build_rewriter.py` links them into
  a `rewrite_cpu.so` of 3.1 MB that needs glibc 2.17 and nothing else.
- For macOS and Windows the same packages serve, with the compiler of the system.
- An answer is kept by the product's form, so the rules run once for each kind of
  operator. What is left is Python describing the factors: `mr.Sense(...).N`
  takes 170 us against 155 before, `A.H @ A` 27 against 20.
- MLIR's C++ interface changes between releases. This adds no new pin: the
  compiler is held to 18 already.

## The rules decided in Python

**To MLIR: rewrites of the maths.**

| Rule | Where today | Becomes |
| --- | --- | --- |
| identities, a transform against its adjoint, numbers in front | `NormalRules.cpp` | done |
| `C^H C` as the coils' energy | `NormalRules.cpp`, `mri.energy`; `_linop._coil_energy` makes the weights | done |
| mask and basis as a packed matrix a sample | `NormalRules.cpp`, `mri.gram`; `_linop._gram` makes the weights | done |
| `N^H N` as a convolution: zero-filled, in units, doubled grid, frequency sets | `NormalRules.cpp`, one rule (`NufftNormal`) for every schedule; `NUFFT._scheduled` chooses the schedule | done |
| coil maps, and a model's Jacobian, into every set or unit | `NormalRules.cpp` (`IntoUnits`, on `mri.units`); `_rewrite._with_inside` puts the operators there | done |
| `A^H A` of an operator that has a normal of its own: samples on the grid, a non-uniform transform, motion by shots, several cards, blocks side by side | `NormalRules.cpp` (`OwnNormal`, on `mri.normal`), before a loop in `_Compose`; what the normal is stays with the operator, a sum over its samples made once (`Sampled._normal`) | done |
| axes a pattern is alike along: no transform (off) | `NormalRules.cpp` (`AlikeAlongAxes`), from a size of one in the weights' type | done |
| the same, moved to the data | `runtime/common/rules.h` (`readout`), C++ that the compiler shares; `_rules.decouple` makes the factors | done |
| regular undersampling as a fold, short transforms | `NormalRules.cpp` (`ShortTransforms`, on `mri.regular`); `_lattice.regular` reads the lattice off the mask, a fact given to it, and `_Regular` makes the tables | done |
| slices excited together: the readout transformed once for all, slices and lines folded | `NormalRules.cpp` (`SlicesTogether`, on `mri.bands`); `_lattice._Bands` reads the row off the matrix, a fact given to the rule, and makes the tables | done |
| ramp resampling on the acquired lines alone | `_lattice._on_lines` | nothing: the product stays as it is, a mask read off the weights goes to the operator |
| GRAPPA into the coil maps | `NormalRules.cpp` (`KernelsIntoMaps`, on `mri.kernels`, `mri.merged`); that a mask is the kernels' lattice is a fact given to it, `_grappa._with_kernels` makes the maps | done |
| normal of items (frames, contrasts) in one coil loop | `NormalRules.cpp` (`SideBySide`, on `mri.batch`); `_beside.py` makes the factors, `_encodings.items_normal` asks | done |
| segments along the readout in one coil loop, for any chain of transforms, paddings, weights and coils | the same rule; with samples off the grid `SumIntoSamples` makes their weights a basis | done |
| slices, sets of maps, phases of slices; a mask for each item | `_encodings._with_sets`, `_slices`, `_over_axes` | nothing: they write the encoding down, no product is rewritten |
| stack of stars as a plane's function | `OwnNormal`: that a trajectory is a stack is a fact read off it (`_encodings._stack`), and the transform then brings the plane's function as its normal | done |
| blocks that do not meet: normal of each | `_algebra._Block._normal` | nothing: it asks each block for its own normal |
| sums: nested ones opened, equal terms gathered, numbers joined, zeros dropped; a product with a zero in it | `NormalRules.cpp` (`OpenSums`, `GatherTerms`, `ZeroProduct`, on `mri.sum`); equal products are found now, before only one and the same operator | done |
| encodings of one image that differ in their samples alone, `a L W R + b L V R`, as one with the sum of their weights: masks, functions of a convolution, matrices of a subspace | `NormalRules.cpp` (`ShareEnds`, on `mri.sum`); `_rewrite._joined` adds the weights up, `_rewrite._equal` says that two arrays of maps are the same ones. Four cores, before / now: three samplings of 32 x 432 x 496 with 8 coils 1307 / 462 ms, 52 MiB both, functions 78 / 26 MiB; four radial segments of 256 x 256 with 16 coils 37 / 8 ms, 4 / 1 MiB; three with a basis of rank 4 276 / 83 ms, 30 / 10 MiB | done |
| normal of ramp resampling as one matrix, of motion by shots as one pass | `OwnNormal`; inside an encoding with its samples on the ramps the two matrices are one now, 256 x 256 with 12 coils and 320 samples 26 to 12 ms on two cores, 325 and 319 MiB | done |
| normal of an operator over several cards: a sum of the parts' normals | `OwnNormal`; `_distributed._normal` asks each part for its own | done |
| a volume as planes, for the axis order of a solve and for places solved apart | `NormalRules.cpp` (`VolumeIntoPlanes`, on `mri.flat`); `_layout._alike` reads the pattern where nothing says it is alike, `_layout.Flat` holds the arrays; whether it pays stays with the planner | done |
| frames, phases, contrasts solved one after another | `NormalRules.cpp` (`ProductIntoItems`, on `mri.items`); `_items._less` makes the factors of one of them | done |
| circulant preconditioner from a normal operator | `_precond._of_encoding` | nothing: it asks the operator for its answer to one voxel, no product is rewritten |
| a run of factors a kernel exists for | `_apply._plan`; `pieces.h` where an array between two pieces may be smaller than both ends | the longest from the first factor on otherwise: the split of least predicted seconds (a shortest path over every piece with a kernel) was at most 3 % better on 295 random products on the CPU. Moves with the list of a whole step (`whole-step.md`) |
| what may run in slabs | `slabs.h` cuts; `_stream._restrict` says what an operator is on a slab of it | nothing: how an operator acts on part of an axis is a fact about it, and no product is rewritten |

**To C++ at run time: choices by size, memory and machine.** They do not rewrite;
they pick among what the rules offer.

The planner is plain C++17 on sizes, in `runtime/common/`, without Python, MLIR or
arrays. The `call` library holds it for Python (`runtime/python/planner.h`), and a
planner of a whole step (`whole-step.md`) can call it directly. The Python modules
named here describe an operator to it, ask, and keep what needs torch: timing the
machine, trials, wisdom.

| Choice | Header | Asked by |
| --- | --- | --- |
| bytes a schedule holds, axis order, copied or scattered maps, transform lengths, folds, slots and units of a function, segments together, signal model apart | `cost.h` | `_cost.py`, `_nufft.py`, `_encodings.py`, `_apply.py` |
| slabs, streams, what stays on the host | `slabs.h` | `_stream.py` |
| passes of an operator over memory | `counts.h` | `_counts.py` |
| their seconds on a card, on a processor | `card.h`, `host.h` | `_choices.py`, `_host.py` |
| machines known by name, fitted numbers, which ways a trial compares, and that a leaner one is worth a little more time | `machines.h` (numbers by `tools/fit_cost.py --write`) | `_choices.py`, `_host.py` |
| schedule of the convolution, slots, units | `schedules.h` | `_schedules.py` |
| what may be planned with, a solver's arrays on the host, patches that stay recorded | `budget.h` | `_stream.py`, `_keeping.py` |
| patches of a network in a pass, from a CUDA graph or not, planes of WCRR in a pass | `patches.h` | `_denoiser.py`, `_wcrr.py`, which time the passes |
| images side by side in one kernel or one by one | asks the headers above twice and may time both | `_choices.together` |

Every header was compared with the Python it replaces before that was deleted: random
operators, the recorded timings of both machines, random budgets and patterns. Choices
are the same everywhere; seconds agree to 15 digits.

**Stays in Python.** The classes a user writes; `TorchOp`, autograd and
`torch.func`; facts read off tensors (`_basis_is_real`, `_whole_axes`, `_stack`'s
comparison, `_lattice`'s regular pattern, `_layout._same`), handed to the rules
as attributes; and making weights (energy, gram, transfer function), which is
arithmetic on torch tensors the rules name and the run time carries out.

**Open: the Newton steps of `mr.Voxelwise`** (`IRGNMBlock._split`), some ten lines around
ADMM, which runs in C++. In C++ they would need more Python for set-up than they are, as
long as the model's derivative comes from a callback. Look again once it does not.

## The handmade kernels

Building blocks stay libraries: cuFFT, cuFFTDx, oneMKL, DUCC0, FINUFFT, cuFINUFFT.
A handmade kernel goes when the generated one gives the same result in no more
time and no more peak memory, on CPU and card, with memory free and with 8 GB.
Figures are the ones on record (`bench/timings.jsonl`, compiler-roadmap.md); a
gap marked "?" has never been measured.

| Handmade | Generated counterpart | Gap | What closes it |
| --- | --- | --- | --- |
| `paired.cu`, `paired_rank.cu`, `octet.cu` (convolution off the grid, from bartorch) | the whole convolution, or in units with their function in host memory | gone since 2026-12-25: [below](#pairs-and-octet) | |
| `callbacks.cuh`, `lines.cuh` frames | load, middle and store are generated, the passes around them are templates | none, they are the compiler's run-time library | nothing to remove |
| `nufft_sense.cu` (coil maps in cuFINUFFT's last pass) | none | not comparable | gridding as an operator; last |
| `sampled.cu`, `sampled.cpp` (gather, scatter) | callbacks for the normal, inside the transform; none for forward and adjoint | never timed against a generated one. Iterations use the normal, which does not call them; `A` and `A.H` run once a solve, one pass each beside the transform's | `mri.gather` inside the transform's last or first pass: one pass less, no grid of all places |
| `series.cu` | passes between maps and images: `mri-share-places`, as fast or faster, also with few samples an image (model-kernels.md) | none on the A40, but for 3 to 13 us with a single 2-D image; with few samples the model is written into the encoding's kernel (`mri-emit-spokes`) | by hand stay a transform along one axis with a sum along the other, which knows no model, and `Within` |
| `epg_adjoint*`, `pools.cu` | `mri.epg` both ways: with `back` it writes its own gradient from a tape of its steps | on an A40 not timed yet; on a processor 0.8 to 1.0 of the handmade time | see model-kernels.md |
| `solvers.*`, `sweep.h` | reductions inside the last store (`Ends`) | 3 % of CG on Cartesian lines on the A40 | loops as `mri` operations; whole-program work |
| `wavelet.*` | on a processor the lines are the compiler's (`LowerWavelet.cpp`), for `mr.Wavelet` with their loops, for the priors called by `runtime/cpu/wavelet.cpp`, which says in which order; on a card whole levels by `emitLevels`, single `mri.dwt` steps otherwise | processor: none, the handmade lines are gone (below). Card: none, one template for `mr.Wavelet` and the priors, [below](#wavelets-on-a-card) | |
| `shots.*` (the lines of a shot), on a card only | `Lined` on a processor (`lined.cuh`); on a card `Columns`, `Folded` for the normal at rest | the turns are all the compiler's since 2026-12-26 (`rigid.*` is gone), and so is everything on a processor (`shots.cpp` is gone); a card's encoding and adjoint are next | [below](#motion-by-shots) |
| `low_rank.*`, `networks.*`, `igrog.*` | none | | fuse their first and last pass with neighbours before thinking of replacing them |

### What still runs by hand

State of 2026-12-25, by how often a reconstruction runs it. "Where the compiler has one too"
means that a rule can be broken; the others have no counterpart to be compared with.

| Kernel | Runs | The compiler's | Time and memory, by hand / compiler |
| --- | --- | --- | --- |
| short matrices along an axis on a card (PyTorch's product: ramps, field maps in EPI) | every iteration of EPI with ramps or field maps | `LowerMatrix.cpp`, `card=true` | 310 points 0.71 ms, 46 MiB / 0.76, 0 on an A40; 496 points 1.5, 88 / 3.5, 0, repaired since and not timed (PR 123) |
| `sampled.*`: samples in and out of the grid | `A` and `A.H`, once a solve | the normal's mask, inside the transform | on four cores, 160^3, 8 coils, a quarter of the lines: `A` 141 ms and 62 MiB, `A.H` 184 and 94, `A.N` 116 and 62. All of `A` and `A.H` is some three iterations a solve, and the samples one pass of five in them: at most 2 % of 30 iterations, so not worth a kernel of its own |
| steps of the solvers (`solvers.h`) | every iteration | sums inside a kernel's last store | level where both exist |
| low rank, networks, iGROG, sweeps of Bloch and extended phase graphs, gridding (cuFINUFFT, FINUFFT) | as asked | none | eigenvalues of small matrices, convolutions by cuDNN, table look-ups and recursions in time: building blocks, not products of operators |

Next, then: the matrices on a card (with PR 123).

### Large EPI, GRAPPA and slice GRAPPA

A matrix along an axis (`mri.mix`) is written by `mri-lower-matrix`
(LowerMatrix.cpp): some sums at a time in registers, over blocks of the terms that
fit the cache, as a matrix library does. Coil maps and phases that fusion puts
before it stay in the same loops. Times are medians on four cores with AVX-512,
12 coils, both ways alternating in one process, `before` the loops this replaces.
Memory is what a call holds beside its result.

| Handmade | Generated counterpart | Time, handmade / generated | Error against it, memory | What is missing |
| --- | --- | --- | --- | --- |
| short transforms of a regular pattern (`fold.cuh`) | the same: `mri.fold` calls it, as any transform calls its library | equal | equal | nothing |
| GRAPPA and slice GRAPPA (`_grappa.py`) | on a lattice the kernels become coil maps, and the normal operator is generated | equal | equal | kernels applied to k-space by themselves gather samples in PyTorch: a sum over neighbours at fixed steps, `mri.gather` or a convolution. Only a user who asks for unfolded k-space needs it |
| `RampResampling` (`_ramp.py`, sgemm) | real `mri.mix` between two phases, used where it is installed | with the phases, 708 x 312 to 156: 0.51 / **0.37** ms (before 6.9). 6528 x 620 to 310: 12.8 / **10.2** (251). 7776 x 992 to 496: 32.8 / **31.4** (835). The matrix alone with AVX2 on both sides: 0.85 / 0.58, 32.8 / 33.4, 88 / 98 | 3e-7 to 5e-7; 64 kB a thread and a copy of the matrix | on the host nothing but AVX2's last 12 %; on a card the library stays |
| field map in EPI, a matrix per place (`_line_times.py`, batched cgemm) | `mri.mix` with a matrix per place, coil maps fused, image in its own order | A at 5x136x16, 59 lines: **0.26** / 0.32 ms (before 3.2). 40x270x4, 68 lines: **0.96** / 1.22 (24). 32x432x2, 81 lines: **0.80** / 1.25. A.N: 0.50 / 0.61, 1.88 / 2.31, 1.56 / 2.30 | 2e-7 to 4e-7; 0.12 MB a thread, the library up to 1 MiB in all | nothing: echo trains are `mri.echoes`, sums in one launch on a card (`LowerEchoes.cpp`) and transforms along the train on a processor (`LowerTrains.cpp`, 5 to 12 times faster than matrices); others go through `over` (below) on the host |

With `over = n` the matrix varies over the `n` axes before its own as well: in
echo-planar imaging with a field map every partition has matrices of its own. Those axes
are the outermost loop, so that all coils and blocks of an echo train find a partition's
matrices in the cache. An entry of such a matrix is one of the line in a block of 8, 12 or
16 times one of the block (the lines of a train and their times go on in every block as in
the first), so `Matrices @ Coils(maps) @ Multiply(blocks)` is the encoding from two small
tables, one kernel each way. The rules that know a `mri.mix` do not read `over`: in Python
the operator is `Matrices`, not `Mix`, and goes to them as one they do not know.

A kernel with a matrix is lowered once for each level of the processor
(`lanes=4`, 8 or 16, `_LANES` in `_compile.py`), as its sums have to fit the level's
registers. One width for all, 16, was as fast on AVX2 and up to twice as slow without it,
and its spills and its masks taken apart made that level's library 2.5 times as large. Without
masks a part of a register is read and written by one function for the whole library.
Beside the library without these loops: 18.5 to 23.3 MiB, 20.5 to 25.0 with AVX2 and 21.4 to 26.4
with AVX-512.

On a card (`card=true`) a thread keeps 4 sums in registers, for 2 coils where every
place has a matrix of its own and for 4 lines where the axis is the last one, so that
a read serves several products; blocks that read the same data run side by side. A
matrix along the last axis is turned once, a copy in the card's memory. 48 to 72
registers, no spills, 0.6 MB more in `kernels_cuda.so`; the line kernels are not
touched. Checked by running the same loops on the processor
(`test_matrix_products.py`); **not timed yet**: `bench/card_matrices.py`, item 12 of
gpu-runs-owed-epi.md. Until then `RampResampling` keeps the library there.

The same step also serves subspace bases (500 echoes to 4 over 64x64: 20.5 to
0.4 ms), coil compression (32 to 8 at 96^3: 107 to 20 ms; within a Cartesian
normal operator 118 to 82 ms, 13 MiB both) and a matrix for every voxel (4x4: 1.2
to 0.3 ms). Hermitian matrices by their triangle, matrices through a table of
places, and axes shorter than eight places keep the loops they had.

### Pairs and octet

bartorch's kernels for samples off the grid were the fastest a card had for one image until
2026-12-25. They run the same passes over the same lengths as the generated kernel, so
their lead lay in how a block reads and writes (bench/by_pass.py times every kernel of a
product). Two things cost the generated ones their time, neither of them the transform:

- **A division for every value.** The place of a value was worked out from its number, by
  a division through a length only known at run time. A line is now walked (`Walk`), and
  where its row of the function starts is found once a line and kept in the column that
  pads the block's shared memory.
- **A queue at one bank of the shared memory.** The transform leaves the frequencies in
  bit-reversed order. The 32 threads of a warp took neighbouring frequencies to the
  function, and those lie 16 places apart: at 512 all 32 asked the same bank, one
  after the other. They take frequencies a 32nd of the line apart now (`visited`). Timing a
  kernel without its transforms does not show this.

Besides, a small volume goes through the inner axes at once and not in four slabs
(`inner_slabs`), and a large real function is kept in bfloat16 without a basis too: half its
memory and traffic, and 1e-3 of A^H A, as with one.

A40, 4 coils, one application, ms / MiB (PyTorch's peak); units have their function in host
memory:

| | octet | pairs, function on the host | generated, before | generated | in four units, before | in four units |
| --- | --- | --- | --- | --- | --- | --- |
| 64^3 | 0.73 / 25 | | | **0.73 / 21** | | 2.25 / 17 |
| 96^3 | 2.41 / 86 | | | **2.16 / 59** | | |
| 128^3 | 4.46 / 199 | | 8.2 | **4.37 / 167** | | 8.6 / 135 |
| 192^3 | 21.6 / 664 | **28.2** / 450 | 23.1 | **17.2 / 448** | 34.8 | 30.3 / **396** |
| 256^3 | **33.7** / 1566 | 59.0 / 1054 | 50.4 | 35.2 / **1054** | 71.0 | **57.4 / 926** |

Octet still led at 256^3 there, and the pairs at 192^3 with the function on the host. Three
causes more, all in how often and how the values of a block go through its shared memory:

- **Few lines a block, few banks.** A transform's last pass starts its runs 8 or 16 places
  apart, and the table of turns is read in steps of P / 2, P / 4, ..: with four lines at
  512 a warp asked 4 of 32 banks. A few values are left free every eight places of a line
  and one every sixteen of the table (`Row`, `Roots` in transform.h). Places mixed by an
  exclusive or instead were 13 to 55 % slower.
- **A trip too many between the transforms.** With one coefficient the last forward pass,
  the function and the first pass back stay in a thread's registers (`there_and_back`), as
  in octet.
- **Three passes for a line that is half empty.** 512 is 8 x 8 x 8, but the step of two of a
  half-filled line adds nothing: taken by itself (`half_forward`, `half_inverse`) it leaves
  16 x 16. The turns need the table, which is there only after the block's first wait: a
  version that turned the values as they were loaded read it too early and was wrong by
  5 % on the card, never on a processor.

A40, 4 coils, the kernels one by one, ms, before these three / with the first two / all:

| | innermost pass | whole normal | MiB | octet or pairs |
| --- | --- | --- | --- | --- |
| 128^3 | 1.50 / 1.36 / the same | 4.35 / 4.23 / the same | 151 | 4.46 / 199 |
| 192^3 | 5.95 / 4.80 / 4.80 | 17.3 / 16.0 / 16.0 | 502 | 21.6 / 664 |
| 256^3 | 12.4 / 11.9 / 10.6 | 35.3 / 34.7 / **33.4** | **1182** | 33.7 / 1566 |
| 192^3, function on the host | 5.0 / 4.8 / the same | 29.6 to 30.2 / 29.2 / the same | 450 | 28.2 / 450 |
| 256^3, function on the host | 12.4 / 11.9 / 10.6 | 57.5 / 57.2 / **55.8** | 1054 | 59.0 / 1054 |

(The peaks hold one answer more than those of the table above.) So octet is behind
everywhere. At 192^3 with the function on the host the pairs' 28.2 ms lie within the spread
of ours, 27.9 to 29.4 in three rounds: the passes along z vary by a tenth from run to run. A basis gains from the queues' repair:
192^3 with four coefficients 73.0 to 67.6 ms (70.9 with cuFFTDx inside), 256^3 with 2 coils
79.7 to 72.5 (70.3).

Lines of 96 and 192 (`twelve` in `transform.h`) take the factor 3 and two steps of two in one
pass, as 12 x 8 and 12 x 16 for 3 x 4 x 8 and 3 x 8 x 8. The function in bfloat16, before and after:
48^3 0.44 to 0.39 ms (8 MiB), 96^3 2.19 to 1.95 (66), with four coefficients 9.64 to 8.93
(252); 192^3 and 256^3 as they were. 384 has three passes either way, and as 6 x 8 x 8 its
innermost pass was 14 % slower. The choice belongs on the host (`length_of`): asked for in
the kernel it cost 192^3 1.5 %.

With several coefficients the pairs had lost before that: 111.5 ms / 2044 MiB against
110.4 / 2042 at 192^3, 233.5 / 4354 against 225.6 / 4352 at 256^3 (whole card).

### Motion by shots

A rotation is five shears, a shear is a transform along one axis, phases that follow
from the place, and the transform back (docs/design/motion.md). `mri.ramp` is
those phases: three numbers a pass, worked out where they are used, an array nowhere. The
rule `Legs` (`runtime/common/rules.h`) takes any number of such passes one after
another as one kernel, with maps and phases before the first and after the last; the
loops are `runtime/cuda/lines/turns.cuh`. A shift is a ramp too and joins its passes, and
a batch has its own numbers for every volume.

Four cores (AVX-512), 32 x 432 x 496, ms / MiB in use at the peak, answer included; times
vary by 15 % from run to run:

| | By hand (`rigid.cpp`, since gone) | Generated |
| --- | --- | --- |
| rotation | 115 / 59 | 114 / 59 |
| rotation and 8 coil maps | 164 / 477 | 168 / 425 |
| its adjoint | 158 / 163 | 146 / 111 |
| normal of 3 shots, 12 coils, regular pattern | 680 to 690 / 106 | 490 to 530 / 107 |
| the same, random lines | 1790 to 1950 / 116 | 1040 to 1100 / 107 |

The answers agree to 4e-7. Before, the compiler made 20 kernels of a rotation, 3.5 to
5 times slower. With maps the generated one needs a volume less, because the
coils are part of its last pass. What the generated way still lacks, in the order to close it:

1. **Memory nobody needs again.** Done: a kernel writes over what nobody reads again and
   the shots add into one answer ([whole-step.md](whole-step.md#arrays-between-kernels)).
2. **Someone who asks for it.** The sum over shots of `T.H @ E.N @ T`, written as plain algebra
   with `Ramp` and `FFT`, needs no rule of its own: with the rotation's kernel the terms
   run one after another and add into one answer, in the time and the memory of the
   handmade kernel. One form in the catalog serves every pose, there and back,
   because the adjoint of a ramp is a ramp. On a processor, and on a
   card for random lines with full maps, `ShotSense` now runs the compiler's normal operator of a shot at rest
   (`_ShotLines._by_compiler`; `MRLANG_SHOTS_BY_HAND=1` for the other), also in the
   gradient by the poses, and falls back where no such kernel is installed.
3. **Irregular lines.** Done on a processor. By hand a shot's few rows are read by a small
   matrix along y, a tile at a time, and no coil image exists. The compiler needs less
   for that: where the pattern is alike along the readout, the transform there cancels
   (`_layout.columns`), and what is left mixes nothing along the innermost axis. So
   `emitColumns` takes 8 to 32 places of it through all coils before the next ones
   (`runtime/cuda/lines/columns.cuh`), with whole transforms along y and z in a core's
   cache. This is every Cartesian normal of that kind, not only motion: 12 coils at
   32 x 432 x 496 with random lines take 249 ms and 62 MiB instead of 597 and 104. With a
   temporal basis (T2 shuffling, 4 coefficients) 1643 ms and 246 MiB, the answer's 209
   among them, instead of 3356 and 445. Small
   volumes keep whole transforms (`_cost.columned`). On a card the same product is three
   passes over one coil's volume where a transform along all axes is five: on an A40
   the normal operator of a shot with random lines takes 14.9 ms and 52 MiB instead of
   29.1 and 105 with 12 coils, 39.7 and 52 instead of 78.1 and 105 with 32
   (`src/tests/bench_motion_generated.py`; the answers agree to 3e-7). On there too now.
4. **Maps kept as kernels.** Done on a processor. `mri.expand` says that an array is made of
   a small one by a matrix along each axis, and `emitColumns` and `emitFolded` make a
   coil's maps for the places of their piece where they use them
   (`runtime/cuda/lines/made.cuh`). 12 coils as kernels of 24, 32 x 432 x 496, four cores:
   random lines 691 ms and 55 MiB to 260 and 67, regular lines with short transforms 210
   to 250 and 56 to 72 to 81 and 57. A card still makes a coil's maps in full. Two rules, for any
   regular pattern (`fold_normal` counts the products and takes the cheapest):
   - *Folding before the coils.* A map is a sum over k of `by(y, k) half_c(z, k, x)`, and
     `by` is alike for all coils. What falls from one line of the image on one short place is
     added up once for all coils with each k, and a coil sums the few k (`Gathered`).
   - *The coils at the samples.* Where `by` is a transform, which is read off its values, and
     the fold has short transforms, a coil's sample q is a sum over k of
     `half_c(z, k, x) S(q - k)`, with `S` the transform of the image's line, made once for all
     coils. Places of the short lines without a sample cost nothing: three quarters of them
     for a shot of 160^3 (`Meeting`; by hand `shots.cpp` did so then).

   One normal operator with kernels of 24 under plain `mr.Sense`, acceleration 4 with partial
   Fourier, 32 coils of 16 x 216 x 248: 48 ms to 15, without the maps in full (219 MiB);
   below 32 MiB of coil images these are made once and kept (`_cost.made_inside`).
5. **Derivatives by the pose.** Done. `mri.dual_ramp` takes a volume and its change through
   a pass together, `(a, b)` to `(w a, w b + dw a)`, or on the way back adds the derivative by
   the pass's three numbers to an array, a sum over the same loops. The product around it is
   that of the volume alone, with one axis more, so `Legs` and `turns.cuh` serve both, with
   a basis and a phase on either end.
6. **A card's times.** `turns.cuh` has a pass for a card, after `k_shear` in `rigid.cu` then; since
   2026-12-25 every case is ahead of the handmade one on an A40:

   | 32 x 432 x 496, ms / MiB beside the operands | By hand | Generated |
   | --- | --- | --- |
   | rotation | 2.8 / 52 | **2.1 / 52** |
   | one shot, regular lines, 12 and 32 coils | 5.2 / 131, 12.0 / 131 | **2.8 / 52, 7.7 / 52** |
   | three shots, regular lines | 30.7 / **131**, 51.3 / **131** | **23.7** / 157, **38.2** / 157 |
   | three shots, random lines | 67.9 / 243, 152.1 / 243 | **61.4 / 157, 131.9 / 157** |

   What made the difference: the two places of a point lay in an array asked for by an axis
   known at run time, so on the thread's stack in the card's memory, in every kernel of
   `fold.cuh` (3.2 to 2.8 ms a shot, 8.6 to 7.7 with 32 coils); and a rotation turns its
   frequencies inside the transform's last pass (`there_and_back`; 2.7 to 2.5 ms). Reading the
   maps was not it (`bench/fold_reads.py`). Earlier runs had 40.6 and 76.5 ms for three shots of
   regular lines; the library of that day is not the one timed now (26.6 and 42.8 before these
   two repairs), and what it did differently was not traced.

   `ShotSense` takes the generated normal of a shot at rest on a card for all lines with maps in
   full: with random lines 53.0 ms and 157 MiB for 74.8 and 262 by hand, turned about one axis,
   12 coils; with regular ones 25.9 and 157 for 30.7 and 131, 32 coils 40.4 for 51.3. The 26 MiB
   more were a second volume: a normal of many coils read the image again for each batch of
   them, so could not write over it. Since 2026-12-28 the kernel for regular lines takes all
   coils through some of the short lines instead, which nobody else reads, and writes the answer
   where the image was (`shared_in_place` in `fold.cuh`): by count one volume less for the
   shots, 105 MiB. On a card it is not timed yet. With the generated rotations as well, which leave out shears
   that move nothing too and have 128 registers a thread for lengths such as 432 and 496, not 96:
   21.6 ms with 12 coils and 35.9 with 32, 157 MiB; the first call with new poses 7 ms more. (The
   plain kernel, which the first call tries beside the other, read the three numbers of a
   shear on the host and ended the process; corrected, `emitRamp` in `LowerToLinalg.cpp`.)
   The kernel of rotations leaves
   lengths its transform does not take, odd ones among them, to the plain kernel, and
   launches a batch volume by volume, where many small ones should go together
   (`MRLANG_LINES_MANY`).

`ShotSense`, one normal operator of three shots, 12 coils, by hand and with that:

| | lattice | random lines |
| --- | --- | --- |
| 32 x 432 x 496 | 661 ms, 106 MiB to 646, 106 | 2357 ms, 116 MiB to 1198, 107 |
| 16 x 216 x 248 | 73 ms, 15 MiB to 60, 15 | 179 ms, 16 MiB, stays by hand |
| 12 x 96 x 96 | 7.5 ms, 2 MiB to 7.3, 2 | 16 ms, 3 MiB, stays by hand |

The same with maps as k-space kernels of 24; the machine's times vary by 15 %:

| | lattice | random lines |
| --- | --- | --- |
| 32 x 432 x 496, 12 coils | 530 to 610 ms, 106 MiB to 570 to 620, 110 | 1718 ms, 118 MiB to 1374, 119 |
| 32 x 432 x 496, 32 coils | 620 to 730 ms, 106 MiB to 680 to 700, 110 | 4016 ms, 118 MiB to 2542, 119 |
| 160 x 160 x 160, 16 coils | 258 to 266 ms, 66 MiB to 263 to 296, 71 | 5305 ms, 88 MiB to 966, 79 |
| 16 x 216 x 248, 32 coils | 69 to 86 ms, 14 MiB to 85 to 108, 16 | 307 ms, 15 MiB, stays by hand |

With the transforms for lengths such as 496 (`PrimePlan`, runtime/cpu/fft.cpp), which both
use, 32 x 432 x 496 with 12 coils on the same four cores, two alternating runs:

| | lattice | random lines |
| --- | --- | --- |
| full maps | 561 to 659 ms, 106 MiB to 541 to 562, 107 | 2364 to 2825 ms, 113 MiB to 1066 to 1625, 107 |
| kernels of 24 | 419 to 552 ms, 106 MiB to 447 to 536, 109 | 1687 to 1713 ms, 118 MiB to 1073 to 1439, 115 |

These tables are from when a shot's lines were read by hand where no such kernel was the
faster one. Nothing by hand remains on a processor since 7.

7. **The lines themselves.** Done on a processor. `mri.lines` says which rows of a volume's
   k-space are acquired, with a weight for each: `out[c, l, x] = w[l] k[c, at[l], x]`.
   `emitLined` takes it with the transforms, the maps (or their k-space kernels) and a matrix
   across the partitions, for simultaneous slices, as one kernel: there, back, and there and
   back (`runtime/cuda/lines/lined.cuh`). Sixteen places of the readout go through all coils
   before the next ones, and nothing of a coil's size is held. It keeps what `shots.cpp` had
   from bartorch's `rows.cu`: a line of the image is folded to what the residues of the
   phase encodes need, and coils kept as kernels meet the image's spectrum at the
   acquired phase encodes only. New are short transforms in place of matrices, and that
   the kernels are spread over the partitions once for all places.

   One shot of 432 lines, 32 x 432 x 496, 12 coils, four cores, ms, by hand to the
   compiler's; both add the same memory (none there, 52 MiB back):

   | | encoding | adjoint |
   | --- | --- | --- |
   | full maps, regular lines | 96 to 59 | 114 to 67 |
   | full maps, random lines | 276 to 91 | 281 to 111 |
   | kernels of 24, regular lines | 27 to 19 | 51 to 33 |
   | kernels of 24, random lines | 85 to 49 | 116 to 81 |

   For a normal operator this pays up to one line in eight; with more, whole transforms
   (3) cost less (`_ShotLines._few`), and regular lines stay with 1.

   At 16 x 216 x 248 they are level, and at 12 x 96 x 96 the compiler's is 0.1 to 0.2 ms a
   shot behind (0.41 to 0.33, 0.75 to 0.57 ms). What had made it slower, in every kernel of this kind:
   - *One lock for all plans.* Each thread transforms its short lines itself and asked
     for the plan under one lock, thousands of times a call: with four threads a third to
     a half of a small volume's time. A thread now keeps its last four (`planFor`,
     `runtime/cpu/fft.cpp`).
   - *Work arrays for every piece.* `over_threads` calls its function for an eighth of
     a thread's share, which for a readout of 31 pieces is one piece, and each call made its
     arrays and matrices again. `over_tiles` calls it once a thread.
   - *Prefetches that were not there.* GCC drops a call of a function that only
     prefetches, as one without effect. Such functions are now always inlined; `fold.cuh`,
     `made.cuh` and `columns.cuh` had the same (8 to 25 %).
   - *Work arrays across two cache lines*, as `std::vector` gives them (`Working`).

### Wavelets on a processor

The generator sees all steps of a transform. Where no step runs along the first axis (coils,
slices, frames), a thread does all levels of one image before the next, which stays in its
cache; in a volume the axes within a slice are done slice by slice. Along the last axis a
register takes neighbouring results of one line, not one result of each of eight lines, so
nothing is gathered. The handmade code goes over the whole array once an axis and level.

Four cores, 3 levels (`*`: 5), periodic, forward / back in ms, median of 7; both hold the answer
and a few KiB a thread. AVX-512, "before" is the generated kernel of 2000c0a, forward:

| | filter | before | handmade | generated |
|---|---|---|---|---|
| 8 x 256 x 256, in plane | db4 | 26.6 | 1.65 / 1.91 | 0.31 / 0.37 |
| 1024 x 1024 | db4 | 60.9 | 5.99 / 5.28 | 1.68 / 1.79 |
| 128 x 128 x 128 | db4 | 210 | 9.58 / 10.7 | 3.77 / 3.76 |
| 256 x 256 x 256 | db4 | | 111 / 129 | 48.3 / 51.2 |
| 24 x 320 x 320 *, in plane | db4 | | 10.9 / 12.6 | 2.94 / 2.75 |

With AVX2 and with SSE alone the ratios are 2 to 4.5.

The priors' transforms, any size with BART's mirrored edges, take the same lines (`dau2`, all
levels; the coefficients and a line a thread are all the memory, as before):

| | handmade, there / back | generated |
|---|---|---|
| 8 x 256 x 256, in plane | 1.86 / 2.33 | 0.53 / 0.68 |
| 128 x 128 x 128 | 7.84 / 9.36 | 2.55 / 3.27 |
| 60 x 190 x 170 | 7.18 / 9.12 | 2.48 / 3.32 |
| 24 x 320 x 320, in plane | 8.84 / 10.2 | 2.17 / 2.93 |
| 10 steps of FISTA, 16 coils, 320 x 320 | 46.2 | 39.9 |
| 10 steps of FISTA, 8 coils, 128 x 128 x 128 | 656 | 521 |

### Wavelets on a card

What the generated kernels did, a step along one axis after the other, each with a copy
of the whole volume and all steps over a grid of the finest size, against the priors'
handmade passes, which do all axes of a level at once (`k_split`, `k_join`). A40, db4, 3 levels,
there / back in ms, and MiB above the input:

| | handmade | generated, step by step |
|---|---|---|
| 128 x 128 x 128 | 0.40, 18 / 0.57, 32 | 1.13, 16 / 2.10, 16 |
| 192 x 192 x 192 | 0.71, 61 / 1.20, 108 | 3.65, 54 / 7.34, 54 |
| 256 x 256 x 256 | 1.46, 144 / 2.57, 256 | 8.99, 128 / 17.7, 128 |
| 32 x 432 x 496 | 0.66, 59 / 1.13, 105 | 4.17, 52 / 7.46, 52 |
| 1024 x 1024 | 0.19, 10 / 0.48, 16 | 1.57, 8 / 1.87, 8 |

Now `emitLevels` (EmitLines.cpp) finds the steps that make whole levels along two or three axes and
calls that pass, which is a template (`runtime/cuda/levels.cuh`) for the priors too:
`mr.Wavelet` is one kernel again and has no code of its own in Python or by hand. The steps
stay for one axis and for lines shorter than the filter.

The kernels one by one showed what the handmade code wasted, at 256^3:

- Back took 1602 us where there took 763, and in the plane 893 for 112 (32 x 320 x 320): the
  filter was read at a place known only at run time, so the compiler put it on every
  thread's stack, which is memory of the card. Now one of two known places is chosen.
- 232 us there cleared the coefficients, though periodic bands are written in full, and 477 back
  copied them, as each level's result went among them. 196 and 70 carried the low band out
  and back in at every level. Now the low bands between levels have an array of their own, a
  seventh of a volume (a third in the plane), and nothing is carried or copied. In a prior's step,
  there, threshold and back in one call, the image's own memory is that array: the bands of the
  coarser levels lie in it too, as nobody else reads them.
- A filter takes every other entry of a row, and the threads of a warp then asked half of the banks
  of shared memory. Even and odd entries lie apart now.

The same runs with 4f2d67aa, there / back in ms and MiB above the input:

| | the priors' transform | `mr.Wavelet` |
|---|---|---|
| 128 x 128 x 128 | 0.33, 18 / 0.39, 18 | 0.34, 16 / 0.40, 16 |
| 192 x 192 x 192 | 0.53, 62 / 0.63, 62 | 0.52, 54 / 0.63, 54 |
| 256 x 256 x 256 | 1.01, 146 / 1.19, 146 | 1.00, 128 / 1.22, 128 |
| 32 x 432 x 496 | 0.47, 60 / 0.56, 60 | 0.47, 52 / 0.57, 52 |
| 1024 x 1024 | 0.15, 10 / 0.16, 10 | 0.15, 8 / 0.16, 8 |

Card against processor differs by 1.4e-7 at most. The two columns agree because both run the same
passes: the compiler finds the levels and calls the template, whose loops are written by hand,
as those of the line kernels are. In the plane 0.06 of the 0.15 ms are kernels, the rest is
launches and Python.

The prior's whole step inside FISTA, without an encoding, dau2, ms an iteration (two runs agree
within 3 %); its peak is unchanged, whether the card is free or has 8 GB left:

| | before (31c2ca0) | one template (4f2d67aa) | coarser bands in the image's memory (ed06cd5b) | MiB |
|---|---|---|---|---|
| 256 x 256 x 256, rank 4 | 17.9 | 17.3 | 16.0 | 1604 |
| 32 x 432 x 496, rank 4 | 7.1 to 7.3 | 6.9 | 6.3 | 676 |
| 192 x 192 x 192 | 2.2 | 2.1 | 2.0 | 170 |

## Order

1. Cartesian and subspace normal: identities, coil energy, mask and basis. Done.
2. The convolution of a non-uniform transform, with the schedule as an attribute,
   and coil maps and Jacobian into its sets and units. Done, and the Python
   rules are deleted: without `rewrite_cpu.so` no product can be made.
3. Sums and blocks that share both ends: items, segments, and what a user adds up or
   stacks by hand. Done.
4. Facts handed to rules: GRAPPA into the coil maps, regular undersampling as a
   short transform, stack of stars, samples on the grid.  Done.
5. The planner in C++: cost, schedules, passes, slabs, budgets.  Done.
6. The small ones: ramp, motion, several cards.  Done.
7. Handmade kernels one by one; pairs and octet are gone.

A step is done when the text of every form in the catalog is unchanged
(`tools/build_lines.py --emit`, `both_parities(catalog())`), the tests of the
operators pass, time and peak memory are those of before, and the Python it
replaces is deleted. Card runs wait for a turn:
`/mnt/project-files/mrlang-wip/gpu-runs-owed-mlir-rules.md`.
