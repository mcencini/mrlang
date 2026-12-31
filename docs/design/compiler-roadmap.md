# Compiler roadmap

Where the compiler stands on 23 December 2026, read from the code, and what
would make it the centre of mrlang instead of one of its parts. Libraries
for the building blocks (FINUFFT and cuFINUFFT, oneMKL, cuFFT, DUCC0) stay.

## What decides the code that runs today

| Decision | Where it is taken | How |
| --- | --- | --- |
| Algebra: flattening products, adjoints of products, double adjoints | compiler, `MRIDialect.cpp` (3 rewrite patterns) | small rules |
| Fusing element-wise factors into the passes beside a transform | compiler, `LowerToLinalg.cpp` | general over any product |
| Reusing buffers, device placement, threads | compiler, `ReuseBuffers.cpp`, `DevicePasses.cpp` | general |
| Normal operator `A.H @ A` and its simplifications (mask times mask, mask and basis into one matrix per sample, Toeplitz, sets, shared coil loop) | The compiler's rules (`NormalRules.cpp`, rules-in-mlir.md); weights and schedules in Python, `_linop._product`, `_linop._gram`, `NUFFT._toeplitz`, `_encodings._items_normal`, `_with_sets`, `_slices` | hand-written per case, before the compiler sees anything |
| Transforms fused through (line kernels) | compiler, `EmitLines.cpp` | one fixed shape: `left* [pad^H] fft^H middle fft [pad] right*` |
| Coil maps inside the gridding | Python, `_SenseNUFFT.match` in `_apply._plan`, and `runtime/cuda/nufft_sense.cu` | one fixed pair, card only |
| Which kernel a product maps to | Python, `_apply._plan` | exact text of the product, then longest runs the catalog holds |
| Sets or doubled grid, pairs, octet, lines, slabs, streams, segments together or apart | Python | fixed thresholds, below |

So the compiler proper is general for one transform at a time and for
element-wise work. Everything that makes MRI fast beyond that is decided in
Python by recognising a whole operator, or in a pass that recognises a whole
product.

## Still fused by hand, and why

| Code | Why it is by hand | Could the compiler write it |
| --- | --- | --- |
| Pair and octet kernels from bartorch | the compiler could not fuse through a transform or share passes between sets | done: gone since 2026-12-25 (rules-in-mlir.md, "Pairs and octet") |
| Coil maps in cuFINUFFT's deconvolution (`nufft_sense.cu`) | gridding is a library; its transform carries them as callbacks | only with gridding as an operator of the dialect; keep |
| Solver loops (`runtime/*/solvers`) | a loop over operators, not a kernel | fusing the vector updates of an iteration with the operator's last pass is a compiler job; later |
| Wavelet, low rank, EPG, pools | written as lowerings of their own ops (`mri.dwt`, `mri.epg`) or as C++ modules | they are building blocks; fusing neighbours into their first and last pass is the open part |
| Gather and scatter of `mr.Sampled` (`runtime/sampled.h`) | index tables | an `mri.gather` op would let masks and bases fuse into it; small |

## Whole shapes that should become rules that combine

1. **`mri-emit-lines` matches one product.** It should be three rules:
   `mri.fft` over several axes becomes one line transform per axis; an
   element-wise or per-line factor is absorbed by the line transform next to
   it (load, store, or middle); two line transforms along the same axis with
   only absorbed factors between them become one kernel. The fixed shape
   then falls out, and so do the cases it refuses today: forward or adjoint
   alone (`Sampling @ FFT @ Coils`, 124 catalog forms with one transform),
   transforms along inner axes (28), an unpacked matrix in the middle (14),
   wave encoding (a transform, a multiplication, a transform along other
   axes), and sums of such products sharing their outer passes.
2. **The normal operator is built in Python.** `A.H @ A` should reach the
   compiler as written, with rewrite rules there: `Sampling.H @ Sampling`
   is a diagonal; `Mix.H @ Diagonal @ Mix` is a packed matrix per sample;
   `NUFFT.H @ NUFFT` is a convolution on the zero-filled grid, or a sum of
   frequency sets; a sum of products that share factors on both ends is one
   loop over the shared part (sets inside the coil loop, items in one coil
   loop, segments in one coil loop). Today each of these is a Python
   function, some keyed on the names of an operator's factors
   (`mr.Segmented` over wave encoding looks for
   `["FFT", "Diagonal", "FFT", "Pad", "Coils"]`).
3. **Catalog lookup is by exact text.** Canonical forms exist, but a
   product outside the catalog falls back to pieces. With rules instead of
   whole shapes the catalog can hold fused *passes* (a load with these
   factors, a middle with those) and a product is assembled from them, so
   the number of kernels stops growing with every acquisition (1,556 per
   device now, 35.6 MiB for the card).
4. **Slabs are planned in Python around a finished kernel.** The split axis
   and the loop over coils or items should be an op (`mri.each`) so the
   compiler can hoist what does not depend on the loop (shared passes,
   functions) and choose the loop order.

## The larger patterns are the goal, and which rule covers each

None of the larger patterns is out of scope. They work today, assembled
case by case, and stay the default and as fast while the rules replace the
assembly; a rule takes over a pattern only when it gives the same kernels
or faster ones. What each rule has to reproduce before it is done:

| Rule | Larger patterns it has to cover |
| --- | --- |
| Line transforms that absorb their neighbours (item 1) | Cartesian forward, adjoint and normal with coil maps, mask and weights; zero-filled Toeplitz with coils (the octet's five passes) and with a packed subspace matrix in the middle; transforms along inner axes (stack of stars along z, Cartesian over varying axes only); wave encoding (readout transform, wave phase, transforms along the other axes); frames and items beside the transform |
| Normal-operator rewrites (item 2) | `Sampling.H @ Sampling` as a diagonal or a table of sampled phase encodes; subspace: `Mix.H @ Diagonal @ Mix` as a packed upper triangle, real for a real basis, bfloat16 storage; `NUFFT.H @ NUFFT` as frequency sets, doubled grid, pairs, octet or zero-filled lines, with whole-coordinate axes (stack, samples on the grid after iGROG: one set); bases along several axes (Kronecker); one kernel per item (cine, multiphase, multicontrast) and their combinations (multitasking); readout segments (off-resonance, T2*) as a basis along samples; map sets and SMS; coil maps as k-space kernels |
| Sums that share both ends as one loop (items 2 and 4, `mri.each`) | the sets inside the coil loop; items in one coil loop; segments in one coil loop; map sets in one loop; slabs over coils with the function streamed a set at a time; what does not depend on the loop (shared passes along z and y, the function) hoisted out of it |
| Catalog of passes (item 3) | every combination of the above without a list of whole products: a new acquisition is new attributes on known passes, not new kernels |
| Cost model | the nine thresholds: sets or grid, pairs, octet, lines, slab size, streams, segments or items together, constant axes skipped, zero-filled length, compression |
| Fusing into building blocks (later) | the first and last pass of wavelet, low rank, EPG and gridding; a solver's vector updates with the operator's last pass |

The hand-written coil-gridding and solver code stays as the
benchmark each rule is measured against.

## Where the rules run: C++, with kernels built ahead of time

The assembly of these patterns is in Python today because that was the
quick way to get each case working and measured. It does not stay there.
The user has no MLIR compiler, and nothing is compiled on the user's
machine, so the rules split in two by when they can run.

**When the wheel is built** (the MLIR compiler, `compiler/`): everything
that writes code. Lowering, `mri-emit-lines`, fusing a factor into a
pass's load, middle or store, vector levels, PTX. Its output is the
catalog: today whole products, after item 3 the fused passes.

**On the user's machine** (a small C++ library without MLIR or LLVM, a few
hundred KiB, in the wheel beside the runtime): everything that decides,
given the product the user wrote, the sizes and the device.

1. the canonical form of a product (flattening, adjoints pushed inward,
   one order for commuting factors): `_linop._form` today;
2. the rewrite rules of the normal operator and of sums that share ends:
   `_linop._product`, `NUFFT._toeplitz_made`, `_encodings`, `mr.Segmented`
   today;
3. the split into passes and which factor each absorbs: the same rule
   table `mri-emit-lines` uses (`Plan::absorb`), so that what the run time
   asks for is by construction what the build wrote;
4. the cost model and the choice among candidates: `_cost.py`,
   `_stream.py`'s planner and the thresholds today;
5. the look-up of each pass in the catalog and the list of calls with
   their buffers: `_apply._plan` today;
6. running that list: already C++ for compiled solvers, Python for a
   single application.

For 1 to 3 to be one piece of code in both places, the rules are written
over a plain description of a product (kind, shapes, attributes of each
factor; no MLIR types) in `runtime/common/`. The compiler links the same
source and reads its factors out of `mri.compose`; the build enumerates
the passes those rules can ask for. This is the reason to do it, more than
speed: assembling an operator happens once, not per application, so C++
gains little time there, but two copies of the rules (Python at run time,
C++ at build time) would drift, and the first rule already has both
(`Plan::absorb` and the Python that builds the same product).

**Started:** `runtime/common/rules.h` holds the first deciding rule, the
split of a product into passes (what was `Plan::absorb` in the compiler),
over a plain description of the factors. `EmitLines.cpp` describes its
`mri.compose` to it and reads the answer back as operations;
`runtime/cpu/rules.cpp` is the same source as `rules_cpu_*.so` in the
wheel (134 KiB), and `mrlang._rules.passes(op)` asks it about a Python
product. Nothing at run time chooses by it yet: the next steps are the
catalog look-up by pass, and the normal-operator rewrites written there.

**One description per axis (adopted).** Every factor carries a label for
each axis of its output, after Liberman and Poser (Sci Rep 2019, "Minimal
linear networks for MR image reconstruction"), who describe each linear
layer axis by axis as fully connected, shared or independent:

| Label | Their term | Examples | What a rule may do along the axis |
| --- | --- | --- | --- |
| `mixes` | fully connected | a transform's axes, the axis of a basis or of coil compression | a pass must hold the whole axis |
| `each` | independent | coil maps, a mask, a function, a matrix per place | run in pieces, stream the weight a piece at a time |
| `same` | shared | a transform along the other axes, a mask without the axis | run in pieces, store the weight once, hoist it out of a loop |
| `resizes` | | zero-fill, crop | absorbed by the neighbouring pass's load or store |
| `unknown` | | wavelet, `TorchOp`, anything that does not say | nothing is assumed |

The knowledge was spread over a `_split` method per operator class,
broadcasting rules, `pointwiseOf` in the compiler and the planner. It is
now one table (`rules.h`, `Along`; `mrlang._rules.along`), and the first
rule that reads only labels is there: `separable`, the axes a product can
be applied in pieces along (no factor mixes or resizes them). It agrees
with today's slab planner where the axis reaches the output. Next
consumers, in order: the planner's case of an axis made and summed inside
a product (coils inside a normal operator), which lets `separable`
replace `_restrict` and the `_split` methods; the cost model (a `mixes`
axis sets a pass's working set, the cache term below); hoisting (`same`
along a loop's axis); the readout rule below. Known loss: `Multiply`
copies a weight out along an inner axis of length one, so `same` is seen
on leading axes only; the operators have to keep the broadcast shape.

**What stays in Python:** the classes the user writes (`mr.Sense`,
`mr.NUFFT`, `@`, `.H`, `.N`, `plan()` as text), which become thin
descriptions handed to the library; `TorchOp` and user torch functions,
which the library calls back; autograd registration; and reading facts
out of tensors with torch (is the basis real, which coordinates are
whole, counts of samples), handed over as attributes. Making a function
from samples (the point-spread function through FINUFFT) is numerical
set-up on torch tensors and moves last, if at all: it calls a library
either way.

**Order of the move:** the description of a product and the canonical
form first (they are stable); then rule 3, which exists in C++ already;
then each normal-operator rewrite as it is turned from a Python case into
a rule, never as a translation of the Python case as it stands, so nothing
is ported twice. Python cases that have no rule yet keep working through
the same call-back the library uses for `TorchOp`.

## From "Clinically Deployed Distributed MRI Reconstruction"

Anderson, Tamir et al., arXiv 1809.04195, section IV and Algorithm 1:
the T2 Shuffling normal `S^H F^H Psi F S` optimised by hand on a CPU over
BART (458 s to 150 s on one node). Each of its steps, as a rule here:

| Their step | In mrlang | Where it goes |
| --- | --- | --- |
| The basis moved past `F` and `S`: a K x K matrix per k-space sample, real, half stored | present: `Mix.H @ Diagonal @ Mix` as a packed real triangle (from bartorch) | normal-operator rewrites, to become a rule in `rules.h` |
| `Psi` does not care about the order of the data, so the data stay transposed between `F` and `F^H` (two of four transposes saved) | on the card: the line kernels leave lines in the transform's order between there and back, the same idea. On the CPU there is nothing to save yet: a library call transforms the whole volume | follows from the CPU schedule below; as a rule: a middle that is `each` along an axis may be read in any order along it |
| Coils outermost, panels of 10 to 20 rows per thread, maps fused into the row transforms and `Psi` into the transforms back, K intermediates instead of C x K | missing on the CPU. The one CPU trial of shared passes (187 ms against 129 ms for the sets) went through whole-volume transforms, not panels | item 1: `mri-emit-lines` with the host as a target. The host emulation already compiles the same blocks with c++, a tile of rows at a time; it has to be timed against the plain kernels and given threads. Measurable in the cloud; it is also the cache term the CPU cost model lacks (a pass whose working set fits the cache against one that does not) |
| Fully sampled Cartesian readout: one inverse transform along it before the solve, then independent 2-D problems, several at once with four cores each | missing. `SKIP_CONSTANT_AXES` skips the readout per application, which was slower; this rewrites the whole solve | normal-operator rewrites and `mri.each`: where the mask is `same` along an axis the transform `mixes`, the transform along it moves to the data, the axis becomes separable (`separable` then says so), and the solver runs the pieces side by side. Needs the labels to see `same` along an inner axis. Measurable in the cloud |
| Locally low rank in one pass over shifted blocks, without shifting the image | present (`runtime/low_rank.h`: blocks start at a cyclic shift) | solver thread; nothing to do |

### The CPU schedule: first measurement

The card's blocks compiled as C++ (`src/tests/bench_lines_cpu.py`; one
thread, `-O3 -march=native`, 4-core cloud machine, same results to 2e-7):

| Operator | Plain CPU kernels | Card's blocks on the CPU |
| --- | --- | --- |
| Cartesian normal, 4 x 96^3 | 34 ms | 348 ms |
| zero-filled convolution, 4 x 96^3 to 192^3 | 318 ms | 1987 ms |
| Cartesian normal, 8 x 256^2 | 3.1 ms | 23 ms |
| zero-filled convolution, 8 x 256^2 to 512^2 | 17 ms | 123 ms |

Six to ten times slower, although every tile stays within 48 KiB. So the
panels are not gained by reusing the card's blocks: those spend their time
in a radix-2 transform written for threads of a block (strides over a
thread index, shared-memory stages), where the plain kernels call oneMKL.
The schedule of Algorithm 1 has to be written for the host as its own
target of the pass: the same rules and the same load, middle and store
code, but a panel of rows gathered into a buffer that fits the cache,
transformed by the library a batch of lines at a time, and panels spread
over threads. That is the next measurement; until it exists the cost
model keeps no CPU numbers.

### The CPU schedule: the panels written for the host

A hand-written trial (`bench/panels/panel.cpp`, 90 lines; timed by
`bench/panels/bench.py`) of the schedule for
`sum over coils of conj(map) Z^H F^H K F Z map x`: coils outermost; lines
along z a row of columns at a time, gathered into a buffer with the map
fused into the load and transformed by the library (`runtime/cpu/fft.cpp`,
oneMKL here); then every z-plane on its own, zero-filled, transformed
along y and x, multiplied by the function and transformed back, in a
buffer that fits the cache; then z back with the conjugate map and the
sum fused into the store. Threads over rows and over planes. 4-core cloud
machine, results equal to 1e-7:

| 3-D Toeplitz normal | Sets (today's CPU default) | Zero-filled, whole-volume transforms | Panels |
| --- | --- | --- | --- |
| 4 coils, 96^3, 4 threads | 132 ms | 96 ms | 58 ms |
| 4 coils, 96^3, 1 thread | 434 ms | 317 ms | 204 ms |
| 4 coils, 64^3, 4 threads | 26 ms | 21 ms | 18 ms |
| 4 coils, 64^3, 1 thread | 81 ms | 101 ms | 53 ms |
| 8 coils, 160^3, 4 threads | 1758 ms | 969 ms | 615 ms |
| 8 coils, 160^3, 1 thread | 5117 ms | 3614 ms | 2529 ms |

So 1.5 to 2.9 times over today's default in 3-D, with the same function
memory as the eight sets and two image volumes in transit per coil. Where
it does not win: a Cartesian normal at the image's own size (the plain
kernel is one fused pass around a transform of the same size: 11 against
23 ms at 4 x 96^3, 4 threads) and 2-D (a plane already fits the cache;
the trial also has no threads over coils there).

Consequences: the host becomes a target of `mri-emit-lines` for products
with a zero-fill (the rules and the load, middle and store code are the
ones the card uses; the passes are these panels, threads through
`mrlang_parallel_for`), built into the CPU catalog, and the Toeplitz
normal takes it on the CPU in 3-D once the generated version reproduces
these times. Still to try in the trial's form: lines along y only for the
filled columns, a packed matrix in the middle (subspace), and panels for
the sets themselves.

### The CPU schedule: written by the compiler

The generated kernels need no change for this. `lines.cuh` has a second
set of passes for the host (`MRLANG_LINES_LIBRARY`): the load, middle and
store the compiler wrote are the same, a pass gathers a panel of lines
into a buffer of at most 256 KiB, calls the library's transform on the
batch, and panels go over the threads through `mrlang_parallel_for`. Any
length is taken. The same sizes as above, generated against the trial
and today's default:

| 3-D Toeplitz normal | Sets (default) | Generated panels | Hand trial |
| --- | --- | --- | --- |
| 4 coils, 96^3, 4 threads | 132 ms | 66 ms | 58 ms |
| 4 coils, 96^3, 1 thread | 434 ms | 299 ms | 204 ms |
| 4 coils, 64^3, 4 threads | 26 ms | 20 ms | 18 ms |
| 8 coils, 160^3, 4 threads | 1758 ms | 769 ms | 615 ms |
| 8 coils, 160^3, 1 thread | 5117 ms | 2516 ms | 2529 ms |

What is left of the trial's lead is its fusing of the y, x and back
passes inside one z-plane (the generated kernel takes five passes over
the volume, the trial three): a choice of schedule for the compiler to
make on the host, next. As in the trial, a Cartesian normal at the
image's size and 2-D lose to the plain kernels (20 against 8 ms; 5.9
against 3.5 ms) and do not take this path.

In the library since: `tools/build_lines.py --host` builds
`lines_cpu_<level>.so` (the 24 zero-filled forms, 0.4 to 0.5 MiB a level),
`_runtime.kernel` looks a form up there on the CPU, and `NUFFT._panels`
makes the zero-filled convolution the CPU default in 3-D without a basis.
Through `mr.Sense(...).N`, 4 threads: 4 coils 96^3 70 ms (sets 117 to
132), 4 coils 64^3 24 ms (40), 8 coils 48 x 64 x 80 39 ms (72); the same
operator to 2e-7. Not yet: a packed matrix in the middle (subspace keeps
the sets), three passes instead of five, other platforms' libraries
(built by the packaging jobs).

## Inside the library's transform

A transform at the image's own size is cuFFT's best case, and the generated
line kernels do not beat it there (A40, 192^3, 8 coils: 23.8 ms against 20.2
for cuFFT between loops of ours). What cuFFT leaves on the table are the
loops around it, each of which reads and writes whole volumes. bartorch
puts them into cuFFT's first read and last write as callbacks compiled ahead
of time to LTO-IR (`src/csrc/ops/fft_callbacks_lto.cu`, `grid.cuh`), and the
A40 showed the price of not having them: the normal of gridded samples at
256^3, 6 coils, rank 4 took 174 ms and 8039 MiB here, 112 ms and 5790 MiB
there.

So the emitter writes for such a product, beside its line kernel, what the
callbacks have to know (`Calls` in the generated unit), and
`runtime/cuda/lines/callbacks.cuh` is bartorch's scheme over any load,
middle and store: spectra gathered at the places that were sampled, the
matrix applied there, one volume for all coils and coefficients. Images
side by side (frames, or the lines of an axis the pattern does not vary
along) are one batch of transforms. `tools/build_lines.py --callbacks` builds
178 forms, 5.6 MiB. The host runs the same callbacks around its own
transform, which is how they are tested.

A40, normal operator, full coil maps, whole-card peak:

| | cuFFT between our loops | callbacks |
| --- | --- | --- |
| gridded samples 256^3, 6 coils, rank 4 | 164.5 ms, 4764 MiB | 103.0 ms, 3560 MiB |
| Cartesian 256^3, 8 coils | 47.8 ms, 2052 MiB | 32.7 ms, 1926 MiB |
| Cartesian subspace 192^3, 8 coils, rank 4 | 94.6 ms, 3348 MiB | 64.3 ms, 3134 MiB |

Two layouts for whole readouts, planes one behind the other and planes point
beside point, were slower on that card and are off (`MRLANG_PLANES`): it
fetches 64 bytes at a time, and either layout jumps from line to line in the
image.

The full-transform callback requires a distinct packed entry at each sampled
point. Where entries are shared along a whole readout, only the plane callback
can gather the spectra without two points overwriting one another.
`MRLANG_PLANES=0` disables the plane callback; it does not admit a full-volume
callback for those shared entries. The other legal kernels remain candidates.

With the coils as k-space kernels (`mr.Sense(kernels, shape, kernels=True)`,
bartorch's `kernels=True`, or a number to make them from full maps) the map of
one coil at a time is made in one buffer, the transforms add into the
solver's own vector, and nothing the size of all coils exists.

## Thresholds that should be a cost model

Each of these is a constant set from one or two measurements, most on the
RTX 4060 or on a 4-core cloud CPU:

| Choice | Constant today |
| --- | --- |
| whole or in slabs; slab size | `_stream.WHOLE_UP_TO` 32 MiB, `SLAB_TARGET` 16 MiB |
| doubled grid, frequency sets, pairs, octet, the generated kernel whole or in units | none any more: `_schedules.py` (seconds and bytes of each; speeds on a card provisional until fitted) |
| line kernels, library transforms, or callbacks inside those | none any more: `_choices.kernel_of`; `MRLANG_LINES=1`, `0` or `callbacks` by hand |
| segments in one coil loop | `segments_in_cache` 1 MiB on a processor, `segments_stacked` 0.1, and seconds on a card |
| items in one coil loop | none any more in 2-D: `_choices.together`; volumes one by one |
| Cartesian normal over varying axes only | `SKIP_CONSTANT_AXES` off |
| lines to a tile where a launch has few blocks | `spread` in lines.cuh: at least 2.5 blocks a processor |
| zero-filled length on a card | 2^k or 3 2^k within an eighth, else an odd factor |
| compressing the function to where samples reach | frequency sets: follows `low_memory`; line kernels: `compress=True` only |

One model can replace them. For each candidate schedule it counts what
the measurements keep pointing at: passes over a volume and the bytes each
moves (the CPU results follow this almost alone: sets at image size beat
the zero-filled grid), transform stages and their length, kernel launches
(what bounds 2-D on a card), and peak bytes against the budget. A device
is four numbers: memory bandwidth, cache or shared-memory size, launch
cost, transform throughput. They are measured once per machine by a
one-second probe and cached, with the present constants as the fallback.
`plan()` then prints the candidates and their estimated costs, so a wrong
choice is visible.

### Predicted, tried, remembered (2026-12-24)

Matteo asked for all three ways to find the fastest schedule at once, and
for FFTW's wisdom. The first two choices of the table are now made so:

1. **Formula.** `_counts.py` walks the factors of any operator and lists its
   passes over memory: bytes moved, transform work, products between the
   transforms, the data in flight, launches. There is no case for a kind of
   scan. `_choices.seconds` turns that into a time with the machine's speeds:
   memory, cache and its size, library transform along the last axis and along
   others alone, transform inside a line kernel, products, a launch.
2. **Fit.** `src/tests/bench_choices.py` draws encodings at random and times
   each in every way it can run, one process a way, with its peak memory
   (`bench/timings.jsonl`). `tools/fit_cost.py` finds what part of its raw speed
   a machine reaches in real operators. Halide trains its cost model this way.
3. **Measurement.** An unknown machine is timed once (half a second). Ways the
   formula has within a factor 1.6, or whose trial takes under 0.1 s, run a few
   times on zeros-and-ones data; the winner is kept in
   `~/.cache/mrlang/wisdom.json` with its times. The key holds the machine, its
   driver, the kernels' version, the form and all sizes, so an old entry is not
   found rather than wrong. `mr.wisdom.save`, `load`, `forget` and `table` are for
   doing it by hand, `MRLANG_WISDOM=0` leaves the formula alone.

On the A40, over ten choices in random encodings that were not used in the
fit and with the formula frozen before: right in 9 by formula alone (within 3 %
of the fastest; 0.6 % lost on average, 6 % at worst), in 10 with trials (which
ran in 6), at no more memory.

On a 4-core Xeon, over 30 choices in 60 newly drawn encodings, judged once
with the formula as it shipped: right in 28 by formula alone (1.5 % lost on
average, 32 % at worst), in all 30 with trials (which ran in 10), 1 MiB more at
most. Single times are less certain than the order: off by 27 % in the median,
and by up to a factor 2 for one in ten.

2-D images with many coils were a hole: at 320 x 320 with 64 coils the
formula took line kernels, 17.3 ms where cuFFT needs 7. It counted on the
card's cache to hold what a launch reads again, which on the A40 it does not.
Without that, and with 33 more timings in the fit, the formula alone loses 2 %
on average over 56 choices, 25 % at worst (6 % and 152 % before); with trials
it finds the fastest in all 56. These are the fitted cases, not held-out ones.

**Processors have a formula of their own** (`_host.py`), since a card's five
speeds do not describe one. It counts, for each parallel loop:

- how many bytes ago the data were last touched, which says whether they come
  from a core's cache, the shared one or the memory. The rate for each distance
  is measured on the machine (Bryant and O'Hallaron's memory mountain);
- how many threads have work: three coils on four threads leave one idle, and
  two threads on one core do less than two cores;
- the FFT library's price of a length. In oneMKL a length with a factor 17 or
  31 (136, 272, 310, 496) costs 4 to 5 times its neighbours, which matters for
  EPI matrices, so the runtime has passes of its own for factors from 17 to 127
  (`PrimePlan` in `runtime/cpu/fft.cpp`), 1.5 to 2 times a neighbour's price down the
  columns and 2 to 4 along the rows;
  in DUCC0, used on AMD and Arm, much less;
- memory the system has to clear: answers above 32 MiB (or more than 64 MiB of
  them together), which are given back after every call;
- products between coefficients by the core's clock and registers. In a line
  kernel on x86, 3 coefficients cost nearly what 4 do, as they leave part of a
  register empty.

A volume's plain kernel is counted, and tried, in the groups of coils the planner
would give it; its line kernel gets them all.

The timings are in `bench/timings-cpu.jsonl.gz`: 17,000 on processors that
GitHub lends (AMD EPYC 7763 and 9V45, Xeon 8573C and 6975P-C, Neoverse N2) with
1, 2 and 4 threads, the EPI matrices among them. All ways of a case are run in
turns in one process, and the least time of each is kept, as such machines drift
by up to 60 %. `.github/workflows/cpu-timings.yml` runs it for a commit
with `[timings seed fit]` in its message, pushed to a branch `timings/...`.

Judged once, with the formula frozen, on 17,000 timings that were not fitted
(AMD EPYC 9V45 and 9V74, Xeon 6975P-C, Neoverse N2 and V3; the fit had seen neither
the 9V74 nor the V3). Right means within 3 % of the fastest way:

| Choice | Cases | Right by formula | Time lost, mean / worst | Memory, mean / most | Right with trials |
|---|---|---|---|---|---|
| Flat images side by side or one by one, plain or line kernel | 2109 | 88 % | 1.4 % / 49 % | +0.7 / +149 MiB | over 99 %, 5 % at worst |
| The same, formula before | 2109 | 35 % | 15 % / 288 % | | |
| Volumes, plain or line kernel | 859 | 88 % | 2.0 % / 55 % | -2.4 / +448 MiB | 98 %, 33 % at worst |
| Off the grid: sets or zero-filled | 2181 | 97 % | 0.6 % / 114 % | 0 / +66 MiB | over 99 % |

Memory is what the way taken holds above the fastest one. Single times are off by 9 %
in the median for flat images and 14 % for volumes. The formula before had its
own speeds of the machine; two of them were not on record here and are taken from
their relation to others on the first machines.

What it does not know: on Intel the plain kernel's products take 1.6 times
what they do on AMD for the same clock and registers. A trial finds that out.

Two rules were checked and left alone, as they are already close to the best:
how many coils a call takes, and frequency sets against a zero-filled grid. One
thing to look at in the runtime: the transform of a wave encoding over (z, y)
goes one x at a time, so that a cache line is read again for each place in it
(`runtime/cpu/fft.cpp`; the formula counts it so, it was not timed by itself).

What the formula cannot explain is worth a look for itself: on the A40 the
line kernels for frames in 2-D and for stacks of stars take about twice what
their bytes and arithmetic need.

A choice among ranks of one problem is made without trials. Still constants:
slabs, sets or units, segments, the signal model apart.

### The model of the normal operator's schedules, reporting only

`src/mrlang/_cost.py` counts, for the sets, the doubled grid, the pairs,
the octet and the generated line kernels: bytes read and written by the
passes, transform work (points times log2 of the length, kept apart for a
library transform and for one inside a line kernel), launches, and bytes
held. `plan()` of a normal operator prints the candidates per coil,
cheapest first, with the one the thresholds took marked; kernels that do
not exist at that size are listed with the reason. Nothing is decided by
it.

A device is four numbers. For the card they are fitted
(`tools/fit_cost.py`) to the thirteen RTX 4060 timings on record:
bandwidth 3.1e11 bytes/s, library transform 7.8e10, in-kernel transform
2.8e11, launch 25 microseconds. With them every measured order comes out
right (octet < pairs < sets in 3-D, doubled grid < sets in 2-D) and
ten of thirteen times are within a factor 1.4; the three that are not, in
two cases:

- 64^3, 4 coils: the model says 2.1 and 6.9 ms where 1.2 and 3.4 were
  measured; at that size everything fits the cache of the card, which the
  counts do not know;
- 2-D sets, 8 x 256^2: 1.9 ms against 2.9 to 7.3 measured on a shared
  card; four sets cost more there than their bytes and launches say.

One timing pair the fit cannot see through: the octet at 192^3 took 9.4 ms
for one coil and 65.7 for four, seven times as long, where the counts say
four. To be looked at on the card.

On the CPU the two timings on record (sets 129 ms, zero-filled passes
187 ms at 4 coils, 96^3) cannot both be met by these counts with positive
numbers: something the counts miss decides there, most likely the cache
(a set stays at image size; the zero-filled grid is eight times larger).
So no CPU estimate is printed, and the next version counts passes whose
working set exceeds a cache size apart from those that fit.

Next: a probe that measures the four numbers on the user's machine (one
second, cached), the cache term, coils run together, a basis, and only
then letting the model choose where it and the thresholds agree on every
recorded case.

## Order

1. **Line transforms as rules (item 1).** It is the largest speed lever
   found so far (3 to 4 times on the card for 3-D), it is where the
   compiler is least general, and the host emulation checks it without a
   card. First step: forward and adjoint alone, through the same passes.
2. **The cost model with pass and byte counts**, first only reporting
   beside the present thresholds, so the two can be compared on every
   machine a tester runs before the model decides anything.
3. **Normal-operator rules in the compiler (item 2)**, starting with the
   sums that share both ends, which removes the Python special cases of
   segments, items and sets.
4. **Catalog of passes (item 3)**, once 1 and 3 make it possible.
5. `mri.each` and loop hoisting; fusing solver updates.

State on 2026-12-23: 1 is done for one transform, a transform and its
adjoint, and chains (wave), on the card's code and its host emulation; 2
is reporting; the library of deciding rules exists with the pass split
and the per-axis labels. Next, both measurable in the cloud: the host as
a target of the line kernels in panels (1, and the CPU cache term of 2),
then the readout rule and the first normal-operator rewrites in `rules.h`
(3).

What needs the card before it can be trusted: every default that picks a
line kernel, and the device numbers of the cost model.

### Three passes on the host (after the CPU default)

On the host the generated kernel now takes the two inner axes of a volume a
plane at a time (`pass_planes` in `runtime/cuda/lines/lines.cuh`): a plane is
zero-filled, transformed along both axes, multiplied by the function and
brought back in a buffer of its own, so the volume is crossed three times
(z in, planes, z back) in place of five. This is the hand trial's schedule
(`bench/panels/panel.cpp`, after Anderson, Tamir et al., Algorithm 1), now
written by `mri-emit-lines`; the card keeps its five passes.

| 3-D Toeplitz normal, cloud CPU, 4 threads | sets | five passes | three passes |
| --- | --- | --- | --- |
| 4 coils, 96^3, through `mr.Sense(...).N` | 115 ms | 70 ms | 43 ms |
| 4 coils, 64^3 | 25 ms | 24 ms | 12 ms |
| 8 coils, 160^3 (kernel alone) | 1758 ms | 769 ms | 459 ms |

### A matrix in the middle on the host

`pass_planes` also holds the planes of every coefficient together and applies
the packed matrix between their transforms. Measured through
`mr.Sense(..., basis=, toeplitz="lines").N` (cloud CPU, 4 threads, 4 coils,
4 coefficients): 96^3 404 ms against 1023 ms for the sets; 64^3 164 against
274 (real basis) and 130 against 318 (complex); the two agree to 3e-7.
It is the default since; sets of maps with a basis still take the frequency
sets.

### Transform length, sets or zero-filling, and memory: one choice

On the CPU `NUFFT._panels` asks `_cost.convolved` which is faster, the
frequency sets at the image's own length or one zero-filled grid whose passes
all frequencies share, and `_cost.accepted` whether the faster one fits.  The
length of the grid (`_cost.zero_filled`) belongs to the same question: a line
transform is priced by its prime factors, and by a table where the library
departs from them.  oneMKL takes 2.1 ns a point at 768 and 2.2 at 1536, 0.87 at
784, in four separate measurements; so 384 pixels go to 784, not 768.  An image
of 386 = 2 x 193 pixels has no fast transform at its own length, which is what
the sets use.

A stack of stars asks once for the 2-D function that all its slices share; axes
whose samples lie on the grid keep their length.  A matrix across coefficients
sits between the two innermost transforms (`pass_mixed` in `lines.cuh`).

| cloud CPU, 4 threads, normal operator, ms | sets | zero-filled |
| --- | --- | --- |
| 256^2, 8 coils, two sets of maps | 9.3 | 4.3 |
| 256^2, 8 coils, a phase per slice | 22 | 13 |
| 386^2, 8 coils | 60 | 11 |
| 386^2, 8 coils, rank 4 | 288 | 77 to 88 |
| 32 x 256^2, 8 coils, stack of stars, half of kz | 462 | 200 (plain kernel) |
| 32 x 256^2, 8 coils, stack of stars, all kz | 316 | 127 (line kernel) |

The function takes as much memory as all the sets' functions together; under a
budget it does not fit, the sets stay.  A card still transforms its sets at the
image's length.

### The readout rule

`rules::readout` (runtime/common/rules.h; `_rules.readout`, `_rules.decouple`
in Python): along an axis that a transform mixes and that every factor after
it treats alike (a mask given with size one along the readout), the transform
moves to the data, `to_data(y)`, and the reduced operator no longer mixes the
axis: `separable` then says the reconstruction is one independent problem for
each place along the readout (Anderson, Tamir et al., arXiv 1809.04195). To
read this, a weight's label is now `same` along the axes it was given with
size one, also where the kernel had it expanded.

Nothing applies the rule by itself yet, because with the present kernels the
reduced operator is slower: 8 coils, 96 x 96 x 128, normal operator 28 ms
whole against 183 ms reduced (the transform along two inner axes is strided),
and with the readout leading 51 against 55 ms (no fused form). The gain the
paper reports comes from the schedule, not the operator: each place along the
readout solved as its own 2-D problem on one core, the whole solve inside the
cache. That needs the solver's loop inside the piece, which is the next
section.

## Firm goals added on 2026-12-23 (Matteo)

"of course the compiler shall be able to fuse the bloch model together with
other operators, and also fuse with optimizer - IMO that is where it would
clearly outperform existing high performance libraries", and "if a custom
torch operator is set in between, it should fuse before and after".

### A torch operator in the middle (holds today)

Checked and now tested (`test_a_torch_operator_in_the_middle_leaves_both_sides_fused`,
`..._keeps_the_toeplitz_normal_between_its_sides`): the factors before and
after a `TorchOp` are each one kernel, forward and adjoint, and in the normal
operator everything between the function and its adjoint is the one kernel
`E.N` is by itself (the Toeplitz function for a NUFFT, never the gridding).
The limit that remains is not the function's: a side that is not a catalog
form as a whole, such as `Diagonal @ Diagonal`, runs as the largest catalog
pieces. The catalog of passes removes it and therefore moves up, to directly
after the model and solver interfaces below.

### Signal models and solver steps as parts of passes

Both are the same step for the compiler: something per voxel that joins a
pass which is already there.

| What | Where it joins | Kernels it adds |
| --- | --- | --- |
| model Jacobian `J` (per voxel, parameters to contrasts) | the first load: the loaded value is `J p` in place of the image | one load functor per model, not per product |
| `J^H` | the last store | one store functor per model |
| CG / FISTA / ADMM update (`x += a p`, `r -= a q`, threshold) | the last store of `A^H A p`, which already writes every voxel | one store functor per update |
| dot products (`p^H A^H A p`, `r^H r`) | the same store, summed per block or thread and reduced at the end | none (a flag on the store) |
| the next direction `p = r + b p` | the first load of the next application | one load functor |

The number of kernels stays a sum, not a product, because the passes are
templates over their load, middle and store (lines.cuh): a model or an update
is one functor, and the catalog of passes holds passes and functors apart
(pass kinds x functors written once, joined when the library is built for the
combinations in use, or at load by a table of entry points for the host).
Today the models with `J^H E^H E J` in one kernel are fixed catalog forms,
and the solver's updates are passes of their own.

Order by estimated gain (bytes moved per iteration, 3-D, card):

1. Solver updates and dot products in the last store. A CG iteration on a
   volume moves the image about 10 times outside the operator (two updates,
   two dot products, the new direction) against 5 passes inside; fusing
   leaves the operator's passes alone. Largest gain for Cartesian and
   Toeplitz normals, where the operator is cheap; this is also what makes the
   readout rule pay (the whole solve of one 2-D problem in cache).
2. Catalog of passes (any run of pointwise factors, with a model or a user's
   weights, is one kernel).
3. Model Jacobians in load and store, generalising the fixed forms.

Interfaces to agree: with the models thread, a per-voxel functor
(`load(g)`, `store(g, v)` over parameter maps, with the Jacobian's columns)
emitted from the model's own code; with the solver thread, the updates as
store functors and the scalars returned by the kernel, so its loops call one
entry point per iteration.

### The whole solve as one program (Matteo, 2026-12-24)

"The compiler should perform whole program optimization": encoding, signal
model, sparse solver, proximal step and priors.  The unit is one iteration.
CPU, 4 cores, nothing of this has run on a card.

Where an iteration spends its time before these rules: the normal operator 72
to 87 %, wavelets or finite differences 5 to 24 %, vector passes 3 to 7 %.

1. **One axis order for the whole solve** (`_layout.py`, `_cost.turned`).  A
   Cartesian pattern that is the same along an axis needs no transform there,
   and every place along it is a flat problem that fits a core's cache.  The
   axis goes in front of the image, the maps, the solver's vectors and the
   axes each prior names (`Prior.moved`); the answer is put back at the end.
   Taken only where every prior can say what it looks like in the new order,
   the maps' copy fits the budget and the product's kernel was built.
2. **Passes put off and run together** (`runtime/cpu/sweep.h`).  Vector
   updates, shifts, wavelet steps and thresholds between two products go a few
   places at a time through all of them, along an axis they have apart.  The
   same bits; 8 % faster to 3 % slower on its own.
3. **Line kernels called from the C++ loop** (`Step.plain`), not through
   Python, as the next rule needs.
4. **The product in the same trip** (`Step.moves`, `Cpu::through`).  A kernel
   whose image's first axis is one of separate problems says what a place more
   changes in its arguments.  FISTA goes from the product through the gradient
   step, the prior and the momentum a place at a time; the gradient is never an
   array.  Where the prior leaves the places apart too, all iterations of a
   place run before the next one: that is Anderson, Tamir et al., one readout
   place after the other, found by the general rule.  A shift that differs from
   one iteration to the next along the places ends a trip (`sweep.h`).
5. **Maps read as they lie** (`Step.gather`): eight places at a time are brought
   into the kernel's order, times a phase of the image where there is one.  A
   processor makes no copy of the maps (`arrange::ordered`).
6. **Conjugate gradients and ADMM** by the same two rules (`Cpu::joins`,
   `Cpu::trips`).  The new direction, the product with it and their scalar
   product are one trip, the step along the residual another: a scalar that a
   pass reads is what ends a trip.  In ADMM with priors on the image itself
   the last step of a linear solve, the splits and the first product of the
   next solve are one trip.  Where a split works in the linear solve's memory
   (finite differences, wavelets) one waits for the other.
   No gain to measure (4 cores, `MRLANG_TOGETHER` 0 against 1, two runs each):
   CG 192^3, 8 coils, 116 and 140 ms against 124 and 137, 702 MiB both; ADMM
   with an l1 prior, 519 and 537 against 574 and 549 ms, 756 MiB both; CG
   128^3, rank 4, 271 and 294 against 278 and 265 ms, 339 MiB both.  Every
   vector of theirs outlives the product, so no array goes away as in FISTA.
7. **A prior made of others is a list of steps** (`PROX_LIST`, `pieces` in
   `_native.py`): wavelets on some maps, a bound on one, nothing on the coils,
   in C++.  No gain to measure: T1 from 51 radial images of 386 x 384, 3
   coils, synthetic data, one FISTA iteration, two runs each: 318 and 333 ms,
   47 MiB, against 358 and 328 ms, 44 MiB with the prior in Python.  The normal
   operator, signal model and coil maps included, is nearly all of it.
8. **The coils of an image share the signal model** (`mri-emit-lines`,
   `maps_to_image` and `image_to_maps`; flat images, on the host): the sum over
   the maps is made once an image, a map after the other, and gone back through
   once, instead of in every coil's load and store.  The joint kernel of the
   T1 case, 51 images, 3 coils, 4 cores: 247 ms against 310 to 350.  A choice
   between the two ways for every value, inside the load, had taken all of the
   gain: the loops no longer vectorized.
9. **A solve taken apart** (`_places.py`).  Where the pattern is alike along the
   readout and no prior looks across it, FISTA, conjugate gradients and ADMM run
   all their iterations on a few places before the next ones: one operator, whose
   maps are filled again for every part.  The solver's vectors, the maps in the
   solve's order and the operator's working memory are those of a few places.
   Rule 4 did this inside FISTA's passes; its vectors were still of the whole
   volume, and conjugate gradients, whose scalars need every place, could not
   take part.  Now each part has scalars of its own, and its residual functional
   is at most that of the whole after as many iterations.  On a card the
   parts are of 2^21 points (32 places at 256^2), within 5 % of the fastest size
   tried.  `MRLANG_PLACES`: 0 off, more than 1: so many places at a time.
   Stacks of stars and spirals go slice by slice in the same way, with a basis
   too (`_encodings._stacked`): one 2-D function for all slices, no transform
   along kz.
   Where a prior or a network does look across the readout, the linear solves
   inside ADMM, its unrolled steps and their gradients still go a few places at
   a time (`runtime/parts.h`, whole-step.md).
10. **Items one after another** (`_items.py`).  Frames, phases and contrasts with
   samplings of their own, Cartesian or not, never meet in the normal operator: all
   iterations run on one of them (small planes: on a few), whose places along the
   readout are taken apart in turn.  Beside a prior along time, the linear solves in
   ADMM and in unrolled steps do the same (`runtime/parts.h`, a list inside a list).
   Four cores, 4 coils, 10 iterations (ADMM: 2 steps of 5):

   | | all frames at once | one after another |
   |---|---|---|
   | CG, Cartesian, 16 x 128^3 | 4.96 s, 1024 MiB | 2.08 s, 310 MiB |
   | CG, radial, 12 x 96^3 | 4.34 s, 405 MiB | 4.20 s, 114 MiB |
   | FISTA, 3-D wavelets, Cartesian, 10 x 128^3 | 4.54 s, 516 MiB | 2.83 s, 208 MiB |
   | FISTA, 3-D wavelets, radial, 12 x 96^3 | 5.0 to 5.7 s, 343 MiB | 4.8 to 5.9 s, 116 MiB |
   | ADMM, L1 joint over time, Cartesian, 10 x 128^3 | 3.05 s, 800 MiB | 1.45 s, 640 MiB |
   | ADMM, L1 joint over time, radial, 12 x 96^3 | 4.29 s, 486 MiB | 4.00 s, 351 MiB |

   The same on an A40 (8 coils, planes 16), ms of a solve and MiB beside the data:

   | | all at once | one after another |
   |---|---|---|
   | CG, Cartesian, 16 x 192^3 | 2375, 3456 | 2040, 1161 |
   | CG, radial, 8 x 192^3 | 3560, 2484 | 3534, 1026 |
   | FISTA, 3-D wavelets, Cartesian | 2540, 2720 | 2839, 1095 |
   | FISTA, 3-D wavelets, radial | 3572, 2116 | 3606, 980 |
   | ADMM, L1 joint over time, Cartesian | 2463, 4320 | 2160, 3733 |
   | ADMM, L1 joint over time, radial | 2859, 2916 | 2778, 2268 |
   | CG, 200 planes of 192^2 | 191, 225 | 57 at a time: 227, 128 |

   Small planes lost 17 to 19 % with all three solvers for 100 MiB and less, so a card
   takes them together until the solver's vectors are 256 MiB (`MODEST` in `cost.h`).

11. **Every flat image at its own size, a coil a thread, into one sum**
   (`planes_in_turn` in lines.cuh, 2026-12-25).  A thread took whole images only
   while they fit a core's cache, and kept a sum of its own.  Now all add into one
   sum, 32 rows at a time in the order of the coils, so that the answer is that of
   one thread to the last bit and no sum is copied.  The other way for these, the
   plain kernel, holds an image for every coil it takes and goes over the memory
   between its steps.  So the size no longer matters, uneven numbers of coils go
   this way too, and 32 coils are no longer cut into slabs of five.  Four cores
   (AVX-512), 4 coefficients, ms before / now: 320^2, 8 coils 21 / 10; 512^2, 8
   coils 108 / 38, 5 coils 72 / 31, 2 coils 18.5 / 16.5; 320^2, 32 coils 73 / 30;
   one image of 640^2, 8 coils 22 / 12.  Between the passes 512^2 with 8 coils holds
   33 MiB; with a sum for each thread it was 58.  One coil alone stays with the plain
   kernel.
   `_cost.turned` puts the readout in front for large planes as well: CG, 8
   iterations, 8 coils, 4 coefficients, 16 x 320^2 2220 to 1130 ms, 246 / 250 MiB;
   12 x 432 x 496 5.4 to 3.4 s, 386 / 320 MiB; ADMM with TV, 16 x 320^2, 4 coils,
   3 iterations 4.8 to 2.7 s, 322 / 325 MiB.

30 products, 4 cores, two runs each; a wavelet or differences in the plane:

| solve | whole: s, MiB | 16 places at a time |
|---|---|---|
| CG, 256^3, 4 coils | 3.4 and 3.4, 516 | 2.6 and 2.6, 196 |
| CG, 128^3, rank 4, 8 coils | 3.8 and 5.1, 407 to 987 | 3.8 and 4.0, 215 to 278 |
| FISTA, wavelets, 256^3, 4 coils | 5.1 and 5.1, 404 | 5.0 and 5.4, 184 to 232 |
| FISTA, wavelets, 128^3, rank 4, 8 coils | 5.4 and 5.5, 369 | 4.9 and 5.1, 205 to 212 |
| ADMM, total variation, 192^3, 8 coils | 2.6, 327 | 2.2, 131 |

On an A40, 256^3, 8 coils, ms an iteration and MiB beside the data, in parts of
2^22 points (total variation was also run with 32 places: 288.9, 368):

| solve | whole | taken apart |
|---|---|---|
| CG | 35.3, 528 | 28.4, 544 |
| FISTA, wavelets in the plane | 38.8, 412 | 32.4, 515 |
| CG, 4 contrasts | 157.7, 2208 | 124.7, 1538 |
| ADMM, total variation in the plane | 360.8, 784 | 275.9, 608 |
| CG, data in host memory | 44.6, 848 | 40.0, 448 |
| FISTA, data in host memory | 149.3, 512 | 43.5, 419 |
| CG, 4 contrasts, data in host memory | 163.3, 2048 | 149.5, 1026 |

A stack of stars with a basis, 64 x 192^2, rank 4, 6 coils, 4 cores
(`bench/stack.py`):

| normal operator | setup: s, MiB | CG iteration: ms, MiB |
|---|---|---|
| one 3-D function | 4.6, 1280 | 656, 293 |
| one 2-D function for all slices | 0.9, 282 | 494, 504 |
| the same, slices taken apart (default) | 1.0, 282 | 439, 205 |
| the same, 4 slices at a time | 1.1, 282 | 522, 104 |

The same on an A40, CG iteration in ms and MiB:

| | 64 x 192^2, a launch each | many in one | 128 x 256^2, a launch each | many in one |
|---|---|---|---|---|
| one 3-D function | 29.3, 288 | 24.0, 288 | 96.0, 1024 | 81.4, 1024 |
| one 2-D function for all slices | 50.1, 504 | 20.1, 504 | 140.0, 1792 | 73.0, 1792 |
| as many slices at a time as fill a kernel (default) | 87.6 | 19.3, 342 | | 69.6, 736 |
| 16 slices at a time | 49.2, 208 | 19.8, 208 | 135.7, 496 | 69.8, 496 |
| 4 slices at a time | 49.6, 106 | 20.4, 106 | 136.9, 316 | 72.6, 316 |

The slices need less arithmetic and lost all the same at first: every slice, coil
and coefficient was a launch of its own, 3456 a product.  Since then the generated
kernels take many flat images in one launch (`MRLANG_LINES_MANY` in lines.cuh),
some 70 a product here, and slices are faster than the volume in less memory.

| whole iteration | ms before | ms after (rule 1) | peak above the data, MiB |
|---|---|---|---|
| FISTA, wavelets, 192^3, 8 coils | 414 | 179 | 655 to 710 |
| FISTA, wavelets, 256^3, 4 coils | 626 | 294 | 1041 to 1169 |
| ADMM, total variation, 192^3, 8 coils | 1508 | 647 | 756 to 810 |
| CG, 192^3, 8 coils | 343 | 98 | 648 to 702 |
| FISTA, wavelets, 128^3, rank 4, 8 coils | 768 | 306 | 1294 to 476 |

Rules 4 and 5 on top of that (this machine varies by about 20 % between runs):

| whole iteration | rule 1: ms, MiB | 4, maps copied | 4 and 5, maps as they lie |
|---|---|---|---|
| FISTA, wavelets, 256^3, 4 coils | 350, 1041 | 300, 1041 (default) | 475, 529 |
| the same, wavelets across the readout | 320, 1035 | 210, 1036 | 180, 524 (default) |
| the same, 192^3, 8 coils | 187, 653 | 130, 654 | 126, 222 (default) |
| CG, 192^3, 8 coils | | 120, 702 (default) | 250, 270 |
| FISTA, wavelets, 128^3, rank 4, 8 coils | 310, 411 | 288, 412 | 313, 290 (default) |

The last column leaves out 64 MiB of gathered maps that the four threads keep.

### On a card: which way each encoding runs (A40, 2026-12-24, 26253bd)

Normal operator, 8 coils unless said; ms and the whole card's peak in MiB.
An 8 GB budget changes none of these by more than 1 % or 6 MiB.

| encoding | cuFFT kernel | generated line kernel | default |
|---|---|---|---|
| Cartesian 192^3 | 20.2, 1052 | 23.8, 1046 | cuFFT |
| Cartesian 64 x 256 x 384 | 17.7, 970 | 16.4, 964 | cuFFT |
| 4 coefficients, 64 x 256 x 256 | 56.3, 1924 | 40.6, 1790 | lines |
| after iGROG, 4 coefficients, 192^3 | 91.5, 2270 | 84.0, 2048 | lines |
| wave, 192^3 | 267.9, 1376 | 67.2, 1370 | lines |
| wave, 64 x 256 x 256 | 111.1, 946 | 34.1, 940 | lines |
| wave with a basis, 64 x 192 x 192 | 213.1, 2106 | 90.8, 1884 | lines |
| 6 segments, Cartesian 192^3, 4 coils | 61.2, 4510 | 59.3, 2020 | lines |
| cine, 20 x 384^2 | 5.6, 436 (a kernel per frame) | 13.9, 468 | cuFFT |
| stack of stars, 192^3 | 81.7, 1322 | 95.8, 1324 | cuFFT |

The choice is made by `_choices.kernel_of`.  A signal model around a normal
operator goes into its kernel where its images do not fit an eighth of the
budget (`_apply._model_apart`), or where that is faster in a trial: every coil
reads the model again.  Around a Toeplitz normal: 135 ms and 3074 MiB inside; outside 113
and 3344 with the same transform, 77 and 3992 with cuFFTDx.  Without zero-filling:
T1 of 40 images, 4.44 ms inside and 0.75 outside.

### Labels beyond Liberman and Poser

Matteo asked whether newer representations than fully connected, shared and
independent help. Present labels: same, each, mixes, resizes, unknown. Three
more are foreseen, each added only when a rule reads it:

| Label | Operators | What a rule gains |
| --- | --- | --- |
| neighbours (reach r) | finite differences, wavelets, convolutions | pieces with an overlap of r instead of the whole axis |
| in sequence | Bloch / EPG along the echo train | order fixed along the axis, voxels in parallel: the model as a load functor |
| scattered | gridding and interpolation | the trajectory decides; pieces only after sorting into bins |

A weight is also marked as changing at each iteration (a Jacobian) for the
cost model. For the transform passes themselves, Monarch matrices (Dao et
al., arXiv 2204.00595: products of block-diagonal matrices and permutations)
describe exactly what a pass along one axis is, a block-diagonal factor
between two permutations, so a schedule of passes could be written and
compared as such a product; to be read before the catalog of passes is laid
out.

### One construct for "a step that carries a state"? (to weigh)

Raised after Matteo asked about recurrent networks: an echo train (state =
the magnetisation of a voxel, step = one pulse and its relaxation) and a
solver (state = x, r, p, step = one iteration) are both a step applied again
and again to a state. As one construct, fusing the optimizer is merging the
end of one step with the start of the next, and fusing the model is merging
a per-voxel recurrence into a neighbouring pass.

First reading, to be settled with the solver and models threads: the two
differ in the one property the rules read. The train's state is per voxel
(`in sequence` along the train, `each` along space), so the whole recurrence
fits inside one load or store functor. A solver's state is the whole image
and its step contains passes that mix axes, so only the step's ends can join
a pass. One description of the step (state, body, how many times) is worth
having for both, since unrolled networks and autograd through iterations
need it too; the fusion rules stay two, chosen by the labels of the state.

### Priors, and physics that is not local (Matteo, 2026-12-23)

"but don't we want to fuse priors as well? and these could be non local,
right? also some physical effects (eg susceptibility, off resonance) have
nonlocal effects". The fusion goal is therefore models, solver steps and
priors. By what the labels say along space:

| Prior or effect | Labels | How it fuses |
| --- | --- | --- |
| pointwise proximal step (soft threshold, projections, joint threshold across coefficients) | each | joins the solver update in the last store; first in the order |
| TV, wavelets, small convolutions | neighbours (reach r) | pieces with an overlap of r; inside a piece, part of the pass |
| locally low rank | blocks | block by block: the block's small matrix is formed, thresholded and applied in the piece |
| global low rank | mixes, but through a small matrix | the Gram matrix accumulated in one pass (a sum, like a dot product), the small factor applied in the next load |
| non-local means, attention | connections chosen by the data | fuse only at their edges; one more label, added when a rule needs it |
| susceptibility (dipole convolution) | transform, multiply, transform back | the same shape as the Toeplitz normal: the present rules take it |
| off-resonance, T2* along the readout | segments | the shared coil loop (`mr.Segmented`), as today |

Checked: the line rules read `FFT.H @ Diagonal(dipole) @ FFT` on a 3-D grid
as a transform and its adjoint around a middle, so nothing in them is tied to
an MRI encoding. It still runs as 3 kernels today, because the catalog holds
that product only with a complex kernel (`mr.Convolve`), not with real
weights: one more case for the catalog of passes. No susceptibility
operator is asked for now.

### Memory decides for a subspace in 3-D (Matteo, 2026-12-23)

"double grid means we store volumes 8 times larger ... using cosets was the
only way to make subspace toeplitz feasible in 3D". Hard requirement: the
memory-tight sets, their function streamed from page-locked host memory a
set at a time (`_SetWalk`), stay available and are what runs when the shared
schedule does not fit the budget with its headroom.

What the shared schedule holds, as the code stands (n^3 image of I bytes,
rank K, K(K+1)/2 = E entries in the packed function):

| | function on the device | intermediates for one coil |
| --- | --- | --- |
| sets, streamed | 2 sets of E n^3 values (two slots) | K images |
| shared schedule on a card | all of it: 8 E n^3 values | K (2 I + 4 I): the volumes after the passes along z and y |
| shared schedule on the host | all of it | K 2 I, and a plane for each thread |

At 256^3 and rank 4 the function is 5.0 GiB as float32 (2.5 GiB as
bfloat16) and the card's intermediates 3 GiB: it cannot run on an 8 GB card,
and does not: on a card the generated kernels are opt-in, and the default is
the pair kernels where they fit half the budget, else the sets, streamed.
On the host the shared schedule is the default only without a basis.

A schedule in between, as a rule (not written yet): the zero-filled
transform along the outermost axis split by parity, which is two transforms
at the image's length, of the image and of the image under a ramp; the inner
axes keep their shared passes. One split halves the function and the
intermediates held at once, two splits quarter them, three are the sets.
The number of splits is then the cost model's choice of memory against
passes, and the function of the part not in use can be streamed as the sets
are.

## Memory first (Matteo, 2026-12-23)

"My point is that compiler must be able to optimize these things ... 0.2GB is
super comfortable pretty much everywhere whereas a few gigs is not
guaranteed", and: "the handmade bartorch version was exactly driven by these
principles". The generated kernels were developed against time alone. That
was wrong, and this section replaces "fallback" above: the small footprint is
the starting point, and memory is spent only where it is free and buys time.

### What bartorch does, and what each choice saves

Read again in `src/csrc/substitute/nufft_finufft.c`, `ops/paired.cu`,
`ops/paired_rank.cu`, `ops/octet.cu` (bartorch f1f90a5). n^3 image, rank K,
E = K(K+1)/2.

| Choice in bartorch | Where | What it saves |
| --- | --- | --- |
| eight sets at the image's size in place of the doubled grid | `coset_shift`, `coset_normal` | intermediates of 1 image a coefficient in place of 8 |
| upper triangle of the function only | `upper_triag`, `md_tenmul_upper_triag2` | E entries in place of K^2 (10 for 16 at rank 4) |
| real function for a real basis | `conf.real`, `psf_size` | half |
| bfloat16 where sets are paired | `to_bf16`, converted in place and the copy shrunk | half again, on the host too |
| the function stays in page-locked host memory; a unit at a time crosses into a slot | `psf_host`, `open_slots`, `issue_coset`, `fetch_coset` | on the card 1/8 (sets) or 1/4 (pairs) of the function, in two slots so the next crosses while this one is convolved |
| only the places the samples reach | `compress_psf`, `spread_mask` | 14 to 87 % of the function for spokes |
| the unit is a pair of sets that differ along x | `paired.cu`: z and y at length n shared, x for each set | 20 passes for 48 with intermediates still at the image's size: speed without leaving the small footprint |
| coil slab at a time, maps made per slab | `fetch_slab`, `sense.c` | the maps of the slab in use only |
| one transform to an execute on a card | `fi_side.ntrans` | cuFINUFFT's working set flat |
| all eight on the card (octet) | `exact_octet`, only for one coefficient, a real function kept whole | nothing: the one place it spends memory, where the function is small |

So bartorch's subspace schedule already is the "parity split": two axes by
parity (four units), the third shared inside the kernel, the function in
bfloat16 streamed a unit at a time. At 256^3 and rank 4 it holds about 2.3
GiB on the card for a coil (two slots of 10 x 2 x 256^3 bfloat16 values, 640
MiB each, and two complex volumes a coefficient, 1 GiB: `_cost.streamed`);
every set at once holds 5 GiB of function and 3 GiB of volumes.

### Where mrlang stands against that

| | mrlang today |
| --- | --- |
| sets, triangle, real, bfloat16 (`low_memory`), reach, coil kernels | ported |
| function streamed a set at a time, two slots (`_SetWalk`) | ported, with the plain set kernels (cuFFT between passes) |
| pair kernels | were ported, and left again on 2026-12-25 for generated line kernels in units (`rules-in-mlir.md`, "Pairs and octet") |
| generated line kernels | every set at once or in units, chosen by the predicted time and memory |

### What follows

1. Acceptance rule, in code (`_cost.accepted`, `_cost.shared`,
   `_cost.streamed`; tests at rank 4 for 192^3 and 256^3 and under a budget
   set by hand): a generated schedule is a default only where it holds no
   more than bartorch's schedule for the same problem, or the extra is free
   within the budget. The CPU default now asks it.
2. Pair kernels streamed as in bartorch: units of two sets in bfloat16
   through `_SetWalk`'s slots.
3. The generated low-memory schedule: `mri-emit-lines` for a unit (ramps
   along the split axes in load and store, zero-fill along the shared ones),
   so the fused passes exist at every number of splits, 0 to 3, with the
   function of the unit streamed. Any rank and size, where the pair kernels
   have ranks 1 and 4 and three cubic sizes.
4. The cost model chooses the number of splits: smallest footprint first,
   more only where it fits the budget and the estimate says it pays.
5. Every benchmark prints the memory of the whole card beside the time
   (`bench_lines.py` does from now on).

### The target, measurable (Matteo, 2026-12-23)

"The goal is ultralow memory footprint and ultrahigh Speed, virtually equal
to the 'infinite Memory' case - that's where advanced device memory
management is crucial, and our compiler must automatize this for each case
without the user needing to do so."

Measured as a ratio: every case runs once with its function resident and
once with a unit at a time on the device (`bench_lines.py`: `sets~` over
`sets`, `pairs~` over `pairs`), and the report gives the time ratio with the
memory of the whole card for both. The target is 1.

What makes 1 reachable is that a unit's crossing hides behind the work on
the unit before it: two slots, the next unit on a second stream, all coils
applied to a unit once it is there (`Walk`, runtime/python/walk.h, bartorch's
`fetch_coset`).
The cost model has the term (`_schedules.crossed`): a
unit's bytes over the host-to-card bandwidth against the compute time of a
unit; the smallest unit whose crossing is hidden is taken. Both divide by
the number of units alike, so what decides is the function's size against
the whole application: 566 MiB of bfloat16 function (192^3, rank 4) crosses
in about 95 ms at 6 GB/s, hidden behind 8 coils at 60 ms each, not behind
one coil. Two slots cost memory too, so each schedule is listed with one slot
and with two (`Schedule.slots`): A40, 256^3, 6 coils, rank 4, 34 steps, 6 GB
free: 18.96 s and 5366 MiB with pairs in one slot, where the choice without it
took 39.4 s (bartorch 20.1 s, 6131 MiB). Where the crossing is not hidden the
remedies are a smaller function (the
places the samples reach, bfloat16) or keeping the units resident when the
budget has room; the benchmark's probe replaces the 6 GB/s by a measurement.

### Known methods the memory rules follow

Matteo: "We have decades of compilers, hpc and mri literature at disposal".
Each rule names the method it follows; a new one is invented only where none
fits. Cited from memory of the literature, to be checked against the papers
before any of it is quoted outside this file.

| Rule here | Known method |
| --- | --- |
| algorithm (the product) apart from its schedule (passes, units, slabs), the schedule searched with a cost model | Halide (Ragan-Kelley et al., PLDI 2013); TVM's schedules |
| transforms composed from small rules and chosen by measurement on the machine | FFTW's planner (Frigo and Johnson, 2005); SPIRAL (Pueschel et al., 2005) |
| the least traffic a schedule can have for a memory of a given size; passes that keep a line's work inside fast memory | red-blue pebble game, I/O bounds for the FFT (Hong and Kung, 1981); cache-oblivious algorithms (Frigo et al., 1999) |
| which unit to drop from the device when the order of use is known | farthest next use (Belady, 1966): the walk back and forth through the slots is this, for two slots |
| a unit crossing while another is used; two slots | double buffering, software pipelining of I/O against compute |
| planes and panels sized to a cache | loop tiling / blocking (Wolf and Lam, 1991); Anderson, Tamir et al. for MRI (arXiv 1809.04195) |
| per-axis labels deciding what may be cut and fused | Liberman and Poser (2019); the polyhedral model's dependence analysis for the general case |
| gradients through iterations with bounded memory (later) | checkpointing, revolve (Griewank and Walther, 2000); implicit differentiation for solvers |
| function small enough to stream: sets, triangle, real, bfloat16, reach | BART's low-memory Toeplitz (nufft.c), bartorch (nufft_finufft.c) |

### The generated unit schedule (written 2026-12-23)

`NUFFT._units` (`toeplitz="lines"` with `_splits` 1, 2 or 3; 0 is every set
at once): the leading axes are split by parity, each parity a transform at
the image's length of the image under a ramp, the other axes zero-filled and
shared inside the unit. Two splits are bartorch's pair of sets (paired.cu),
written as a product, so the rules place the ramps in the first load and the
last store and the same line kernels serve any size and rank. The function
is kept in host memory in `2**splits` units and crosses through two slots
(`_Crossing`). One form of kernel for all the units of a split (a ramp of
ones for the even frequencies). Agrees with the sets to 2e-7 for every
split, with and without a basis.

Cloud CPU, 4 threads, 4 coils (memory on a CPU is the same for all; the
point of the units is the card, measured in the next slot):

| | sets | 1 unit | 2 units | 4 units | 8 units |
| --- | --- | --- | --- | --- | --- |
| rank 1, 96^3 | 92 ms | 55 | 72 | 134 | 289 |
| rank 4, 64^3 | 267 ms | 101 | 128 | 236 | 341 |

The host passes are written for the zero-filled case; with four and eight
units they repeat the pass along the outer axis for every unit, which the
card's kernels do not need to (bartorch shares it within a pair). To do
next: the cost model's choice of the number of units from memory and the
transfer term, and the same schedule as the default where the acceptance
rule allows.

### Interleaved parts of one axis: tried, left out (2026-12-25)

Four units by the parity of two axes transform along the first axis twice as often as
they need to. The frequencies of the first axis alone can be dealt out to K units
instead: unit r takes k = K q + r of the 2 n frequencies. Then

    X[K q + r] = sum_j (x[j] exp(-2 pi i j r / 2n)) exp(-2 pi i j q / (2n / K)),

a transform of 2n/K places of the image under a ramp, which wraps around where that is
shorter than the image: the first step of a transform decimated in frequency. It was
built (`mri.pad {corner, wrap}`, line kernels that add up as they load; commits 3703273
and d02bb86) and gave the same numbers. On an A40, 256^3, rank 4, 8 coils, all with
cuFFTDx, a normal alone:

| units | slots | ms | held, MiB |
|---|---|---|---|
| all on the card | | 281 | 3749 |
| two by parity | 2 | 317 | 3777 |
| two by parity | 1 | 372 | 2497 |
| four interleaved | 2 | 417 | 2497 |
| pairs | 2 | 474 | 2341 |
| four interleaved | 1 | 497 | 1857 |
| pairs | 1 | 521 | 1701 |
| eight interleaved, our own transform | 1 | 807 | 1537 |

At equal memory two units by parity are faster, and against the pairs one slot is 5 %
faster for 156 MiB more. That does not pay for seven more kernel forms, so what stayed
is cuFFTDx for the two units by parity (558 to 372 ms).

The function made a unit at a time differs by 1.6e-3 from the one made on the doubled
grid, with every number of units: its NUFFT has another grid along the split axis, and
the tolerance is about that.

### RTX 4060, 2026-12-23: our transform against cuFFTDx

Same generated kernel, 4 coils, rank 1, idle card (commit 2a8bbcd):

| | our transform | cuFFTDx inside | octet (handmade) | ours without transform |
| --- | --- | --- | --- | --- |
| 64^3 | 1.84 ms | 1.40 | 0.97 | 1.82 |
| 128^3 | 24.5 | 12.3 | 11.6 | 19.6 |
| 192^3 | 89.2 | 53.6 | 63.1 | 54.1 |

With cuFFTDx inside, the generated kernel equals the octet at 128^3 and
beats it at 192^3. The cuFFTDx build is also faster than ours with no
transform at all at 64^3 and 128^3, so the difference is not the butterflies
alone: that build has block sizes fixed at compile time and keeps the lines
of the pass along x in registers, where ours stages them through shared
memory. The pass along x is half of our time (12 of 24 ms at 128^3, 45 of
89 at 192^3). Streaming the sets from host memory costs 0.99 to 1.04 in
time at every size; host to card moved 11.7 GiB/s.

Host middle (GCC's report, `-fopt-info-vec-missed`): the product with the
function was a call per frequency through `place()`, which GCC would not
vectorize. Now a row is one run in the function, or two where the transform
is centred (`middle_run`): 4 coils 96^3 39 ms (43), 8 coils 160^3 452 (459).
The time left is the library transform and the copies around it.

### GCC against clang for our C++ on Linux (2026-12-23)

The hand-written modules and the generated host line kernels were already
built with GCC on Linux (GCC 13 in the manylinux_2_28 image for the wheels,
so glibc 2.28 and later load them; GCC 12 in the development container);
the kernels lowered from MLIR are LLVM's, and Windows and macOS use clang.
Same generated sources, cloud CPU, 4 threads, 3-D Toeplitz normal:

| | GCC 12 | clang 18 |
| --- | --- | --- |
| 4 coils, 96^3, rank 1 | 40 ms | 46 |
| 8 coils, 160^3, rank 1 | 453 ms | 547 |
| 4 coils, 64^3, rank 4 | 100 ms | 137 |

GCC stays on Linux. The 15 to 35 % clang loses is in the loops around the
library transform (load, middle, store), so it is worth a look on Windows
and macOS, where clang is what we have: the next vectorization report to
read is clang's (`-Rpass-missed=loop-vectorize`) on the same file.

### Contiguity of the pass along x on the card (written 2026-12-23)

Check asked for: do the threads of a warp load and store neighbours? In
the passes along z and y they do (a line a thread column, neighbours across
lines). In the pass along x they did not for the largest read of all, the
function: the middle visited the tile in the transform's order and read the
function at `order(e)`, bit-reversed, so a warp touched 32 scattered
elements of a row. cuFFTDx leaves natural order, which is one reason its
build was faster even than ours with no transform. Now the middle (and the
loads and stores of a lone transform) run through global memory in memory
order and through the tile, in shared memory, at `spot()`, the inverse
permutation (`transform.h`). Same results on the host emulation (121
cases). Card timing owed.

### The function made a set at a time (2026-12-23)

RTX, rank 4, 192^3, one variant a process: sets and pairs, streamed, both
rose 5.7 GiB while the operator was MADE, far above what applying it holds.
Cause: the function was gridded on the doubled grid (384^3 at upsampling 2:
a 3.6 GiB fine grid in cuFINUFFT, plus the doubled grid and its transform)
and then cut into sets. Now each set is its own transform at the image's
size, as in BART and bartorch (`psf_decomposed`, src/csrc/substitute/psf.c):
the lags m and m - n fold onto one, a cosine on the samples' weights, and
the set's shift is a linear phase on the output (`set_function` in
`_nufft.py`; even lengths, others keep the doubled grid). Same operator to
1e-6. The fine grid is an eighth, and no doubled grid exists. Still made on
the doubled or zero-filled grid: the octet's and the generated kernels'
function (next: a unit at a time, the same way).

### Making the function: memory against time (2026-12-23)

Matteo: making the Toeplitz function takes long at its tighter tolerance.
Measured on the cloud CPU (96^3, rank 4, 16 frames, 0.7 samples a voxel):
5.3 s on the doubled grid, 5.1 s a set at a time; ten entries, 0.5 s each.
One transform at the image's size is 44 ms, of which 36 are FINUFFT's
transform of its fine grid and 8 the gridding; a tolerance of 1e-4 saves a
quarter; upsampling 1.25 makes the transform 10 ms and the gridding 58.

The build is now one dial (`_folds`): each folded axis halves the plan's
fine grid and doubles the griddings; the transforms' total work does not
change. As few folds as keep the fine grid within a quarter of the budget,
then as many more as the sample density makes free. To make it faster, in
order of expected gain: (1) entries in one batch per set where memory
allows (10 at once: 44 to 36 ms each on the CPU; the card unknown); (2) the
gridding alone from FINUFFT and our own transform of the fine grid (the
CPU's library transform is several times faster than the one inside); (3)
upsampling 1.25 below 0.3 samples a voxel; (4) for few frames, a gridding
per frame instead of per entry. Card timings of the build are in the
benchmark now ("made in").

### Audit of bartorch's lessons, preparation (2026-12-23)

From the audit thread (full list: project memory, mrlang-bartorch-lessons).
Done: the function is made at the operator's own tolerance and upsampling,
as bartorch's `psf_conf` (psf.c); the octet's stays tight. Cloud CPU, 96^3,
rank 4: 5.5 s to 2.4 s, a fine grid four times smaller; CG against an
all-tight solve is as far with either function, because A^H y is made at
the operator's tolerance (test
`test_function_at_the_operators_tolerance_leaves_the_reconstruction`). The
tests keep a tight function (conftest) since they compare schedules to
1e-6. Open from the same list: bfloat16 converted on the card before the
copy to the host; cuFINUFFT's plans freed at the first normal and the cache
emptied when the function is made; the pairs with one slot, the wait just
before the pass along x, the compression to the reached places, coil maps
from the host one coil at a time; two plain transforms as a candidate;
estimates with a basis; kernels for architectures 75 and 80.
