# Transforms the compiler can fuse through

Why this exists: bartorch's hand-fused Toeplitz kernels (octet.cu, paired.cu)
run 2.6 to 3.8 times faster on an RTX 4060 than what the compiler generated
for the same operator (docs/design/normal-operator-coverage.md).  The gap is
not code quality.  It has two causes, and both are things the compiler did
not know:

1. **A transform was a call.**  `mri.fft` lowers to one call into cuFFT.
   Multiplications before and after are fused with each other but each is its
   own pass over the volume, and nothing crosses the transform.  cuFFTDx
   instead compiles the transform of a line into the kernel that loads and
   stores it, so the load can multiply by a coil map and zero-fill, the store
   can crop, conjugate-multiply and accumulate, and a forward and an inverse
   transform along the same axis can sit in one kernel with a multiplication
   between them.
2. **The sets were separate.**  The Toeplitz normal was a sum of 2^d products,
   each transformed there and back.  Written as one convolution on a
   zero-filled grid it is separable, and the passes along all but one axis
   are shared: about 20 passes over a volume instead of 48.

## What the compiler learns

**A line transform.**  A new elementary operator, `mri.line`: an unnormalised
discrete Fourier transform along one axis, reading the first `n_in` entries
of each line (the rest are zero), transforming at length `P`, and writing the
first `n_out`.  Zero-filling and cropping at the end of an axis are therefore
part of it, not passes of their own.

**Decomposition.**  `mri.fft` over several axes, with a zero-fill before or a
crop after, is rewritten as a product of line transforms, one per axis.

**Fusion through a line.**  In a product, every factor that acts on one entry
at a time (`multiply`, `mix`, a real part, a scale) is absorbed by a
neighbouring line transform:

- to its right, into the load (`Coils` then a line: the map is multiplied as
  the line is read);
- to its left, into the store (a line then `Coils.H`: conjugate multiply and
  add into the result);
- between `line(axis).H` and `line(axis)` along the same axis, into the
  middle of one kernel: transform, multiply, transform back.

**The Toeplitz rule.**  `NUFFT.N` is emitted as the convolution with the point
spread function on the grid zero-filled to `P >= 2 n - 1` per axis, which the
rules above turn into: z in (with the coil map), y in, x there-multiply-back,
y out, z out (with the conjugate map, accumulated).  That is the octet
kernels' schedule, derived instead of written, and it holds for any lead
axes, a subspace matrix (`mix`) in the middle, a stack (fewer axes), bfloat16
functions and Cartesian normals.

## How it is lowered

On an NVIDIA card a line kernel is CUDA C++: the compiler emits, per fused
kernel, a load, a middle and a store functor from the absorbed factors, and
calls the passes of `runtime/cuda/lines/lines.cuh` with them (the tile and
shared-memory staging of bartorch's `strided` and `along_x` in
`src/csrc/ops/octet.cu`, and the exchange between coefficients of
`paired_rank.cu`, generalised over those functors).  Built ahead of time by
nvcc (`tools/build_lines.py`).

The transform of a line is mrlang's own (`runtime/cuda/lines/transform.h`):
lengths 2^k and 3 2^k up to 768, read at run time.  It never reorders: the
forward transform is decimation in frequency and leaves the frequencies in
a fixed permuted order, the inverse is decimation in time and takes that
order back, and the middle reads its function at the permuted place.  A
first version used cuFFTDx, as bartorch does; that needs every kernel
compiled per length (59 MiB for twenty kernels at five lengths, against
1.3 MiB now for every length), exists for NVIDIA cards only, and carries
NVIDIA's clause on medical use.  Its speed against cuFFTDx is not yet
measured: that needs the card.

Each pass is written once as the work of one block.  A card's kernel calls
it from every thread; on the host the same body runs block after block as a
single thread, so the generated kernels are compiled with the host's
compiler and checked against the plain lowering in the tests, without a
card.

On a CPU the schedule does not pay: measured with 4 coils of 96^3 on 4
threads, the sets take 129 ms, the zero-filled form 138 ms and its per-axis
split 187 ms (313 ms in PyTorch against 126 ms for the sets).  The passes
there are bound by memory traffic on a grid eight times the image, where
each set stays at the image's size.  The CPU keeps the sets.

## State

Written by the compiler today (`mri-emit-lines`, `tools/build_lines.py`):
the zero-filled convolution in 2-D and 3-D, with and without coil maps, with
a float or bfloat16 function, or with the packed matrix of a subspace basis
(real, bfloat16 or complex) for any number of coefficients up to 16.  Not
yet: further leading axes and stacks, centred transforms (Cartesian
normals), the scratch volumes inside the planner's budget, and any run on a
card.

## Measure of success

Generated kernels match the octet and pair kernels on the RTX 4060 within
noise for the cases those cover, and cover the cases they do not (other
sizes, any number of coefficients, stacks, Cartesian
SENSE normals).  When they do, the hand-fused copies are removed (done on 2026-12-25,
after the A40's timings: rules-in-mlir.md, "Pairs and octet").

## Cartesian normals (no zero-fill, centred transform)

The pass also takes `left* fft^H middle fft right*` with no pad, at the
image's own size, and with a centred transform: the Cartesian SENSE normal
and its subspace form.  Between a centred transform and its adjoint the two
modulations cancel for even lengths, so the kernel runs the uncentred
transform and reads the middle's function half a period on
(`place()` in `runtime/cuda/lines/lines.cuh`).  Sizes come from the input's
memref (and the coil count from the maps) since there are no pad operands.
`tools/build_lines.py` now runs the pass over every catalog form with a
transform and keeps what it takes (46 kernels, 1.9 MiB); a kernel returns 1
(plain kernel runs) for lengths other than 2^k or 3*2^k, broadcast weights
along transformed axes, or more than 16 coefficients.  Checked on the host
(28 cases against the plain lowering); not yet run on a card.

## Items (frames, contrasts) and what the pass covers now

One more axis may stand in front of the image's: the host loop walks it and
a weight that has the axis is read per item (a mask per frame), one that
does not serves them all (coil maps).

| Product | Zero-filled (Toeplitz) | Own size (Cartesian) |
| --- | --- | --- |
| one image, multiplications in the middle | yes | yes |
| coils around it | yes | yes |
| packed matrix in the middle (subspace) | yes | yes |
| items in front (frames, contrasts) | yes | yes |
| matrix per item | no: `mri.mix` has no such weights; items go through `_Block` | same |
| transform along inner axes (stacks) | no | no |
| lengths other than 2^k, 3*2^k, or above 768 | plain kernel | plain kernel |

Selection: a `{corner}` form (asked for with `toeplitz="lines"`) always takes
its line kernel; the others where it is the faster one by the cost model
(`_choices.kernel_of`, see compiler-roadmap.md), or as
`MRLANG_LINES=1` (every one) or `0` (none) says.  The scratch volumes (two, of the largest size run) are
kept between calls and handed back by the planner before it calls memory
short (`_runtime.release_scratch`); `counters("cuda")["line_bytes"]` shows
them.

## Frequency sets (the default non-Cartesian normal)

A set's linear phase is a ramp along each axis: a weight that varies along
one transformed axis only (`tensor<?x1x1xcomplex<f32>>`).  The pass takes
such weights (`Pointwise::along`): the first and last pass read them at the
coordinate along their axis, so a set with its coil maps, ramps, function
(or packed matrix) is one line kernel.  With these the library holds 107
kernels (4.1 MiB).  On a card they are what would replace the set kernels
too; with a basis in 3-D they do by default, otherwise with `MRLANG_LINES=1`.

## One transformed axis, and a matrix kept at places

A transform along the last axis alone (1-D Cartesian normals and zero-filled
forms) is taken too: the line is loaded and stored by a pass without a
transform (`pass_each`), and the innermost pass is the only transform. A
packed matrix with a table of places (`mri.mix %w at %places`) is read
through the table in the innermost pass and is zero where the table is
negative. The library holds 162 kernels in 5.6 MiB; the host tests cover 68
cases. Not taken yet, by number of catalog forms: transforms that are not
over the last axes (stacks, 28), a matrix that is not packed (14), a matrix
per item.

## A matrix kept as a run of every line

Radial and spiral samples leave the corners of k-space empty, and the function of
A^H A is small there.  bartorch leaves those places out (`compress_psf`,
src/csrc/substitute/nufft_finufft.c) through a table with a number for every
voxel.  On its frequency sets that is a small part of the function; on the
zero-filled grid of a 256^3 image it is 512 MiB.  A line through a ball or a
cylinder meets it in one run, so here the table has two numbers a line, where the
run lies in what is kept, and its start and length: 2 MiB (`runs` on `mri.mix`).

The innermost pass asks for its line's run once (`Row` in EmitLines.cpp,
`mixed_row` in lines.cuh); a line with nothing (18 % of them) is not
transformed at all.  The form exists for 3-D zero-filled volumes with a real
matrix in bfloat16, whole and in two or four units; kernels of other forms are
what they were, byte for byte.

It is for the user to ask for (`NUFFT(compress=True)`, `mr.Sense(compress=True)`),
since it changes A^H A.  The plan says how much is kept and the norm of what is
not, which bounded the error on noise in every case tried.  Kept are the places
within four cells of the image's grid of a sample, 57 % at 256^3.  Fifteen steps of
conjugate gradients against those with the whole function, `|x - x0| / |x0|`:

| samples | one cell | two | four |
| --- | --- | --- | --- |
| radial, 64^3, rank 1 | 2.3e-4 | 2.4e-5 | 1.8e-5 |
| the same, weighted for their density | 3.0e-2 | 3.8e-3 | 1.7e-3 |
| radial, 64^3, rank 4, weighted | 5.6e-2 | 1.4e-3 | 6.3e-4 |
| spirals, 32^3, rank 4, weighted | 4.9e-2 | 5.2e-3 | 7.5e-4 |
| spirals, 32^3, few samples | 1.4e-2 | 1.3e-2 | 6.5e-3 |
| half a sphere, 32^3 | 0.2 | 1.0 | 3.6 |

**The last row is not to be used.**  Where samples leave part of k-space empty and
neither a prior nor `lam` settles the image there, A^H A has eigenvalues near
zero; what is left out makes some of them negative, and conjugate gradients
diverge.  mrlang warns when far less is kept than samples in all directions need.
With one coefficient the function is a tenth of rank 4's and is kept whole.

A40, 256^3, 6 coils, rank 4 (`bench_tolerance.py only=kept`), whole and kept, with the
most the card held.  The image's error is against gridding at a tolerance of 1e-6:

| | normal, ms | MiB | solve, s | MiB | image's error |
| --- | --- | --- | --- | --- | --- |
| 0.6 M samples, 20 steps | 208.5, 193.8 | 8491, 6765 | 4.40, 4.10 | 10806, 9592 | 1.8e-3, 1.8e-3 |
| the same with 8 GB | 388.7, 334.6 | 5547, 5245 | 8.62, 8.21 | 7211, 6536 | 3.6e-3, 3.6e-3 |
| Deli-CS, 5.0 M samples, 34 steps | 208.6, 194.8 | 8765, 7130 | 9.26, 8.67 | 12104, 10469 | 1.7e-3, 1.7e-3 |

So it is worth 7 % of the time and 20 % of the memory of a normal operator on the whole
card, 14 % and 5 % with 8 GB, and 5 to 7 % of a solve's time.  A radial training step
(`bench_whole.py enc=radial`) takes 24.9 s for 26.2 on the whole card and 1.2 GiB less.
With 8 GB it changes nothing (28.9 s): the plan takes gridding there, which holds no
function.

## A matrix per item

With the items between the coefficients and the grid (the normal of a mask
over items and frames with a basis) the packed matrix has an axis for the
items, and each item's coefficients go through the innermost pass with its
own matrix. 166 kernels, 5.8 MiB, 72 host cases.

Not taken: transforms that are not over the last axes. The innermost pass
reads its lines as neighbours in memory, so an axis after the transformed
ones needs either strides in that pass or the middle applied by a pass of
its own between strided transforms. Nothing uses such a normal by default
today (the Cartesian normal over only the varying axes is off, a stack uses
the plane's function), so it waits for a measurement that asks for it.

## Lengths

The transform takes any even length `m 2^k` whose odd part `m` is a factor up
to 31 or a product of two (up to 25 in one stage): 270, 310, 432, 496 and 1488
are among them. An odd stage takes values `t` and `m - t` as their sum and
difference and gives frequencies `r` and `m - r` out of the same two real sums
(FFTW's `dft/generic.c`): about `m` multiply-adds a value, a quarter of the
plain matrix. The frequencies come out as `m q + r` with `q` bit-reversed.
Factors 3 and 5 are compiled for themselves; more would make every kernel
larger. For a zero-filled length that is free to choose, `_runtime.line_length`
prefers 2^k or 3 2^k when one lies within an eighth above what is needed.

A40, nanoseconds a point of a 2-D subspace normal, plain matrix to pairs: 336
0.815 to 0.503, 400 0.823 to 0.575, 288 0.538 to 0.467, 512 0.276 to 0.286.
Milliseconds of whole normals: wave 32 x 432 x 496, 32 coils, 372 to 261
(2452 MiB both; cuFFT 639, 2556 MiB); subspace 320 x 240 x 240, 32 coils, rank
4, 988 to 741 (7354 MiB both; cuFFT 1006, 8488 MiB).

## The transform inside, second version (23 December 2026)

Compared with `octet.cu`, the generated kernel runs the same five passes
over the same volumes (z in with the map, y in, x there-multiply-back, y
out, z out with the conjugate map), so what remains between them is the
transform of a tile. cuFFTDx keeps a thread's values in registers through
several stages; the first version here went through shared memory at every
stage, with a synchronisation after each and two divisions per value. Now:

- the last three or four radix-2 steps run on runs of 8 or 16 neighbours in
  one thread's registers (`local<S>`), read once and written once, and the
  steps before them two at a time through shared memory (`shared4`): a line
  of 384 takes 3 synchronised passes where it took 5, of 512 also 3;
- a zero-filled line is loaded only as far as it is filled and the first
  stage does not read the rest; a line that is cropped afterwards is not
  written beyond the crop by the last stage;
- no division where the tile is a power of two, and none by the length in
  the innermost pass;
- one copy of the transform per unit (`MRLANG_ONCE`), so the library is
  8.3 MiB for 176 kernels.

`tests/test_frontend.py::test_line_transform_against_numpy` checks it at
every length class up to 768, with lines filled and wanted in part.

What a card may want different is set at run time (`_runtime.tune_lines`):
threads to a block, lines to a block along outer axes and along the
innermost one, and `bare`, the passes without their transforms, to time
loads and stores alone. `tests/bench_lines.py` is the one script for the
card: correctness, then sets, lines and bare at 64^3 to 192^3
with peak memory, and with `--sweep` the block shapes. Where nothing is set,
the blocks are found on the card itself (`fitting-the-processor.md`).

For the comparison of the two transforms under one schedule there is a
second build of the same generated kernels with cuFFTDx inside
(`tools/build_lines.py --dx P --symbols ...`, the staging of the first
version of `lines.cuh`): one length per library, final code for one
architecture, 9 MiB for two kernels. `bench/lines_dx` holds the two the
script uses on the RTX 4060 (lengths 256 and 384, the coil and no-coil
Toeplitz kernels, sm_89); they are outside the package, are not shipped,
and go once the measurement is in. `MRLANG_LINES_LIBRARY` points the
runtime at such a build. `bare` separates the schedule's loads and stores
from either transform.

## Odd lengths inside the library transform

For a centred transform followed by its adjoint, centring is a cyclic shift
of the middle frequency function, also at odd lengths (`rolled` in
`runtime/cuda/lines/callbacks.cuh`). The planner can therefore select the
callback kernel without materializing the two phase arrays. The existing
cost comparison with the plain kernel still applies; the generated callback
limit of 16 coefficients is unchanged. The host tests exercise the same
load, middle and store at odd lengths.

Two things kept the planner from the faster way at 255^3 (8 coils, A40) in a budget of
512 MiB: CG took 359 ms with the plain kernels and 479 with callbacks, and the process
held the same, 961 and 964 MiB. The plain kernel for eight coils at once does not fit, and
the planner never asked about one coil at a time, which is how it runs it
(`_choices.calls`). And 255 is odd with a prime above 13: a callback at an end of such a
transform costs cuFFT about two more trips through memory (`callbacks` in
`runtime/common/counts.h`). Even lengths with such a prime gain by callbacks (40 x 262 x 262
7.9 to 5.7 ms), and so do odd ones without. Why cuFFT does so is not known.

## A transform on its own

First of the rules of `docs/design/compiler-roadmap.md`: `post* fft pre*`
and its adjoint (`Sampling @ FFT @ Coils`, `Coils.H @ FFT.H @ Sampling.H`)
are written as one pass along each axis (`emitSingle` in `EmitLines.cpp`).
The factors before the transform are in what the first pass loads, those
after it in what the last pass stores, with the scale; each coil in turn on
the way in, summed on the way out. A transform alone must leave its
frequencies in the natural order: a pass along an outer axis writes each
line where it belongs (`Geom::scatter`, free, since a tile's lines lie side
by side along the innermost axis), the pass along the innermost axis
(`row_block`) writes within its line, and the adjoint reads the same way
(`gather`). A centred transform is a sign by the parity of the place on
either side of each axis's pass, applied where the tile is loaded and
stored. 36 catalog forms, 16 host cases in 1-D, 2-D and 3-D, centred and
not, at lengths with odd factors too. Opt-in on a card (`MRLANG_LINES=1`):
slower than cuFFT there with one image; not yet taken: an axis of
items, a matrix (`Mix`), a zero-fill or crop beside the transform.

## Rules in place of a matched shape

The pass no longer looks for one product. It takes the factors one at a
time in the order they are applied, and each is absorbed by a rule (`Plan`
in `EmitLines.cpp`) or the product is left to the plain kernels:

- a multiplication before any transform joins what the first pass loads;
  after the last transform, what the last pass stores; after a forward
  transform it waits, and becomes the middle of one kernel if the transform
  back follows, or part of the store if nothing does;
- a zero-fill joins the forward transform that follows it, a crop the
  transform back before it;
- a transform over several axes is a line transform along each, and one
  followed by its own adjoint shares the pass along the innermost axis;
- a packed matrix after a forward transform waits as multiplications do.

The Toeplitz form, the Cartesian normal and the transform on its own are
three outcomes of these rules, not three matchers; the same 212 kernels
come out and the host cases are unchanged. A 1-D normal without a matrix
is now one block (`whole_block`) where it was three launches.

## Several transforms in a row, zero-fill and crop about the centre

Two more rules, and the emitter for a transform alone became one for a
chain of stages (`emitChain`):

- a transform along other axes, in the same direction, after one that
  stands alone is a stage of its own, and what waited is stored by the
  stage before it;
- a centred zero-fill before the first transform is part of what the
  first pass loads (a place off the image reads zero), a centred crop
  after the last is part of what the last pass stores, and the
  multiplications after the crop (coil maps, summed) follow it there.

With them wave encoding is taken, forward and adjoint, as written by
`mr.Wave` (`Sampling . FFT(phase encodes) . Diagonal(psf) . FFT(readout)
. Resize . Coils`): the readout's pass loads map times image through the
zero-fill and stores times the wave's phase; the passes along the phase
encodes follow, the last storing through the mask. bartorch has a kernel
of its own for this chain (`_WaveNative`); here it is three rules. So are
transforms along some axes of a volume only (the first axis of the block
may be looped over on the host as coils are). 62 more catalog forms are
taken, 274 kernels in all, 12.5 MiB; none has run on a card.

What the rules do not yet reach, in the order planned: the wave normal
operator as one schedule (readout there, phase, encodes there, mask,
and back: the passes of two chains with the innermost pair fused), an
axis of items or a matrix beside a transform on its own, a corner
zero-fill beside a transform on its own.

## A volume's second axis without a pass of its own

A 3-D transform is one pass an axis: three trips through the card's memory, and five for a
normal product. The second axis, N = W S, can go with the two others. With y = r + S m and
the frequency j + W l,

    X[j + W l] = sum_r w_S^(r l) w_N^(r j) sum_m w_W^(m j) x[r + S m]

the inner sum needs W values of y, which a thread takes beside whole rows, and the outer one
S values, which it takes beside lines along the first axis. Each is a short transform in the
thread's registers. Between the trips, frequency j of part r lies in row j + W r, so that
every trip writes what it read and no memory is added.

| | trips | where | needs |
|---|---|---|---|
| gridding, `lines/grid.cuh` | 2 for 3 | the transform inside a gridded product | S of 8 to 10, W of 20 to 32 |
| volumes on their own grid, `lines/cube.cuh` | 3 for 5 | random points, frequency sets | S of 8 or 10, W of 16, 24 or 32 |
| wave encoding, `lines/chain.cuh` | 3 for 5 | its normal product | S of 8 to 16, W of 8, 16 or 24 |

A40, 8 coils, ms, and the same peak memory in every case:

| | before | now |
|---|---|---|
| random points, 128³ | 3.59 | 2.76 |
| random points, 192³ | 12.9 | 9.8 |
| random points, 240³ | 23.2 | 21.4 |
| random points, 256³ | 27.0 | 23.2 |
| the same, a step of CG, 192³ | 15.0 | 11.1 |
| radial, eight frequency sets, 192³ | 105.9 | 78.2 |
| gridded, 400 spokes, 192³ | 24.9 | 20.2 |
| gridded, 9216 spokes, 192³ | 40.6 | 37.9 |
| gridded, 712 spokes, 256³ | 55.3 | 52.3 |
| gridded, 16384 spokes, 256³ | 92.5 | 92.5 |
| wave, readout three times as long, 64 x 256² | 15.7 | 13.1 |
| the same, 128 x 192² | 18.2 | 14.7 |
| the same, 192³ | 28.6 | 24.8 |

Wave encoding has its phase between the readout and the two phase encodes, so the rows are
transformed first, then get the phase, and the cut axis comes last in the block. As the
readout is long, fewer rows fit and either phase encode may be the one that is cut. A volume
of 128 x 256² with a readout of 768 stays with five passes: neither cut fits a block.

The trip that turns back reads places of a row beside each other, eight where a block has
the room, else four: at a first axis of 128, eight take 4 % less for random points and 10 %
less for wave. It was long thought to be held up by its arithmetic; it was waiting for its
weights ("Waiting for the card's memory", at the end).

Where it does not apply: a grid twice the image's size (a block would need more shared memory
than there is from 384 on), a matrix across coefficients (as many lines more), and lengths
without the factors, 288 and 320 along all axes among them. By hand 288³ gained 5 %.

With few samples most of the fine grid stays empty. Which parts of a row samples touch is
found once for the coils that follow each other (`k_touch`), and the untouched ones are
neither cleared nor transformed. Finding it takes 1.4 to 2.1 ns a sample: with many samples
that was 12 to 23 % of the product, so it is done only up to one sample for 32 places.

## Samples off the grid as one kernel, and coil maps that are never written

The compiler writes the whole gridded product of a volume (`mri.grid`, `emitGridded`,
`src/mrlang/_gridded.py`): weights, maps, the correction for the gridding kernel, the zero
filling and the transform. Only the spreading and the reading off of the samples are called.
The transforms by hand that did this before are gone.

With a basis or a sum over time segments, maps may vary by
coefficient. The same generated pass takes a shared bank of shape
`(coils, 1, z, y, x)` or a bank of shape `(coils, coefficients, z, y, x)`.
Only in this gridded product is the singleton coefficient extent declared
dynamic. The compiler checks the leading extents before the first sample
call and uses the actual strides to select the bank. This includes BF16
pairs, whose strides count real components. A shared bank stays compact
and a normal product passes the same tensor once.

The [CPU checks](../../src/tests/test_gridded.py) use the existing 42
gridded forms for both layouts. They check admission without a device,
exercise generated forward, adjoint and normal products against direct
complex128 Fourier sums, and reject a bank reporting two coefficients
when three are required. The BF16 reference rounds the input maps before
the sum. This tests indexing and arithmetic separately from the choice
of storage precision. Device timings for the separate catalogue entries
in [#186](https://github.com/mcencini/mrlang/pull/186) do not measure
this shared form.

For #1010, first compare all twelve calls with direct complex128 sums
(relative L2 below 8e-4). Use a doubled fine grid at tolerance 1e-4 on
the small volume so the CUDA grid admission rule can take it. Then
reproduce #186 at its original 1.25, 1e-3 and five repeats on a quiet
A40, with the installed CUDA modules from one build.

```sh
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests MRLANG_JIT=0 MRLANG_WISDOM=0
python -m pytest -q bench/test_map_banks.py
small="--shape 10 12 14 --rank 3 --frames 4 --coils 2 --spokes 1 --upsampling 2 --tolerance 1e-4 --check --repeat 1"
python -m bench.map_banks --device cpu $small
# On the card
for layout in shared varying transposed; do
  for route in separate fused public; do
    python -m bench.map_banks $small --layout "$layout" --route "$route" || exit 1
  done
done
for n in 128 192; do
  python -m bench.map_banks --size "$n" --route separate > "separate-$n.json" || exit 1
  python -m bench.map_banks --size "$n" --route public > "public-$n.json" || exit 1
  python -m bench.map_banks --size "$n" --route fused --compare "separate-$n.json" > "fused-$n.json" || exit 1
done
```

The two forced routes suppress general off-grid passes for this process.
The separate route also stops fusion at the maps. Both reject an unexpected
plan. The public route reports the unmodified planner's choice. Compare
like runs in fresh processes. For every varying-bank call the best
synchronized time and additional card peak must both be no higher than
for the separate step. The device sampler can miss short peaks, so inspect
allocator peaks and medians too. To examine constrained operation, pass
`--free-mib 8192` to each command on a card with that much initially free.
Record failures or changed dispatch separately from the uncapped run.

The same sample boundary can be emitted independently of image transforms.
`--mri-emit-lines` accepts a fine grid to samples, its adjoint, or a
gather followed by a spread. The [boundary](../../runtime/cuda/lines/sample_pass.cuh)
takes packed complex64 grids, sample rows and optional basis rows. The
two sides can have different weights, ranks and frame lengths. The
composition holds one coil's samples in the caller's `between` storage.
Gather accumulates coefficients there. Spread clears each destination
grid on the supplied stream unless adding to an existing result. The
standalone form has no catalogue rows or public dispatch of its own.

A build of the NUFFT module with `MRLANG_SEPARABLE_POINTS=1` uses the
[native separable pass](../../runtime/cuda/sample_window.cuh) for the
callbacks and direct transforms. Each rank and kernel width instantiates
one periodic contraction and its transpose into a halo tile. The load
and accumulation operations stay with the caller. Sorting, per-block
fixed-point scaling, atomic additions, halo writeback and sample weights
retain their original implementation. The existing traversal remains
the default pending device validation.

CPU replay with a matching `build/compiler/mrlang-opt` and g++ uses
`python -m pytest -q src/tests/test_nufft_on_host.py::test_separable_sampling_pass src/tests/test_gridded.py::test_standalone_sample_pass`.
The first test compares against direct Fourier sums and the original
sampling kernels over one to three axes. The second uses dense periodic
interpolation matrices to check the generated boundary itself.

The volume-only map synthesis in these passes requires three spatial axes.
A 2-D encoding with coil kernels is left to the existing native transform
and coil-slab path, before any maps are copied or synthesized for this
volume kernel. Two-dimensional map synthesis within a gridded pass requires
a separate compiled implementation; the same encoding remains valid.

Maps that are kept as small k-space kernels (24³ samples a coil, as NLINV gives them) are
made in the pass that reads or writes the image (`lines/half_made.cuh`). Two axes are taken
beforehand into 7 to 12 MiB, the third one is a sum over 24 samples at every voxel. Voxels
n / 8 apart share that sum: their roots differ by eighths of a turn, so there is one sum for
each remainder of the frequency modulo 8, and then a transform of length 8. For eight voxels
that is 27 complex multiplications and 32 values read, in place of 200 and 216. It took the
way there at 192³ from 15 % slower than maps written out beforehand to 15 % faster. A length
that is no multiple of 8, or maps from an oversampled grid, take the sum voxel by voxel.

A40, 8 coils, maps from kernels, normal product, ms and MiB (PyTorch's peak and the
library's own scratch memory beside the input):

| | maps written first | made inside |
|---|---|---|
| random points, 192³ | 11.4, 178 | 10.4, 115 |
| random points, 256³ | 26.1, 397 | 21.2, 268 |
| the same with a sum-of-squares scale | 30.9, 397 | 22.9, 268 |
| gridded, 400 spokes, 192³ | 21.9, 161 | 20.8, 175 |
| gridded, 9216 spokes, 192³ | 40.2, 187 | 39.0, 201 |
| gridded, 1024 spokes, 256³ | 58.2, 382 | 57.8, 396 |
| gridded, 400 spokes, basis of 4, 192³ | 83.3, 324 | 81.2, 337 |
| gridded, 400 spokes, 6 time segments, 192³ | 126.8, 765 | 131.5, 182 |

Several maps with their voxels do not fit a thread's registers. Where a voxel has more than
one full weight, a thread therefore loads one voxel into shared memory at a time (`heavy`).

The segments of a field map are 1 to 4 % slower than by hand there and back (forward alone
up to 10 % with full maps): each coil reads the phase again, where before an image was kept
for every segment. That is what the memory shows.

### Waiting for the card's memory

A thread that reads one value, uses it and reads the next waits for each of them, several
hundred cycles. Timed alone on the A40, the pass that turns back in the middle of a volume took
0.361 ms a coil at 192³, and still 0.304 ms with its transforms left out: it was neither the
arithmetic nor the bytes. The loop over the weights between the two transforms was one
value after the other. They are now read within the last butterflies there and the first
back (`there_and_back`, `lines/between.h`), 16 or 8 a thread at once, and that also saves two
trips through shared memory. Loads of image, maps and grid go through `ahead`, 4 at once; 8
gained nothing more.

The last stores of a kernel wait in the same way where they also read: the answer so far, a
solver's vectors. A compiler keeps the order of a store and of a load through another pointer, so
"read, add, write" for one value after another is one wait for each, even in a loop that is
unrolled; `nvcc -ptx` shows it without a card. The kernel for time frames (`series.cuh`) reads for
all of a thread's values before the first of them is written: a solve with its step inside takes
1.14 ms an iteration for 1.25 (A40, 96 MiB). The same in the other kernels was no gain and is
not there: for planes in the cache (`plane.cuh`, maps and answer 4 at once) CG at 256³ took
14.08 ms for 13.52; strips (T2 shuffling) and regular
patterns stayed within 1 %.

One pass, 192³ and 256³, a coil, ms:

| | before | now | without the card's memory |
|---|---|---|---|
| turning back, weights between | 0.361, 0.909 | 0.282, 0.804 | 0.060, 0.206 |
| rows, image and full map in | 0.353, 0.882 | 0.326, 0.811 | 0.109, 0.287 |
| rows, back onto the image | 0.432, 0.975 | 0.422, 0.972 | 0.121, 0.279 |

The passes along rows then move 520 to 550 GB/s, what this card copies at (`bench/card_speed.py`):
only fewer bytes make them faster. Threads and registers hardly matter any more.

Whole normal products, 8 coils, ms, with the same peaks:

| | before | now |
|---|---|---|
| volume, full maps, 128³ | 2.74 | 2.55 |
| 192³ | 9.86 | 9.42 |
| 240³ | 21.2 | 19.7 |
| 256³ | 23.2 | 22.8 |
| 256³, maps from kernels | 21.1 | 20.1 |
| gridded, 400 spokes, 192³, maps from kernels | 20.7 | 19.7 |
| wave encoding, 64 x 256 x 256 | 13.1 | 10.9 |
| wave encoding, 192³ | 24.6 | 20.6 |
