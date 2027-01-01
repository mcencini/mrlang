# Passes in place of products

Part 1.2 of #151. Written 2026-12-28. Steps a and b are built for the card's library: with
the products that hold contractions at a line boundary, 1,385 kernels hold 4,920 passes, of
which 738 are different. A build compiles 4,156 parts where it compiled 6,804. The first
table below is the count before that work.

## Where we are

`mri-emit-lines` writes one C++ unit for each product of the catalogue. Each unit holds
the passes of that product: go through the lines of one axis, load, transform, weigh,
transform back, store. A product that is not on the list has no kernel, although each of
its passes may be in the library already, under the name of another product.

Counted by writing out all 2,542 forms of main's catalogue and comparing the text of the
passes with weights and lengths renamed:

| | passes | distinct |
| --- | --- | --- |
| lines along one axis, on a card (`MRLANG_KINDS`) | 3,546 | 384 |
| the same as callbacks of cuFFTDx (`MRLANG_LINES_CALLED`) | 309 | 120 |
| two axes in the cache (`MRLANG_PLANES_OF`) | 231 | 84 |
| cubes, series, chains, across | 124 | 37 |
| **together, in 1,002 units** | **4,210** | **625** |

So the library holds each pass about seven times, and its products are combinations of
625 pieces.

## The change

**1. A pass is a unit of its own.** Its *signature* is all that changes its machine code:

- the walk: row, strided, turned, innermost, two axes at once;
- load, middle and store, each a short list of weights by kind (real, complex, bfloat16
  pairs, conjugated, squared, shared over an axis, matrix over coefficients), with the
  sums they make (coils, segments, sets) and the contractions of #179;
- which ends are zero-filled or cropped, forward or back, centred or not.

Sizes, strides and pointers are not in it. They arrive in one `Frame` of fixed layout,
the weights in numbered slots. A slot is read as directly as a named field is now, so the
machine code of a pass stays what it is today. This is not the table of factors that was
tried before (13 to 39 % slower on an A40): nothing is decided inside the kernel.

**2. The composer runs in C++ beside the cost model.** It takes the factors of a product,
which the rules have simplified, and cuts them into signatures with the rules that
`emitChain` has now (`runtime/common/rules.h`, one source for both). It asks the library
for each. The buffers between passes have the lifetimes of `Step`, a coil or a group of
coils at a time, so coil images are never held whole for want of a product.

**3. The library is a list of signatures.** All 625 of today, and what follows from them
by exchanging loads and stores of the same walk. The random encodings say which are asked
for and missing (`bench/census.py`).

**4. Whole products stay where they are measured faster**: planes in the cache, cubes,
fitted chains. They become candidates of the cost model, not the condition for fusing.

If a signature is missing, the weight that has none goes into the next pass or is applied
within the buffer of the coils at hand. That costs a trip through the buffer. It does not
write out the images of all coils.

## Steps, one pull request each

| | what | done when |
| --- | --- | --- |
| a | the emitter writes passes with a `Frame` and numbered slots, a name from the signature | machine code of ten kernels compared with today's, the same tests pass |
| b | each signature compiled once, the units call them | same results; library and build smaller, no protocol slower on the A40 |
| c | the composer in C++ for one volume on the grid (the strided and row walks) | encodings without a catalogue entry run as one kernel; census 990000 to 990999 and fresh seeds |
| d | gridding and gather as load and store of a pass (`Sampled`, `grid.cuh`) | A and A.H without coil images between |
| e | sets of maps, segments, coefficients as sums in the first and last pass | "missing" is 0 in the census |
| f | the list of products goes, but for the measured whole kernels | `tools/every_weight.py` is removed |

The processor's library follows the same signatures through the host side of `lines.cuh`.

## A pass in a unit

`mri-emit-lines` writes a pass as a struct in the namespace `mrlang_passes`, with a name made
of its text (`In_`, `Mid_`, `Out_` and 16 digits). Its members are those of `Frame`
(lines.cuh): the walk, the arrays, and slots `w[0..7]` for weights: from 0 for the load, 2 for
the middle, 4 for the store, 6 for a matrix over coefficients. `ModelFrame` adds the places of a signal model. A frame has
at most 416 bytes, as the launch over planes holds eight of them and may have 4,096 bytes of
arguments.

`passes_apart` in tools/build_lines.py takes the launches of these structs out of the units,
one unit for each name, and leaves each product with its host code, its planes, cubes and
series. Two kernels with the same pass share its machine code and its text in the library.
A unit still compiles alone and whole, which the tests on a host and the callbacks use.

## A product put together when it is planned

`runtime/common/compose.h` plans the passes of a product that has no kernel. It is told what
each factor is (weights, a matrix over images, a transform, a zero-fill, the real part, an
order of the images) and nothing about encodings.

- **Images are a graph.** An image is a coil of a coefficient of a segment, whatever the axes
  are called. Each pass reads and writes some of them. Parts of the graph that meet only in
  the input and the output are done one after the other in the same memory, so coils, slices
  and frames take their turns without a rule for each. A processor gives a part to each thread
  where the images are small.
- **A zero-fill is no pass.** Every array is kept where it is not zero and is needed later.
- **Weights go to the ends of a pass**, at most four to each end. More of them take a copy of
  their own.
- **A transform, a matrix and the adjoint transform** along the innermost axis are one pass.
- **Scales** are put on where the output is written.
- **Weights that only the first images have** (`Factor::FIRST`, `Weight::first`): the unknowns of a
  signal model that are real and have the amplitude, beside others that are not. A processor puts
  them on in the pass of the model's matrix. On a card they go into a pass of their own over those
  few images (`Limits::firsts`): asked for at every value, they cost all kernels of `any.cu`
  registers, 54 for 48 and 141 for 128, so fewer blocks at once.
- **Terms and blocks** of a sum, a stack or a row are products beside each other. Where all
  have the same factors but for their weights, they are more images of one product, so the
  segments of a field map or a stack of encodings need no pass of their own.
- **Reshape moves nothing.** The grid is that of the first transform, and weights or a matrix
  given for two of its axes in one are read with the strides of the axes apart.
- **A roll** is a copy of up to eight boxes, one for each side of the seam along each axis.
- **Images behind the transformed axes**, such as echoes as the last axis, are one axis to the
  passes where no factor tells them apart (`as_one` in `compose.h`): with transforms along y
  and x of (coils, y, x, echoes, slices), echoes and slices are the last axis of a volume.
  Where that leaves more than three axes the product runs in its parts.
- **Samples picked one by one** are a pass of their own, along one to three axes, with the
  weights before and behind it at its ends. On the way back every place of the grid adds up its
  own samples, so no two threads write to one. A transform along an axis that is not
  sampled goes to the side of the samples, where fewer lines are left. The frames of a basis take an axis of the grid
  where one is left, and the coefficients become images that add up into the samples.

- **Folds** (regular undersampling: places that fall on each other and add up) are picked samples too:
  the sum over the places is the way back of a table of places. Three rules make that fast, none of
  which knows of coils or of undersampling:
  - *There and back by one table is one pass* (`FOLD`), with a few weights between. The sum of a place
    is not stored.
  - *Items go together at every place.* A pass that picks takes all items of its group, one after the
    other, at each place of the short grid: an image that all coils read is read once, and one that
    they add up to is written once. What the coils share, the phases, goes to the image.
  - *Axes in front are places too* where nothing is kept between passes: one pass over a volume, not
    one for each plane.
- **Transforms that cancel.** A transform along an axis goes past everything that is alike along that
  axis: weights and matrices with one value for all its places, transforms along others, images that
  move. Where it so meets its adjoint, both are nothing (`Maker::cancelled`). The normal operator of a
  pattern that is alike along the readout has transforms along the phase encodes only, and where the
  readout is one of the first axes, strips of it. A card keeps the whole transform where three trips
  through a volume take the place of four (`planned`). That weights are alike along an axis is known
  from how they were given, before and after they were written out for a kernel (`Spread`, `_linop.py`).
- **Lengths** may be odd on a card too, up to three factors of at most 31 (`length_of`): the stages of the
  odd factors are then all there is.
- **There and back is one pass** along any axis. A transform, a few weights and its adjoint take one trip
  through the memory: along the last axis within the array between two other passes (`INNER`), along the
  others from any array to any (`ROUND`). A pattern that is alike along the last axis so takes three trips a
  coil in place of four, one that varies along a single axis one in place of two.
- **Phases that follow from the place** (`Ramp`): a line moved by its own distance has a phase that is worked
  out from three numbers where it is used, in the middle of a transform there and back. The numbers, and
  arrays given on the device `meta`, are told with every run (`Composed.given`), so a rotation has its passes
  put together once for all angles. A run may write over what it reads where it is told so, and then a volume
  is turned in place.
- **A pair of images has a matrix that follows from the place** in such a middle (`_DualRamp`, `pair.cuh`):
  an image and its change with the numbers, or two images and the derivatives of their product by the numbers,
  which are added up on the way. Both images of a line are in a block at the same time. The images may lie
  anywhere (`Composed.between`), and what is missing is neither read nor written: an image of zeros, or
  one that nobody asks for.
- **A basis at one shot goes with the transform beside it**: a matrix with a single row in front of all else
  is read as a sum by the pass of the next transform, and one with a single column behind all else is written
  by the one before (`Place::row`). That is a trip through the memory less each way: a rotation of 5
  coefficients is five passes and not six. A card does this only beside phases that follow from the place, in
  kernels of their own: as one more way of loading it gave the kernels of all others a stack.
- **A transform takes the fold beside it** on a card, along the first or second axis: it adds up the samples
  of a place as it loads, or takes its places back to them as it stores (`Place::table`). One way through a
  2 x 2 pattern is three passes in place of five; partial Fourier, there and back along one axis, is one in
  place of three. A processor keeps them apart, as what lies between them stays in its cache.
  On the way back every coil then adds to the image by itself, where a pass over all of them writes their sum
  once. So it is done only where that moves less: up to two places a sample one way, four there and back.
  Samples that no place goes to hold zeros, written by a launch before the samples. One more way, by its
  name (`>0`) and not by the rules, has the transform write them with its samples (`compose::fill`, a list of
  them for each place). It is legal where every place of the table has a sample and no other pass writes to
  that image. The memory gets each entry once and no launch only waits for it.
  Where some places of the grid have no sample, an undersampled scan, the transform needs a list that says of
  every place where its samples begin (`Table::whole`, 4 bytes a place, so only for 16 values or more behind
  each). It then writes the acquired lines alone, and on the way back reads those alone: no launch that
  clears the grid, none that scatters. That is one more way by its name (`line1>`, `<line1`), not one that
  the rules take (`Limits::holes`).
- **Samples are picked place by place or sample by sample** on a card. Place by place, a place is read once for
  all its samples, by a list of them; a place with many keeps its thread while others wait, and samples of no
  place need a launch of zeros. Sample by sample (`read` in the name, `compose::by_samples`), a thread looks up
  the place of its sample, sums up the images that add up in it, such as the slices of a slab, and writes once,
  zeros where there is no place. It is legal wherever the place of each sample is listed. One more way by its
  name, not one that the rules take.
  Where several samples read one place, those follow each other in the launch, by the table's list of
  the samples of each place: the place then comes from the memory once and from the cache for the
  others. Not where the samples go along the last axis, or where some have no place.
- **A group goes there and back in one pass along any axis** on a card: the coefficients of a basis are
  transformed, meet their matrix and are transformed back while a block holds them. Along the last axis the
  rules do that; along an outer one, where a pattern is alike along the readout, it is one more way by its
  name (`inner0`, `inner1`, `Limits::groups`): three trips through the memory a coefficient, not five. A block
  has four such lines beside each other, so that each read of 32 bytes is used whole. It is legal where the
  matrix needs no list of its places and the transform is neither cropped nor filled there. The kernel is
  that of the last axis, told where its lines lie.
- **Coils that load one image** run at the same time on a card: blocks with the same places of all coils
  follow each other in a launch, so the image comes from the card's memory for the first and from its cache
  for the others. Coils with arrays of their own go one after the other.
- **A plane goes through its three passes at once** on a card, where a plane fits its cache
  (`compose::planes`, `any_planes_kernel`): a transform along an outer axis, the innermost one there and
  back, and the way out. Some blocks share a plane and wait for each other twice a coil; each has a few
  columns, whose image it reads once and whose sum over the coils it writes once. Slices, frames, and
  volumes whose pattern is alike along one of the first two axes go this way. The working memory is that of
  the planes under way, a few MiB, and not the images of all coils. The layout is that of `plane.cuh`.
  Where the pattern is alike along the readout, the last axis, a plane's places lie apart from each other
  in memory. A block then takes four neighbouring planes together (`planes::BESIDE`), so that each read of
  32 bytes is used whole. That takes twice the time of planes that lie together (A40, 256 cubed, 8 coils:
  18.4 ms and 9.8), so it is taken only by its name or with `MRLANG_PLANES=1`; `turned` below brings some
  planes together first.
- **A solver's sums are in the last store** on a card, as in the kernels of a list: conjugate gradients'
  `q = N p + lam p + rho G^H G p` and the parts of `<p, q>` are made where the last pass writes the image, so
  the solver goes over it once less. The last pass has to write each value whole: one image, the coils
  together, no samples that go back to their places there.
- **Strips.** Where no pass mixes an axis, all passes can do some places of it before the next ones.
  On a processor a thread does that with as many places as its cache holds the arrays of. The arrays
  are then as small as a strip: 3.8 MiB for 18.8 of a coil image of 96 x 160 x 160 transformed along
  two axes.

  Passes that keep no array between them go strip by strip too, for all coils of one image.
- **Stages.** Where every axis is mixed by some pass, as in a volume there and back, consecutive
  passes that leave one axis alone still go together (`compose::stages`): the lines along the first
  axis are one trip through the memory, and everything within a plane is another. The passes are
  split where the trips are fewest. This holds on a processor; the arrays keep their size.
  Within such a stage a transform along the second axis, the innermost pass and the transform back are
  two calls of the processor's library for each plane, which takes both axes together in the time of
  one, and lines along an outer axis are transformed as they lie, some columns at a time. With a
  matrix between them, as a basis or a field map in segments has, the planes of all its images are
  taken together. The matrix is applied along the row, four entries at a time.

  Transforms with nothing between them are one call of the library, over planes or over a small volume,
  there, back, or both with what lies between: a small volume in a thread's own memory, more
  while all of them together stay within 32 MiB. Where parts are enough for the threads, each thread
  takes parts, and the coils add to one image in their order, some rows at a time, without images of
  their own. Where the weights between the transforms are real or complex factors alike along the
  readout, the readout is transformed there and back as well: the two cancel, and the library is
  faster over all axes than over all but one. A volume alike along the readout that is too large for
  that goes some places of the readout at a time, 64 or as few as their arrays fit a thread's share of
  32 MiB. Each place is a plane of its own then, turned to lie in one piece: the library takes 1.1 ns a
  point for planes of 128 x 256 so, 1.5 to 2.5 for some columns at a time.

  Coils that fold onto a short grid (a regular pattern) go the same way: a thread takes a coil whole
  and the coils add to the image in their order, 64 pieces at a time, so that a thread waits for a piece
  and not for a coil. The sum is the same for any number of threads. Where one outer axis alone is
  transformed between two folds, all coils go through one place of the other axis together instead.
  Both are legal because no array but the image is shared, and a place of it is written in one order.

  What fits is asked of the processor and not fixed: a strip is half of a core's own cache, a plane in
  one piece twice and a volume in one piece two and a half times that cache (`core_cache`,
  `runtime/common/caches.h`; `MRLANG_CORE_CACHE` in KiB tries another).

  There and back with 8 coils, 4 threads, ms, beside the faster of the kernels written for it and
  generated for it:

  | | before | passes | kernel |
  |---|---|---|---|
  | 48 x 96 x 96 | 9.1 | 5.2 | 5.1 |
  | 64 x 128 x 128 | 21 | 11.7 | 18.6 |
  | 16 x 256 x 256 | 30 | 12.6 | 16.4 |
  | 1024 x 1024 | 33 | 13.4 | 21 |
  | 16 x 512 x 512, alike along the readout | 135 | 80 | 93 |
  | 128 x 256 x 256, alike along the readout | 320 | 225 | 215 |

  With a basis of 4 in place of one image: 43 ms (75 before, the written kernel 49); with a field map
  of 4 segments 91 (140; 184).

  The normal operator of a regular pattern, 8 coils, 96 x 160 x 160, 4 threads, ms, beside the kernel
  written for it (`fold.cuh`), and the passes before these rules:

  | | written | before | passes |
  |---|---|---|---|
  | 2 x 2 | 9.1 | 18.5 | 5.8 |
  | 4, one axis | 7.7 | 21.5 | 5.9 |
  | 2 x 2, shifted | 9.4 | 18.6 | 5.8 |
  | 3 x 2, 96 x 162 x 160 | 9.6 | 18.5 | 6.6 |
  | 2 x 2, partial Fourier | 12.6 | 26.6 | 13.4 |
  | 12 x 2, 96 x 192 x 160 | 11.5 | 32.4 | 12.0 |
  | 2, one plane of 256 x 256 | 0.9 | 0.6 | 0.2 |

`runtime/cuda/lines/any.cu` runs the passes. It is compiled once for all products, so the kind
of each weight is chosen at run time. On a card that can be slower than a kernel compiled for its
product, so `_composed.py` asks for passes only where the images of all coils would be held between two
kernels otherwise. On a processor it asks wherever there are passes. Small operators are timed once
both ways and the faster one is remembered; the others go by the memory. `MRLANG_COMPOSED=0`
turns it off. To those who call them, a processor's passes are a line kernel like any other
(`mrlang_lines_any_call`): repeated calls and the solvers' loops start them without Python.

Samples off the grid (step d): a non-uniform transform is weights along each axis
(the transform of what spreads the samples), a zero-fill, a centred transform and a pass of a kind
of its own, `CALL`, in which FINUFFT reads the samples off the grid or spreads them, on a card the
kernels of `runtime/cuda/nufft_points.cuh` (`runtime/cuda/lines/called.cuh`). Everything but that
pass is planned like any other factor. No points are moved: FINUFFT has k = 0 in the middle of its
grid, as a centred transform does. On a card the weights of the samples and those of a basis go
into the same launch and it adds to what is there; what it cannot do itself, such as rows with
gaps, goes through one image of samples, which counts as memory of the plan. How long such a pass
takes on a card the score does not say, so these ways are timed against the kernels, and where
there is no patience for that the kernels run. For tolerances finer than 1e-5 a card has
cuFINUFFT's own kernels in place of these, and no passes.

It refuses terms with different factors, and a roll of an image, or samples of a grid, of which only a part is there.

`src/tests/test_composed.py` draws products of up to 24 factors and compares them with every
factor written out in double precision, for the processor's code and for the card's.

A matrix that differs from place to place need not be stored (`Blend`, `_linop.py`). It is a
sum of a few matrices that all places share, with weights of the place, which are given or
follow from one real number, a field, by the cubic between the four nearest matrices. An
entry is made where it is used, in a pass of its own once for all coils. Four threads, ms
there / back, beside a loop written for it (`runtime/voxel_basis.h`): 64 x 160 x 160, 4 to 16
images 32.1 / 27.8 and 30.9 / 29.2; 3 to 8 images 16.2 / 18.0 and 22.7 / 18.8. No working memory
in either.

Coil maps kept as k-space kernels (`CoilKernels`) are weights that are made where they are used
(`Factor::EXPANDED`, `expand.cuh`), on a processor. A map is the sum over a few samples of a coil's
spectrum times a matrix along each axis. A thread makes the box of a map that its strip reads, and
from there it is a weight like any other: the load and the store of a coil share it, and no pass has
code of its own for it. Where samples fold onto a short grid, a thread makes only the rows that meet
at its places. Columns to the left and right of the middle one are each other's conjugate, and so are
rows, so a quarter of the products is left. A strip is as large as half of a core's own cache.

There and back, 6 coils with 24 x 24 x 24 samples, 160 x 160 x 160, ms (MiB of the process beside the
images), in turns with the kernels written for it (`made.cuh` and `mri.expand`), the better of two:

| samples | 4 threads | by hand | 1 thread | by hand |
|---|---|---|---|---|
| every 2nd along two axes | 32 (137) | 45 (129) | 107 (85) | 123 (108) |
| the same, shifted from row to row | 35 (97) | 43 (128) | 109 (84) | 124 (107) |
| every 3rd along one axis | 59 (126) | 74 (139) | 193 (144) | 190 (117) |
| 30 % of the lines | 63 (97) | 60 (139) | 201 (112) | 187 (117) |
| half of the points | 113 (149) | 149 (364) | 302 (171) | 314 (170) |

The memory moves by an image, 31 MiB, from run to run.

A card takes them beside a transform along an outer axis only, on the side of the image
(`finished.cuh`). There two axes of a coil's map are made beforehand, once a coil, and the block that
loads or stores the image takes the last sum, eight places at once. With 24 samples of 256 that is an
array of 24 x 256 x 256 in the working memory, 12 MiB a coil at work in place of 128. These passes are
kernels of their own, so that the others keep their registers. The rules do not choose such a way:
it is listed, for whoever asks for it by name, until a card has measured it against
the kernels written for it (`made.cuh`, `half_made.cuh`).

## More than one way through a product

`compose::plan` settles by rules what could go several ways: three trips through a volume or
five passes, transforms that cancel, passes joined, samples added up beside a transform, axes
in front as places or as images. `compose::plans` lists all of them, the one by the rules first,
each with a name and one of three states:

- **eligible**: it can run, and gives the same image.
- **not compiled**: it is as good, but one of the machine's limits forbids it; `why` says which
  kernel it lacks.
- **not representable**: the product has no passes at all, whatever is compiled; `why` as well.

`compose::plan(factors, count, limits, name)` makes one of them by its name. Where that plan
cannot run it says why, and nothing takes its place. A name says how many axes are places and
then the passes of each part: `3d 8*[line0(1|0) line1 inner line1 line0(0|1)]` is coils one by
one, with a weight as the first pass loads and one as the last stores. No size and no limit of
a machine is in it, so for one product it means the same plan everywhere.

Threads, or a card's blocks, can go through one plan in several ways too. `Any::settle` in
any.cu makes what one of them needs or says why the plan has none:

- on a processor `strips` (a thread takes some places through all passes), `coils` (a volume of
  its own for each thread, which adds to the images when its turn comes; passes that leave them
  alone, such as a basis, may go before), `slabs` and `folds` (for samples in a regular pattern), `parts` (a
  coil for each thread, a sum of its own), `passes` (all threads in one pass after the other) and
  `places` (along the last axis that no factor looks along, such as a readout whose pattern is alike
  all along it, a thread brings eight places of image and weights together and takes them through all
  coils one after the other; the rule is runtime/common/cut.h). Coil maps from k-space kernels are
  made there for these places alone: the kernels are first transformed along that axis for the eight
  places, and each coil's map is made from what is left when its turn comes. Where the arrays of a
  place fit in the cache of a core, what its passes hand on is not counted as moved;
- on a card `planes 16` (three passes in one launch, 16 columns of a plane to a block; also 8, 6
  and 4) and `launches 4` (a pass after the other, up to 4 parts at once; also 1, 2 and so on up
  to all of them). Without a number it is the one by the rules of planes.h. By name only what
  fits the card counts, not whether planes.h finds it worth while;
- on a card also `images`: each part by itself, and passes of it that do the same to one image
  after the other, the partitions of a slab or the images of a basis, in one launch. They may
  where they follow one another evenly and none reads or writes what another one writes; adding
  up in one image is no obstacle for what adds with atomic additions (`compose::alongside`). It
  takes no memory more than `launches 1`, and fills a card that one flat image leaves idle.
  `images 8` does it for up to 8 parts at once;
- on a card also `turned 8`, where the planes lie apart, along the last axis: some of them are
  brought together with the image and turned back with the answer, and `planes 8` goes over what
  lies between. A weight that differs from plane to plane is turned with them, once for all coils
  that share it; any other weight stays where it is. That is legal where a weight's planes lie
  beside each other in memory. As many planes go together as one coil's volume has room for
  (`planes::ahead`). It reads and writes the image and such weights once more, in pieces of 256
  bytes in place of 32.

What adds up in one image waits for its turn within a block, so a launch of nothing else is as
small as one image: the slices of a shot that add up in a coil's samples ran as 64 blocks of an
A40. Where images to add up in lie beside each other, a launch takes both: blocks side by side for
each image, one after the other in a block what adds up in it. `launches N` does so for parts
(`compose::beside`, all coils while the slices of each add up) and `images N` for the passes of a
part and the parts (`compose::crossed`, on the way back all slices while the coils of each add
up). Legal where the steps from one to the next are even both ways and no two that go side by
side write to one image; so far for transforms along an outer axis.

Two kinds of neighbours that all keep an image of their own go in one launch too: before a pick,
the slices and the coils of a shot. The blocks of the coils that load one slice then follow each
other, so that it comes from the card's memory once and from its cache for the others. The other
passes of such parts go a coil at a time as before. It takes the working memory of all these parts,
so a trial has it only where the memory allows.

The shots of a motion encoding choose among these ways too (`_rigid._ShotLines._taken`). The first
shot of a kind is timed, the kernel by hand among the ways, and the name of the fastest holds for
all shots with as many coils and planes and as many lines up to a factor of two. The normal of a
shot is written over its image. A kernel does that in place and passes do not, so their second image
counts as memory they work in. On a card the lines of a shot are read and written where they lie
among those of all shots, with no copy (`Composed.runs_apart`): legal where nothing is cleared or
kept in the output as a whole. On a processor, passes take such lines only where they lie together.

`_composed.ways(op, device)` lists every plan with each of these, named by both: `3d ... /
strips`. The way by the rules comes first, and `lacking=False` leaves out what cannot run.
`_composed.composed(op, device, name)` makes one or says why not; nothing takes its place. A
new way is a word in `Any::Way` and `way_names` and a case in `settle`.

## Where a product is cut before that

Two encodings one after the other, `A @ B`, meet in an image. As one set of passes they would hold
the images of all coils of the first one there: 9 images for 1 with 8 coils. So a product is cut at
its **waists** (`pieces::waists`): the narrowest place between any two that hold more than its input
or output does, if passes through all of it work in more than lies there, and no single kernel
takes it (`_apply.at_waists`). It is legal for every product, as the parts are the same
factors. Each part then is a product of its own with ways of its own, and a solver holds one array
between any number of them.

A matrix over images at an end, such as the equations of a signal before the coils, ties all images
together: as one set of passes no coil could go by itself. It is a **stage** of its own
(`pieces::stages`), up to the narrowest place between it and the widest one, if the stages hold less
than passes through all. Where a kernel is still listed for the whole it does the product, as it
holds no array between. On a processor (4 threads, 12 echoes, 8 coils, 192 x 180, the normal
operator) passes through all took 48 ms in 28.5 MiB, the stages 5.6 ms in 7.5 MiB, the listed kernel
7.1 ms.

## Which way runs

The first call of a product chooses, and wisdom keeps the name (`_composed._taken`). The
candidates are every way that can run of every form of the operator, and the kernels of its
parts (`kernels`):

- A **form** is how the product is written. For samples in a regular pattern `_lattice.stand_in`
  makes one with short transforms. Its ways are named `short: ...` and those of the operator as
  given `given: ...`. No rule says which is better.
- The **formula** only says what is not worth a trial: on a card the score of its launches
  (`Composed.seconds`), on a processor the bytes that the passes move. Those know nothing of a
  cache, so the first way of each form is always looked at, and the first of each plan is
  brought near the others: one that moves twice the bytes can be the fastest. One that moves six times
  as many, or comes after the end of the patience, is still not timed.
- **Memory** comes first, for the trial as well: a way that works in more than both the way by the
  rules and the kernels is not tried, nor taken out of wisdom. The images between the kernels count
  up to the larger of input and output; 1 % more is allowed, or 2 MiB on a card and 32 MiB on a
  processor. The kernels' own transforms are timed only where the arrays of that trial, a new
  input or a copy of one with gaps, the output and what is known of the work between, are no more
  than the output of the call and that limit: they would be on the images of all coils (2.3 GiB in
  the first call for a kernel that keeps 0.4). What a kernel works in by itself is not in these
  counts. On a card it is read after a run, and counted, where that lets in a way that the score has
  in front of all others; elsewhere it stays unknown, so this is no bound on the peak. Where no way is within the limit, the one that works in
  the least runs, and `told` says `memory`. So
  launches side by side, 6 to 15 % faster on the A40 for 4 to 6 times the memory, do not win by
  that alone.
- On a card the kernels and up to four ways are timed: the one by the rules, the best by the score,
  the best that goes through the volume in another manner (`planes`, `launches`, `images`), and the
  best of the plans that none of those has. Replayed on recorded A40 times, those hold one within
  5 % of the best in 223 of 225 products (issue 412).
- The **trial** runs each way once, then the best four in turns (`_choices.pick`), and ends
  after two seconds with what it has. Of ways within a twentieth the leanest in memory wins.
- Without a trial (wisdom off, a product that takes too long) the way by the rules runs, on a
  card the kernels where all are there.
  The other ways are then not listed: 0.1 s for a 3-D product with turned axes.
- On a processor a normal operator can also go a few places at a time (`_places.alone`). That
  is compared with the winner in the same manner.
- **A solver on a processor** runs the passes a few places at a time too, with its own sums on the
  same places while they are in the cache. `Composed.by_places` writes the product down for one
  place, and says which arrays move with the place and which stay (`mrlang_lines_any_places`).
  It is legal where no pass changes the places. A product whose axes were turned for a solve and that
  has no compiled kernel runs this way, not coil slab by coil slab through whole images.
- **All steps of a solve on a few places** before the next ones are looked at, on a processor:
  `_composed.few` asks the rule of the factors (runtime/common/cut.h) for the passes of some places
  along an axis that nothing looks along, for whatever product it is. `Few.at` packs the weights of
  those places, which are read from there in every step. The passes wait for the next solve, the
  packed weights do not. Plain Cartesian products go this way too, without a trial (`by_rules`),
  frames with a pattern each, all of them at a few places along the readout, and sums of such
  products, as of shots with a phase each: every term for the same places (`_items._few_of`).
  Maps that are made from k-space kernels are made in full for those places, once for all steps,
  where a memory budget leaves room for them beside the solver's vectors, and in every step
  otherwise. 16 coils, 24 x 24 x 24 samples each, 128 x 128 x 128, 10 steps of conjugate gradients
  on 1, 2 and 4 threads of a cloud processor: 2.06, 1.04 and 0.54 s with 27, 37 and 57 MiB beside the
  images (`Flat.kernels`, the way before: 2.04, 1.04 and 0.54 s, 28, 40 and 63 MiB).

`_composed.told(op, device)` tells the candidates, what is known of each, the times, what was
taken and why. `_composed.force(op, device, name)` takes one by hand; wisdom is neither asked
nor told.

A pattern written out in full that is the same along an axis counts as one that was given so:
the transforms along that axis undo each other. The values are read once, when the passes are
made.

`runtime/common/score.h` says how long a plan takes on a card, from what its passes do and the
speeds measured on that card (`card.h`), without a size or a card's name in a rule. For each launch
it counts

- the bytes that come from the memory, and those another block has just brought into the cache: an
  image that all coils read, the sum they add to; a block that turns there and back adds its coils
  up itself, and maps used twice in a pass are read once;
- launches that only write zeros, before the samples of a pattern are put among them;
- samples that a transform finds by a table, at the speed of `Machine::folds`: that runs while the
  memory works, so the longer of the two counts;
- the steps of the transforms, with their odd factors;
- how full the card is: blocks of the launch against the blocks it holds at once by shared memory,
  the driver's reserve for each included;
- for planes in one launch, the layout of `planes.h`.

A number that a card does not tell is not taken as zero: without the count of processors a launch is
taken to be full, and planes have no score. Registers are not counted yet.
Against 88 times of plans that the rules chose on an A40 (issue 412, 192 and 256 cubed, 8 coils),
with no number fitted to them, the score is off by a factor of 1.12 in the median, 1.20 for four of
five, 1.47 at worst. What it counts was chosen by looking at them, so new cases may be further off.
It does not choose anything yet.

## What could go wrong

- **Launches.** One more function call on the host for a pass, some nanoseconds.
- **Two weights in a place.** Combinations grow with their number. At most two are compiled
  for a place; the rules have multiplied fixed ones into one before.
- **Arguments.** `Frame` has to stay under the 4,096 bytes that a launch may have.
- **Choosing.** More ways fit one product. The cost model counts each by its passes over
  the memory, as it does for `Step`.
