# Passes in place of products

Part 1.2 of #151. Written 2026-12-28. Nothing of it is built yet.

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

## What could go wrong

- **Launches.** One more function call on the host for a pass, some nanoseconds.
- **Two weights in a place.** Combinations grow with their number. At most two are compiled
  for a place; the rules have multiplied fixed ones into one before.
- **Arguments.** `Frame` has to stay under the 4,096 bytes that a launch may have.
- **Choosing.** More ways fit one product. The cost model counts each by its passes over
  the memory, as it does for `Step`.
