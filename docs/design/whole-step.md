# One plan for a whole step

A step of an unrolled reconstruction is an encoding, a solver's operations, the
proximal steps of its priors and perhaps a network, and in training the way back
through all of them. This note says how one planner decides for all of it, where the
planner lives, and which part gains time or memory. Numbers are measured unless marked
as calculated.

## State

| part | planned by | in |
|---|---|---|
| products: what fuses into which kernel | rules (`rules-in-mlir.md`) | MLIR, C++ |
| solver operations of a block and their transposes | `_tape.py` | Python, runs in C++ |
| cg, fista, admm | `_native.py`, `solvers.h` | Python and C++ |
| axis order, solves taken apart | `_layout.py`, `_places.py`, `_items.py`; the loop over the parts: `each` in `solvers.h` | asked in Python, runs in C++ |
| slabs, what waits in host memory | `_stream.py`, `slabs.h` | C++, asked by Python |
| the Toeplitz function's schedule | `_schedules.py`, `schedules.h` | C++, asked by Python |
| which patches of a network stay recorded | `_keeping.py`, `budget.h` | C++, asked by Python |
| patches and planes a pass, graphs, the order of the axes | `_denoiser.py`, `_wcrr.py`, `patches.h` | C++; Python holds the clock |

Each decides by itself, with a share of the memory it assumes for the others. Two losses
follow from that:

- A solve is taken apart along the readout only as a whole. One prior that looks along
  the readout, such as a 3-D wavelet or a network, and every linear solve inside ADMM
  runs on whole volumes again, though nothing in the solve itself needs that.
- The function's schedule is chosen when the operator is made, from what is free then,
  and knows nothing of what a network will take. Training at 256^3, radial, rank 4,
  8 coils, on the A40: 26.2 s a step on a free card, 43.0 s with 8 GB. Two schedules
  that need more were 9 % faster and still fitted (39.6 and 39.8 s), a third as fast
  alone ran out of memory in the step. Most of the difference is the schedules' own.

## The list

`runtime/common/list.h`, with neither Python nor CUDA nor MLIR in it. A step or a solve
is one flat list:

- numbered arrays, with a shape, whether they are given, spent or kept, and where they
  may wait (card, page-locked host);
- numbered scalars;
- operations: run an operator, sum, shrink, clamp, linear solve, inner product, the
  passes of total generalized variation, and a call for what the user wrote. Each has
  inputs, outputs, coefficients and `across`;
- ranges that repeat, with a count and a scalar that ends them.

`across` has a bit for every axis of the image that the operation looks across: none for
a sum, those of the differences for total variation, all but the readout for a 2-D
Cartesian pattern, all for a network. The rules answer it for an operator.

Python records the list, hands gradients to PyTorch and runs what the user wrote.

## The passes

Functions from list to list, in one processor library:

1. **Transpose, clean, join sums.** Today in `_tape.py`. (Solver thread.)
2. **Axis order.** The axis that most of the work leaves alone goes first.
3. **Take apart.** The longest runs of operations that leave an axis alone become a range
   over a few places of it. Arrays that live inside only have the size of those places.
   Scalars inside belong to the places: conjugate gradients then solves one smaller
   system for every group of places, each at least as far along as the large one.
4. **Give memory.** Every array a place for as long as it is read. What lasts beyond one
   operation (the function, maps, weights, activations, images kept for the gradient)
   gets a place on the card, on the host, or is made again.
5. **Cost.** For the few combinations that fit in the budget: seconds, from the cost
   model, and the highest use over the list. The fastest within the headroom is taken,
   the leanest of equals. This is one search over what now are separate choices.

Free memory is asked for at run time, not when the list is made. An operator's schedule
is part of the plan of the list that runs it.

### Function and vectors under one budget

What a search over the schedules of the function and the solver's vectors together would
gain was calculated first, with the cost model: conjugate gradients at the speeds of an
A40, 1872 cases of 160^3 to 384 x 384 x 192, 1 to 8 coefficients, 6 to 32 coils, 4 to
24 GB, the generated kernels alone. Time of an iteration against the best combination:

| rule | on average | above 1.1 | worst |
|---|---|---|---|
| function up to half of the budget, then the vectors (before) | 1.047 | 270 | 1.63 |
| function up to the budget less two vectors and two coil maps | 1.007 | 22 | 1.22 |
| the same, with room left for others (built) | 1.012 | 38 | 1.56 |

So a rule with the right number in it does what the search would, and there is no
search (`schedules::best`). The third row is for networks and priors, which nobody knows
of when the function is made: only a function in host memory, which can do with one unit
on the card, gets more than half, and must leave a third even so. A second unit beyond
the half is lent: to a solver that has the card for itself, until it ends. Beside a
network or a gradient there is one (`_stream.sharing`), since a network did run out of
memory beside two. Where the connection is half as fast the averages are 1.053, 1.012 and
1.014. A card has not confirmed them yet.

Since the units come to the card in the first product, a solver counts them as taken
before it decides which vectors wait on the host (`_stream.to_come`).

### Arrays between kernels

Within one product the first question of pass 4 is which kernel may write over what it
reads. Four rules, in the order they are asked:

- **Where to cut.** A product no kernel takes whole is cut where the smallest arrays lie
  between the pieces (`runtime/common/pieces.h`).
- **Asked, not known.** A generated kernel says of itself, for the sizes of this call,
  whether it may read and write one array and whether it can add into its output
  (`emitAble`, `mrlang_lines_tune(9)`). It answers before it does any work.
- **Sums add up.** Terms of a sum write into one array where their kernels can add.
- **The solver lends.** A vector that a solver writes next anyway (`Program._spare`) is a
  product's array between two kernels.

Four cores, 32 x 432 x 496, the same answers to the last bit, before / now:

| | ms | MiB at the peak |
|---|---|---|
| sum of three encodings, 8 coils | the same to 16 % less | 104 / 52 |
| three encodings one after the other | 2000 / 330 | 575 / 52 |
| three shots with motion, 12 coils, regular pattern | 640 to 700, by hand 670 to 910 | 211 / 104, by hand 106 |
| CG, 4 iterations, on the shots | 3360 / 3090 | 366 / 261 |
| CG, 4 iterations, on the sum | 784 / 740 | 261 / 209 |

On a card the rotations answer (`turn_volume`), and sums already added into one array; the kernels with
coils read their input once a coil, so it cannot be their output. Not run on a card yet.

### Places at a time on a card, or the whole image

A few places after others save the solver's vectors, and their products are planes that lie
one behind the other. The whole image needs no array for the maps, and thin volumes have
passes of their own. Which is faster is asked of the planner for the kernels themselves
(`apart_on_card` in `runtime/common/arrange.h`): the seconds of a product either way, those
of bringing the maps once a solve, and for a phase in front of the encoding a pass over the
image on either side of every product, which places have in their maps. Within a twentieth
the leaner way is taken. An image that lies in the order of the passes stays whole, and so
does one that the solver turns into it (`_layout.Lending`): the passes are the same then, and
the copies and launches of places cost 7 to 18 % on an A40 (seven volumes, 4 to 24 coils,
pull request 342). Only the first places are charged the wait for their launches: the
card is busy with them when the next are launched. What does not fit whole goes by places
whatever the seconds say. Before, a card always took places, but never with a phase, a real
image or a sum of shots around the encoding.

Ten iterations on an A40, 8 coils, random lines, ms an iteration and MiB beside the data
(4b28e343, `bench/around_image.py`), the whole image / places:

| | 32 x 192 x 192 | 192^3 | 256^3 |
|---|---|---|---|
| CG | 1.79, 36 / 3.86, 117 | 7.98, 216 / 5.62, 216 | 18.2, 512 / 12.7, 320 |
| CG with a phase | 1.90, 54 / 4.32, 135 | 8.64, 324 / 6.73, 245 | 20.1, 768 / 15.4, 352 |
| FISTA, wavelets in the plane, a phase | 2.03, 46 / 4.33, 137 | 13.1, 276 / 6.72, 246 | 35.8, 652 / 15.5, 354 |
| the same, real images | 2.01, 46 / 4.89, 155 | 13.1, 276 / 7.73, 274 | 35.7, 652 / 17.0, 386 |

The default takes the faster column in all of these, within 0.1 ms an iteration (489f3540).
Four shots with a phase each: CG 31.6 to 24.3 ms at 192^3 and 73.9 to 55.9 at 256^3, wavelets
33.7 to 22.8 and 83.9 to 52.4; 192^3 holds more (378 to 580 MiB), 256^3 less (896 to 752).
At 32 x 192 x 192 places take 1.65 ms with trials allowed (`MRLANG_WISDOM`) for 3.85: the
formula alone picks a poor block for thin volumes.

### What a training step holds

The second question for passes 4 and 5 was what an unrolled network still holds once its
recorded patches are under a budget. Read off the graph of a step (64^3, 3 to 5
iterations, CPU): one image an iteration, the network's input, and nothing of the linear
solves. That image already waits in host memory on a card (`_stream.aside`). Budgets are kept
down to a floor of a few images and the network's one patch. So there is nothing left for
a pass over the whole list to place, and pass 5 is the rule above.

## What it gains

| part | time | memory |
|---|---|---|
| linear solves taken apart beside a prior that looks along the readout (below) | four cores: a third of the time and less; the A40 is to be measured | two images less, and the operator's scratch |
| function, network and solver under one budget | 43.0 to 39.6 s in the case above; the rest needs a better schedule | stays within the budget |
| a solve's gradient taken apart | as the first row, on the way back too | the same |
| FISTA steps between networks | nothing: one product a step | nothing |
| frames with samplings of their own, one after another (built, `_items.py`) | Cartesian on four cores: half; radial: the same | the solver's vectors of one frame, not of all |
| one non-Cartesian volume | nothing from taking apart: every axis is coupled | nothing |
| the loop over places and frames in C++ (built, `_each.py`) | 0.5 to 1 ms a part, of 1.7 to 2.7 | nothing |
| planner in C++ | fractions of a millisecond a call | nothing; it is structure |

A network remains PyTorch's: its convolutions cannot be beaten by fusing
(`networks.md`), so the plan treats it as one operation with a peak and a time.

The first row, built (`runtime/parts.h`): the solver carries x and r of a few places
into arrays of their size, solves there and carries them back. Four cores, 6 coils (4
at 256^3), a prior that looks along all axes:

| | whole | taken apart |
|---|---|---|
| `mr.admm`, network, 160^3, an iteration | 1147 to 1215 ms, 218 MiB | 325 to 458 ms, 93 to 175 MiB |
| `mr.admm`, 3-D wavelets, 160^3 | 581 ms, 312 MiB | 520 ms, 93 MiB |
| `mr.admm`, 3-D wavelets, 256^3 | 2.0 s, 1536 MiB | 2.0 s, 824 to 850 MiB |
| two unrolled steps of 10 CG steps, network, 160^3 | 4.5 s, 562 MiB | 0.5 to 1.0 s, 181 to 219 MiB |
| the same with the gradient | 6.2 to 6.6 s, 375 to 406 MiB | 1.1 to 1.4 s, 62 to 189 MiB |

Most of the large factors is the order of the axes, which a prior written by the user
cannot be asked to change, but the solve beside it can.

The same list for solvers and unrolled networks. `mr.Unrolled` without a gradient runs as
`mr.fista` and `mr.admm` do: its list goes over all iterations, is taken apart
along the readout or laid in the order that suits the products, its passes wait for one
another (`sweep.h`), and wavelets and low rank are operations of it (`STEP`). Four cores,
128^3, 8 coils, time and memory beside the arrays that are there:

| | solver | list before | list now |
|---|---|---|---|
| FISTA, 24 iterations, L1 | 382 ms, 0 MiB | 1114 ms, 63 MiB | 315 ms, 16 MiB |
| wavelets in planes | 603 ms, 32 MiB | 1895 ms, 117 MiB | 574 ms, 0 MiB |
| wavelets in 3-D | 769 ms, 51 MiB | 1622 ms, 31 MiB | 808 ms, 32 MiB |
| ADMM, 6 iterations of 5 CG steps, L1 | 441 ms, 0 MiB | 608 ms, 113 MiB | 442 ms, 48 MiB |
| wavelets in planes | 515 ms, 0 MiB | - | 499 ms, 54 MiB |

So `fista` and `admm` of `solvers.h` can become lists without losing anything on a processor.
With a gradient the order alone gained nothing (1034 against 846 ms and 143 against 207 MiB
for eight steps with L1), so it keeps the image as it is.

Where the readout is left apart (2-D networks, wavelets or differences in planes, one
frame after another), training goes by parts too (`_parts.py`): all iterations of a few
places run for the image without a record, and again, recorded, when their gradient is
asked for, so that nothing waits in between. Where the records of all parts fit into an
eighth of the budget, or into `memory=`, they stay and nothing runs twice. 128^3, 8 coils,
5 iterations, forward and backward, all memory added; the network on four cores, the others
on three:

| | whole image | parts, kept | parts, run again |
|---|---|---|---|
| ADMM, a network of three layers over planes | 6.6 s, 328 MiB | 6.7 to 7.0 s, 296 MiB | 8.5 to 8.7 s, 88 MiB |
| ADMM, total variation in planes | 1.63 s, 468 MiB | 1.64 s, 546 MiB | 2.30 s, 99 MiB |
| FISTA, wavelets in planes | 1.16 s, 444 MiB | 1.00 s, 374 MiB | 1.51 s, 107 MiB |

On an A40 (6f0edcd), 256^3, 8 coils, 6 iterations, ADMM with 5 CG steps, an iteration in ms
and the peak in MiB:

| | solver | iterations as modules | one list | trained: whole image | parts, kept | parts, run again |
|---|---|---|---|---|---|---|
| FISTA, L1 | 29.0 / 320 | 35.2 / 384 | 29.1 / 320 | | | |
| FISTA, wavelets in planes | 33.5 / 322 | 39.9 / 523 | 34.2 / 338 | 123 / 3155 | 142 / 3755 | 177 / 874 |
| FISTA, wavelets in 3-D | 37.2 / 401 | 37.9 / 529 | 38.0 / 529 | | | |
| ADMM, L1 | 130 / 352 | 136 / 897 | 133 / 368 | | | |
| ADMM, total variation in planes | 144 / 352 | 151 / 768 | 145 / 376 | 336 / 2499 | 331 / 2145 | 480 / 816 |
| ADMM, a network over planes (ca4b9fe) | 203 / 368 | 189 / 897 | 206 / 372 | 472 / 1578 | 540 / 5276 | 733 / 1145 |

So a card trains FISTA, and ADMM with a network, on the whole image where the records may
stay (`Unrolled._rather_whole`).

Locally low rank with blocks within the slices across the readout and `joint_axes` given,
block sparsity (`LocallySparse`) and averages of such priors leave the readout apart as well.
The weight of low rank follows the number of blocks, so the parts have that of the whole
image. 128 x 160 x 160, 4 coefficients, 6 coils, four cores, an iteration:

| | whole image | parts |
|---|---|---|
| FISTA | 352 ms, 402 MiB | 364 ms, 158 MiB |
| ADMM, 5 CG steps | 1650 ms, 702 MiB | 1620 ms, 151 MiB |

The primal-dual algorithm (`mr.pridu`, `mr.PRIDUBlock`) goes the same way, with one
step size for every part. `mr.pridu` estimates it on the parts, as `mr.fista` does: with total
generalized variation the estimate held more of the whole image than the solve does of a
part (A40, 192^3: 972 MiB, with a budget of 512 too). A network of so many steps has that of the
whole image, or what it makes would depend on the memory. 96^3, 8 coils, readout sampled in
full, four cores, `bench/primal_dual.py`, an iteration as the axes lie and in the order that
suits the products: wavelets in planes 15.0 and 6.9 ms, total variation in planes 16.5 and
8.5 ms, across the volume 18.2 and 9.3 ms, total generalized variation 24.0 and 13.1 ms.
Where a prior looks across the readout the maps are turned into a copy, 54 MiB here, as for
the other solvers.

`mr.FixedPoint` does the same, each part to a fixed point of its own, with a tolerance that
makes all of them together as far off as one. Only one step is recorded, so the parts are
always kept, and the states that Anderson acceleration mixes are those of one part. ADMM with
one layer of a network over planes, 128^3, 8 coils, one core beside other work, forward and
backward:

| | whole image | parts |
|---|---|---|
| as it is, 9 and 10 steps | 11.8 s, 134 MiB | 8.8 s, 116 MiB |
| Anderson, 4 states, 6 and 8 steps | 8.2 s, 295 MiB | 6.5 to 7.9 s, 131 MiB |

## Order

1. Taking apart the solve inside ADMM and in the unrolled steps. Done.
2. The list in C++, and passes 2 and 3 for unrolled networks. Done. Next `mr.fista` and
   `mr.admm` as lists; then `_layout.py` and `_places.py` go.
3. Passes 4 and 5. Done as rules in C++ (`schedules.h`, `budget.h`, `slabs.h`), since a
   search would gain a hundredth.
4. The network's peak and its recorded patches among the choices of pass 5.
