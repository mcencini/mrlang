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
| axis order, solves taken apart | `_layout.py`, `_places.py` | Python |
| slabs, what waits in host memory | `_stream.py`, `slabs.h` | C++, asked by Python |
| the Toeplitz function's schedule | `_schedules.py`, `schedules.h` | C++, asked by Python |
| which patches of a network stay recorded | `_keeping.py` | Python |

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

## What it gains

| part | time | memory |
|---|---|---|
| linear solves taken apart beside a prior that looks along the readout | to be measured; a whole CG gained 20 % on the A40 | two images less at most, and the operator's scratch |
| function, network and solver under one budget | 43.0 to 39.6 s in the case above; the rest needs a better schedule | stays within the budget |
| a solve's gradient taken apart | as the first row, once more on the way back | the same |
| FISTA steps between networks | nothing: one product a step | nothing |
| non-Cartesian volumes | nothing from taking apart: every axis is coupled | nothing |
| planner in C++ | fractions of a millisecond a call | nothing; it is structure |

A network remains PyTorch's: its convolutions cannot be beaten by fusing
(`networks.md`), so the plan treats it as one operation with a peak and a time.

## Order

1. Taking apart the solve inside ADMM, on what there is, to measure the first row.
2. The list in C++ (solver thread), then passes 2 and 3 on it. `_layout.py` and
   `_places.py` go.
3. Passes 4 and 5, with the function's schedule as one of the choices. `_schedules.py`
   and the choices of `_stream.py` go.
4. The network's peak and its recorded patches among the choices of pass 5.
