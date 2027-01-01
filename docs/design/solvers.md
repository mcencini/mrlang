# Solvers: C++ loops, steps, gradients

## Four ways to use one algorithm

| | What it is | Its gradient |
|---|---|---|
| `mr.cg`, `mr.fista`, `mr.admm` | the whole loop, in C++ | implicit: that of the converged solution, by one more run of the same solver; no iterates stored |
| `mr.ISTBlock`, `mr.FISTABlock`, `mr.ADMMBlock`, `mr.PRIDUBlock`, or a `mr.ProximalBlock` of one's own | one step in C++, a PyTorch module | of the step as written, through every step taken; the linear system inside an ADMM step is still implicit |
| `mr.FixedPoint(block)` | a step repeated until nothing moves (deep equilibrium), any prior, networks included | implicit: that of the fixed point, by the gradient of one step repeated |
| the operators and `prior.prox` | compiled pieces for a loop of one's own | the adjoint for an operator; the proximal step's own derivative |

The implicit gradient assumes convergence. After 80 ADMM iterations on a small
trajectory problem it was 2 % off, after 400 it was 0.07 % off. An unrolled
network with a few fixed iterations needs the steps.

Gradients reach the data, the regularization weights, a denoiser's parameters,
and what an operator was built from: coil maps, sampling and density weights, a
subspace basis, a convolution kernel, a trajectory. Forward mode works
everywhere backward mode does. Second derivatives through a solver raise an
error.

## Implicit rules

With `N` the normal operator and `D` the derivative of a proximal step `P` at
the solution:

- `cg`: `dx = (N + lam)^-1 (db - dN x - dlam x)`.
- `fista`: `x = P(x - s (N x - b))`, so `dx = D (dx - s (N dx - db))`: FISTA
  again, with `D` in the place of `P`.
- `admm`: likewise, with `D_j` in the place of each `P_j`. The gradient of prox
  `j`'s value is `rho (G_j w + u_j)` for the final `w` and `u_j` of that run.

The adjoint of each is the same solve with `D^T`, and `D^T = D` for the proximal
step of a convex function.

**Random shifts** (wavelets, blocks). The solver approaches a fixed point of the
*mean* step over all shifts. At any one shift the image is no fixed point, and
`D (1 - s N)` there has eigenvalues above 1. Taking `D` at shift zero, as we did
first, gave gradients about right after 10 steps, their own size off after 40, and up
to 400 times off after 150, with either edges, for blocks as for wavelets, in FISTA as
in ADMM. So the linear solve draws a new shift for every step too, from a generator of
its own, and is a stochastic iteration as the solve itself is. FISTA's momentum then
starts again whenever the image moves by less in ten steps than in the ten before them
(the speed restart of Su, Boyd and Candès, JMLR 17, 2016, section 5). They compare two
single steps. With drawn shifts chance alone makes every second step shorter than the one
before, so at first our momentum was given up every five steps or so, and gradients after
80 to 150 steps had come only about half the way: 0.66 of their size off where 0.15 is
possible. Without any restart the momentum adds up the noise of the shifts, 0.88 at the
worst. Over 312 random solves of 40 to 150 steps, the distance to the written-out
gradient, median / 90 % / largest: single steps 0.20 / 0.42 / 0.66, no restart
0.15 / 0.35 / 0.88, windows of five 0.17 / 0.33 / 0.48, of ten 0.16 / 0.32 / 0.48.
The error is that between two unrolled runs with other shifts, 0.1 to 0.5 of the
gradient after 40 to 150 steps of an undersampled image. Who needs an exact derivative
of the program takes `randshift=False` or an unrolled network.

**`D` in C++.** For wavelets, both kinds of blocks and averages of them (`priors.Slope`)
the solver takes `D` or its transpose at the solution itself, by the functions that the
layers use for their gradients (`prox_back`), with the solver's random shifts: nothing
is recorded and no step goes through Python. For a wavelet on a card, the two coefficient
arrays of the derivative suffice: while the point is transformed, the other one holds
the intermediate low bands, so the point stays exactly the same for every application
of `D`. A gradient of 40 steps then takes about as
long as its solve. 384 x 384, eight coils, one CPU core, gradient by PyTorch's record of
the step / by C++ / the solve, in ms: wavelets in FISTA 592 / 349 / 305, in ADMM
1490 / 1164 / 1114; blocks 374 / 300 / 257 and 1271 / 1051 / 1116. A step of the user's
own, or one on real or double numbers, is still recorded once for each step.

**A solve that does not converge** is an error, not a wrong gradient. Where a step is
not known to be that of a convex function (mirrored edges, blocks cut at an edge, a
function of the user's) or its shifts are drawn, what is left of the linear system is
computed at the end, for one product with `N` more. FISTA tries once more without
momentum, then a `RuntimeError` says what to change. In 487 random solves with right
gradients at most 4.4 times the right-hand side was left with shifts; the limit is 10
there and 2 elsewhere (`LEFT`).

Whether it converged is seen by one more step at the end. A proximal step on its own
(`_loops.applied`) is a list of one operation, so it runs the solve's kernels in the array
it is given. Through PyTorch that check held 11 images where the run before it holds 4:
40 FISTA steps with a drawn 3-D wavelet at 128^3 took 14.2 images for the gradient, now 5.4.

## Steps as layers

A block writes its iteration once, as operations on a *tape* (`_tape.py`). This is
the whole of `mr.ISTBlock`'s:

```python
def iterate(self, t, s):
    tau = self._tau(s, s.k)
    z = t.prox(self.prior_at(0, s.k), s.x, tau)
    return {"x": t.sum((1.0, z), (-tau, t.normal(z)), (tau, s.b))}
```

The tape hands them to C++ one by one. `runtime/common/list.h` keeps them as a plain
list of operations on numbered arrays, makes its transpose, joins passes and gives the
arrays their memory; `runtime/layers.h` runs the result. An operator is only a number
in the list: what is inside it is the business of the compiler's rules. Each operation
also says along which axes of the image it looks at neighbours (`across`), which the
planning of a whole solve needs. In short:

- A combination that only one other operation reads becomes part of that one, so
  `(-tau, N z) + (tau, b) + z` is one pass over the arrays. In ADMM the
  relaxation, the dual, the shrinkage and the new dual are one pass too.
- A shrinkage of finite differences that nobody else needs is no array (`Thin` in
  `runtime/common/list.h`). Its readers form it from `w = z + u` and one real number an
  entry of the image, as in `mr.admm`: the differences' adjoint of `2 z - w`, the sweep of
  a field and the new `w` are the passes of `runtime/common/differences.h`. Forward only,
  since a gradient reads `z`. Eight steps of 5 linear ones at 128^3, 4 coils, four CPU
  cores: total variation 2026 to 1882 ms and 259 to 172 MiB, the generalized one 2811 to
  2355 ms and 643 to 324 MiB. In loops of at most 200 turns (next section) of which only
  the image is wanted, `w` itself is in half precision, as in `mr.admm`
  (`Compiled::rough`): 131 and 243 MiB in the same time, the image as far off as there.
- The gradient is the transposed list, made once from the same description: an
  operator becomes its adjoint, a combination hands its gradient to every array in
  it, a solve becomes a solve, a shrinkage its derivative. Nobody writes a
  backward pass for a new solver.
- PyTorch sees one node per step, or one for all of a small network ("Many steps"). It
  keeps only what the transposed list reads.
  A learned scalar's gradient is a sum of inner products of one array with several
  of the step's: the step then keeps their sum, one array. For ADMM around a network
  a learned `rho` keeps `z - u - x`, a learned `alpha` keeps `x - z`, beside what the
  network keeps itself. A block says that terms share a scalar with a coefficient
  such as `(-1.0, rho)`.
  The derivative of a shrinkage is read off its result, so a step with an L1 norm
  keeps one image, one with an L2 norm none.
- ADMM's state carries `b - (N + rho K) x`, so a solve starts from the residual the
  last one ended with: one `A.N` fewer per step, for one more array, as in
  `mr.admm`. Not with a `rho` per iteration.
- Arrays inside a step share memory once the last operation that reads them is over.
- A network, or a prior that C++ does not know, ends the list where a gradient is
  recorded. It runs in PyTorch between two lists, each still in one piece. Where none is,
  the list calls it (next section).
- Where a gradient reaches what an operator is made of (learned coil maps), that
  operator runs on its own between two lists as well. Under forward mode or
  `torch.func`, and with `block.native = False`, PyTorch runs every operation. The
  tests compare the two.

`block.operations(state, A.N)` lists what a step does without doing it:

```
%1 = prox TotalVariation(...)(w[0])
%2 = combine(2 %1, -1 w[0])
%3 = operator Gradient.H((2, 24, 24) -> (24, 24))(%2)
x', %4 = solve LinearSolve(...)(e, 0.5 %3, x, e, b)
e' = combine(%4, -0.5 %3)
%5 = operator Gradient((24, 24) -> (2, 24, 24))(x')
w[0]' = combine(1.6 %5, -1.6 %1, w[0])
```

Eight steps at 64^3 with 4 coils on the CPU, 4 threads (`bench/layers.py`; `A.N`
takes 2.4 ms), against the same steps with every operation done by PyTorch.
Training is forward and backward; the images are those kept for the gradient, per
step:

| | PyTorch: forward | training | images | C++: forward | training | images |
|---|---|---|---|---|---|---|
| IST, L1 | 32 ms | 65 ms | 2.7 | 36 ms | 61 ms | 1.2 |
| FISTA, L1 | 27 | 67 | 2.7 | 26 | 48 | 1.2 |
| ADMM, L1 | 138 | 277 | 2.6 | 130 | 244 to 369 | 1.2 |
| ADMM, total variation | 737 | 955 | 4.6 | 154 | 312 | 3.2 |
| PRIDU, total variation | 479 | 655 | 4.1 | 56 | 107 | 2.8 |

Times of repeated runs differ by up to a third on this machine. IST and ADMM with an
L1 norm are mostly `A.N` and conjugate gradients, which were in C++ before, so
there the gain is memory. A step costs about 80 us of Python, whatever its size, and
its lists take 1 to 3 ms to make for a new operator.

Small images, where the host sets the time: `bench/layers.py cuda 96` and `cuda 192` on
an A40 (23f5f443), training eight steps, ms and MiB:

| | PyTorch | | C++ | |
|---|---|---|---|---|
| 96^3, 4 coils: IST, L1 | 19.2 | 167 | 15.0 | 85 |
| FISTA, L1 | 19.9 | 173 | 15.7 | 85 |
| ADMM, total variation | 137 | 318 | 88 | 224 |
| ADMM, generalized | 812 | 932 | 128 | 416 |
| 384^2, 8 coils: IST, L1 | 7.4 | 28 | 6.9 | 15 |
| FISTA, L1 | 8.0 | 30 | 7.2 | 15 |
| ADMM, total variation | 43.8 | 43 | 26.3 | 28 |
| 192^2, 8 coils: IST, L1 | 5.4 | 6.9 | 5.9 | 3.5 |
| FISTA, L1 | 6.0 | 7.2 | 6.8 | 3.5 |
| ADMM, total variation | 24.0 | 10.3 | 9.9 | 6.8 |

IST and FISTA took 23.5 and 27.6 ms at 96^3 before, for three things the host did at
every layer: PyTorch's table of all memory statistics, for two of its numbers; a wait
for the card to read a step size (`read_once` in `_blocks.py`); a new plan of slabs and
of lists. At 384^2 a fourth took IST from 8.6 to 6.9 ms: the line kernels were
started through Python, 17 times a step, and now by the lists themselves
(`runtime/common/lines.h`). At 192^2 the card works for 0.7 of the 5.9 ms; the rest is
the layers' Python, once a layer in each direction.

On an A40, `bench/layers.py cuda 192`, eight steps; the two ADMM rows with
differences at 192^3 at 99ad8ee, the rest at be7d988 and the same since; training is milliseconds
and the peak on the card beside what was held before:

| | PyTorch: forward | training | peak | C++: forward | training | peak |
|---|---|---|---|---|---|---|
| 384^2, 8 coils: IST, L1 | 2.7 ms | 6.9 ms | 28 MiB | 2.6 ms | 5.4 ms | 15 MiB |
| FISTA, L1 | 2.8 | 7.2 | 30 | 3.2 | 5.7 | 15 |
| ADMM, L1 | 25.4 | 53.8 | 31 | 14.2 | 26.8 | 16 |
| ADMM, total variation | 20.4 | 48.4 | 43 | 14.2 | 27.3 | 28 |
| ADMM, total generalized variation | 31.7 | 105 | 102 | 16.3 | 31.6 | 72 |
| PRIDU, total variation | 3.2 | 9.5 | 48 | 3.0 | 6.8 | 33 |
| PRIDU, total generalized variation | 8.2 | 30.8 | 103 | 3.7 | 8.6 | 71 |
| 192^3, 4 coils: IST, L1 | 75.5 | 152 | 1325 | 62.6 | 129 | 298 |
| FISTA, L1 | 81.4 | 162 | 1379 | 65.4 | 134 | 352 |
| ADMM, L1 | 482 | 848 | 1433 | 343 | 684 | 460 |
| ADMM, total variation | 596 | 1076 | 2540 | 347 | 737 | 1054 |
| ADMM, total generalized variation | 1660 | 6493 | 7455 | 429 | 1079 | 3322 |
| PRIDU, total variation | 121 | 267 | 2783 | 86.8 | 206 | 1161 |
| PRIDU, total generalized variation | 443 | 1878 | 7292 | 152 | 408 | 2836 |

Without half precision (`MRLANG_HALVES=0`) the memory of the C++ steps at 192^3 is 26 to
242 MiB larger, and no training step is faster.

At 192^3 the images kept for the gradient wait in host memory (`_stream.aside`), which
is most of the smaller peak. Where the card has 16 times an image free the copies have a
stream of their own, and what a step kept comes back while the step after it is
transposed (`_stream.Early`). With less room they take turns with the kernels, which
holds one image less; training at 192^3 then takes longer:

| | IST | FISTA | ADMM, L1 | TV | TGV | PRIDU, TV | TGV |
|---|---|---|---|---|---|---|---|
| in turns | 158 ms, 270 MiB | 163, 324 | 716, 432 | 829, 972 | 1408, 3078 | 286, 1080 | 644, 2592 |
| a stream of their own | 131 ms, 324 MiB | 134, 378 | 682, 486 | 750, 1134 | 1188, 3564 | 208, 1242 | 446, 3078 |

At 96^3 IST and FISTA still train slower in C++ than in PyTorch (22 against 19 to 20 ms)
with half the memory (87 against 168 MiB).

On 2-D images IST and FISTA were slower in C++, by up to 0.2 ms a step in training:
every call of a network made its lists again, which took longer than its steps. For
images of up to 2^18 entries the normal operator now keeps them (`_shared` in
`_tape.py`), one set for each budget of memory; larger ones are planned in each run,
because there the memory that is free decides. What a training step costs beside the
kernels, on the CPU (16^2, one coil, one thread, one linear step in ADMM):

| | before | now | every operation in PyTorch |
|---|---|---|---|
| IST, L1 | 269 us | 155 to 168 us | 150 to 178 us |
| FISTA, L1 | 337 | 172 to 177 | 170 to 249 |
| ADMM, total variation | 882 | 274 to 362 | 960 to 1253 |
| ADMM, total generalized variation | 1039 | 486 to 618 | 2901 to 3263 |

Making the lists of a new operator, in C++ since December 25 and in Python before, with
the gradient's (16 x 12 x 10, CPU): FISTA 3.5 to 2.5 ms, ADMM with total variation 4.6 to
3.0, with total generalized variation 6.4 to 3.6. What is left is the description of the
operators themselves, still in Python. The lists are the same ones, operation by
operation and array by array, so time and memory of a step are too.

Not done, as it saves nothing measurable: keeping the gradient step of IST and FISTA
unformed between iterations, to fuse it with the next shrinkage. On the CPU that
is 0.3 % of a step at 128^3 with 8 coils and nothing at 256^2; all vector passes
together are about 6 % of a step there.

### Wavelets and low rank

The step of `priors.Wavelet` and `priors.LocallyLowRank` is one operation of the list
(`STEP`), and so is the transpose of its derivative (`BACK`, `prox_back` in
`runtime/solvers.h`). For a wavelet that is the analysis with the filters of the inverse,
the derivative of the shrinkage at the coefficients, and the adjoint of the transform: with
mirrored edges the inverse is not the adjoint. For low rank it is the derivative that was
compiled before (`runtime/low_rank.h`). The layer keeps the step's argument, one image, and
the random shift that was drawn. A window smaller than its block stays with PyTorch.

Before, PyTorch ran the step and its gradient, and cut every layer into several lists.
Training eight steps with a learned weight, 32 x 192 x 192, 4 coils, 4 CPU cores, forward and
backward; memory is the peak beside the operator and the data:

| | before | now |
|---|---|---|
| IST, wavelet | 445 + 654 ms, 275 MiB | 221 + 284 ms, 137 MiB |
| ADMM, wavelet | 752 + 926 ms, 320 MiB | 558 + 607 ms, 218 MiB |
| IST, low rank | 286 + 386 ms, 131 MiB | 298 + 369 ms, 130 MiB |
| ADMM, low rank | 608 + 707 ms, 191 MiB | 599 + 661 ms, 199 MiB |

The same operation serves the gradient of `mr.FixedPoint`, whose loop then stays in C++.

### Many steps

Steps whose arrays nobody sees in between are one loop in C++ (`src/mrlang/_turns.py`):
`mr.Unrolled` without a gradient, `mr.FixedPoint`, `mr.pridu`, and `mr.admm` where an
infimal convolution makes it run as steps. The steps are described ahead with the
scalars of each, a momentum or a `rho` that changes; as soon as one is the same as the
last with the same settings, it stands for all that follow. Steps with the same list of
operations run as that list again and again, after which its arrays change places.
A block of one's own, or a prior that may keep the arrays it is given, keeps them apart.
The results are the same numbers, bit by
bit. 16 x 160 x 160 with 8 coils on four CPU cores: 30 steps of `mr.pridu` 410 to 355 ms,
until nothing moves 1177 to 416 ms, 20 of ADMM with total variation 370 to 342 ms.

A denoiser is called from inside the loop, as `mr.admm` does it (`Called` in
`runtime/common/ops.h`): the list has the proximal step as an operation, and which prior
takes it in which step is told to the run, so one list serves priors that change from step
to step. While the network runs it may use the memory of all arrays that hold nothing just
then, by the list's own plan (`Compiled::unused`). Before, every call ended one loop and
began another, with its arrays, scalars and a wait for the card: six steps of ADMM took 11
runs of the C++ code for each part of the image, now 2. The images are the same bit by
bit. On four CPU cores, 96^3 and 8 coils, a step takes the same 200 ms, 32 places at a
time in 33 MiB (39 before) and FISTA in 20 (33).

A network that is trained is one list as well, and one node of PyTorch's graph, where its
images are small (`_turns.joined`): up to 32 steps of IST or FISTA, images below 32 MiB,
no network among the priors. Only the description of the steps is joined; what is kept
for the gradient is the same. ADMM stays step by step, since a list has at most one
linear solve, and so do large images, which wait in half precision or in host memory
between the steps. Training eight steps of IST with four coils on one CPU core, one
list, step by step and in PyTorch: 32^2 1.95, 3.3 and 2.7 ms, 192^2 17, 23 and 29 ms,
768^2 414, 455 and 600 ms; at 256^2 and 512^2 a peak of 21.5, 21.5 and 34.5 images.
A run is then two calls of the C++ code, forward and back, so a faster way than `ctypes`
to make them would save some microseconds.

## Deep equilibrium

`mr.FixedPoint(block)` runs a block until its state stops changing, without
recording. For the gradient it records one step `s' = f(s, p)` from there and
solves `v = g + (df/ds)^T v` by repeating the gradient of that step. So the
memory does not grow with the number of steps, and the gradient does not depend on
how the point was reached: that of `rho` is zero. `anderson=5` mixes the last five
states, which took a third of the steps on small problems with IST and
half as many with ADMM and total variation. Around a small network that does not expand
(32^3, 4 coils, `tol` 1e-4) 33 steps forward and 42 of the gradient became 17 and 21 with
`anderson=3`, and 15 and 15 with 5. It keeps ten arrays, of ADMM only `z + u` and what
that was off by: the image and the residual are those of the last step. The mixing is a
part of the loop in C++ (`mix` in `runtime/layers.h`), networks included. On a card large arrays of older steps stay in page-locked
host memory, where the passes read them, so the card holds one array more than without.

While a step of the gradient solves its linear system, three large images wait in host
memory on a card: the sum so far, the gradient of the loss, and what the network saw. The
last term is handed to the step, which uses its memory. What is left on the card is what
the solve itself needs and the caller's own arrays.

ADMM's solves start from the previous image on the way forward and get better by
themselves. Those of the gradient start from zero each time, so `FixedPoint`
gives them up to 200 CG steps and a tolerance ten times below its own, but not below
what the numbers can hold.

What makes a whole run lean and fast:

- **The gradient is a sum of ever smaller parts** (`_summed`). The transposed step is
  linear, so it is applied to what the last step added, not to all of `v`. A linear
  solve then needs fewer digits each time, relative to its right side, and no older
  `v` is kept to compare with. Where the step is one list, without a network, the sum
  is made in C++, by the transposed list again and again (`Step::adjoint` in
  `runtime/common/list.h`): each turn sets the tolerance of the next one's solve.
- **Only the last pass makes the gradients of weights.** The others ask for those of
  the state alone. PyTorch does not tell a function written in Python which gradients
  are asked for this time, so `_autograd.images_only` does.
- **ADMM says itself how far a step went** (`moved` on the tape). All its state follows
  from `z + u`, which moves by `alpha (image - z)`, and both are at hand within the
  step. So no state is kept to compare with, and a step works in the arrays of the
  last one, as in `mr.Unrolled`. It stops when `z + u` moves by less than `tol` of its
  norm; other blocks compare all arrays of two states, `anderson` those that it mixes. In C++ the two
  norms are numbers of the list (`Step::measure`).
- **ADMM's state is `w = z + u` alone, also of a network** (`ADMMBlock.settled`). A step
  then begins with the network, `z = D(w)` and `u = w - z`, and ends with the new `w`:
  the same fixed point with the same work. The sum `v` and its last part are one image
  each then, not two, and the gradient's list runs half as often.
- **The recorded step is held by its place in PyTorch's graph**, not by its arrays.

With a UNet at 96^3, rank 4, on the CPU the peak above operator and data went from 12.7
to 9.7 images in the forward run and from 19.8 to 11.8 in the backward one.

A prior's random shifts are left out, as there is no fixed point with them.

A `mr.Batch` of scans is solved one scan after another, each to its own fixed point.

**A solve that never meets its tolerance** gives the right image, only late, so comparing
images does not find it. The module counts the solves inside others and their steps
(`Solves` in runtime/solvers.h, `_native.solves`): how many, all their steps, the most of
one, and how many ended at the limit of their steps. `test_solves.py` asks that none does,
for `cg`, `admm`, unrolled and deep equilibrium networks and their gradients, whole and a
few places at a time; `bench_whole.py` prints the counts. Over 1200 other tests, the
solves that end at their limit were given few steps on purpose, but for one kind: where
the right side's entries are below about 1e-11, their squares leave the range of float32
sums on a CPU, and conjugate gradients take all their steps for the last digits.

## Partial Fourier

The mask of the encoding says which lines were taken. What stands in for the others
is a constraint on the image, and there are three ways to give it.

- **In the encoding.** `mr.Sense(..., phase=p)`, or any encoding `@ mr.RealImage(p)`,
  has a real image as its unknown, and `p` as the known phase. Every solver and prior
  works on it. In a whole solve the phase goes into the solver's copy of the maps
  (`_layout.py`).
  A CG step at the EPI sizes costs 7 to 11 % more than without it on four cores, and
  3 % more on an A40.
- **As projections.** `mr.pocs(A.N, b, projections)` goes round the projections and
  the data, as BART's `pocs` does. `P @ P.H` with `P = mr.RealImage(p)` is the
  projection for a known phase, and a prior is one through its proximal step.
  `mr.POCSBlock` is one sweep, for networks. With maps of unit root sum of squares
  this is POCSENSE, without ever holding the coils' k-space: consistency with the
  data is `x - A^H A x + b` in the image.
- **As a filter.** `mrlang.tools.homodyne` weights k-space once, on images that are
  already unfolded. `mrlang.tools.partial_fourier_phase` gives the phase that the
  other two need, from the lines acquired on both sides of the centre.

`mr.pocs` runs in the solve's own order of the axes, a few places along the readout at
a time where the projections work voxel by voxel or within a plane (`_places.py`), and
with short transforms where the pattern is regular. Per sweep, 12 coils, 4 cores, 20
sweeps, an irregular pattern of partial Fourier lines, before and with this:

| | Before | Now |
|---|---|---|
| 32 x 432 x 496 | 689 ms, 263 to 321 MiB | 137 ms, 54 to 69 MiB |
| 40 x 270 x 310 | 309 ms, 129 to 154 MiB | 99 ms, 28 to 31 MiB |

BART's robust consistency, which lets noisy samples move, is left out.

Samples taken on the gradient's ramps are not a constraint. `mr.RampResampling` is a
linear operator along the readout, from bartorch's `RampResampling`: applied to the
data it gives samples on the grid, and with the two sets of positions exchanged it is
the encoding of the samples as they were taken. Lines read in opposite directions
have their own positions, hence an operator each.

## The native module

`runtime/solvers.h` has the loops, and `runtime/common/passes.h` the vector passes
they consist of, each written once. `runtime/cpu/solvers.cpp` and
`runtime/cuda/solvers.cu` are backends: one template each that runs any pass.
What follows one another is merged into one pass over memory.

Steps on groups of entries that share a magnitude have a rule of their own
(`runtime/common/joint.h`). A step says what it adds up over a group, what factors it makes of
the sums and what they do to each entry; the backends say once how groups are walked, a run of
them at a time on a processor and a thread for each on a card. Thresholds in place, into two
arrays or as factors alone, with a weight for every place, for pairs of real numbers, projections
onto a ball, and the derivatives of all of these at a point are such steps, so another one of
this kind is a few lines and no kernel.

### One list for solvers and steps

`mr.cg`, `mr.fista` (with POGM), `mr.admm`, their gradients and the steps of an unrolled
network are the same thing to C++: a list of operations on numbered arrays
(`runtime/common/list.h`), of which passes are joined and which then get their places in
memory, and which `layer` in `runtime/layers.h` runs as often as asked. ADMM's list is
that of `ADMMBlock` (`src/mrlang/_splits.py`), so a rule for one serves the other.
The front-end now shares the same layout entry points for CG, FISTA, ADMM,
POCS and unrolled steps: `_layout.solved` chooses the order of the axes,
`_places.first` separates independent images, and `_each.over` applies
the solve to its places or frames. These are the existing front-end
operations; moving their application into a pass on the C++ list is still
Part 2 of the roadmap. A solver adds:

- `When`: operations that run only in some turns, such as the first, all but the last,
  every tenth, or those that change `rho`. All turns of a solve are one list; numbers that
  differ between turns (`_tape.Moving`) are never folded into it as constants.
- A schedule, in C++, of the numbers of every turn and of when to stop: momentum and its
  restarts (`runtime/common/schedule.h`), ADMM's residuals and what they make of `rho`.
- A given start. What an iteration leaves behind is `w`, the image and the residual, so for
  a start the list runs once without its solve.
- Memory across the solve. An array that is cheaper to form again than to keep is formed
  twice, before and after it, and those that no solve needs lie over its search
  direction and product (`Compiled`, `below`). So do the coefficients of a wavelet.

A shrinkage and its derivative at a point take the same passes (`Shared`, `Leaning` in
`runtime/common/differences.h`), and with a real image in pairs of numbers each number has
its own magnitude.

Against ADMM's own loop, which this replaced, 13 priors and 2900 solves on a processor: the
images agree to 1.3e-6, with finite differences in half precision to 3.4e-4. Times of 96^3
with 4 coils are level, and the peaks are equal, but for total variation beside
another prior, or with a `rho` for every iteration: half an image more, of 6.5 and 5.5.

### What a solve holds

BART's `admm.c` and bartorch's `ADMMBlock` hold the split `z` and the scaled dual
`u` of every prior, and take more arrays for the time of a step. Where the proximal
step takes a few operations an entry, `mr.admm` holds only what that step was
applied to, `w = z + u`, and forms `z = prox(w)` and `u = w - z` where they are read:

| step | with `w` alone |
|---|---|
| right-hand side | `b + rho G^H (2 prox(w) - w)` |
| relaxed `G x`, its dual, the next `w` | `w += alpha (G x - prox(w))` |
| another `rho` | `w = z + (rho / rho') (w - z)` |

This holds for `L1`, `L2`, `NonNegative` and `TotalVariation`. For total variation
the finite differences are part of these passes, and of conjugate gradients' own
(`runtime/common/differences.h`), so neither `G x` nor `G^H z` nor `G^H G p` has an
array. In 3-D that is 8 images (x, b, the residual, two for the linear solve, three
for `w`) where it was 12. It also needs no kernel for the image's shape.
Wavelets, low rank, networks and runs that compute residuals keep `z` and `u`.

`mr.ADMMBlock` hands on `w` too, for every prior whose proximal step C++ knows, and
its step begins with that proximal step instead of ending with it. The backward pass
then has one array a prior between steps as well. The state says which prior and `rho`
made each `w`, so the next step may be another block, with a weight and a `rho` of its
own; `e = b - (N + rho G^H G) x` is brought to the new `rho` with one `G^H G`.

The solve for a gradient runs with the derivative of the shrinkage, `m w + e p` at a
point `p`, in the same form. Forward and backward through total variation at 96^3
with 8 coils the peak fell from 204 to 151 MiB.

### Half precision for the splits of total variation

ADMM reads and writes `w = z + u` once an iteration and computes nothing in it, and it is
the largest thing it holds: one image a direction for total variation, nine in 3-D for the
generalized one. In a solve that nobody differentiates, of at most 200 iterations, it is
held in half precision (`runtime/common/halves.h`), in units of an eighth of the image's
root mean square; the passes compute in single precision as before. 128^3, 4 coils, 4 cores,
8 iterations, memory beside the data:

| | single | half | image differs by |
|---|---|---|---|
| total variation | 619 ms, 98 MiB | 642 ms, 74 MiB | 1.5e-5 |
| generalized | 1130 ms, 257 MiB | 1049 ms, 185 MiB | 1.4e-5 |

After 100 iterations the image differs by 3e-5 to 1e-4. With bfloat16 it was ten times
that. In directions that the data hardly see the differences add up: after 1500 iterations
on random data they reached 4e-3, so longer solves stay in single precision. So does an L1
norm on the image itself, where one array is one image, its errors are the image's, and
nothing was gained in time. `MRLANG_HALVES=0` turns it off.

On an A40 at be7d988, an iteration and the memory beside the data (`bench/solves.py`):

| | single | half |
|---|---|---|
| total variation, 192^3, 8 coils | 155 ms, 384 MiB | 155 ms, 324 MiB |
| generalized, 192^3, 8 coils | 168 ms, 870 MiB | 162 ms, 628 MiB |
| total variation, 256^3, 4 coils | 193 ms, 912 MiB | 191 ms, 720 MiB |
| generalized, 256^3, 4 coils | 232 ms, 2064 MiB | 222 ms, 1728 MiB |

The conversion is written with integers, because GCC 12 and 13 make no vector code of
`_Float16` (three times slower). Two more things kept these passes from being vector code at
all, before halves too: a reduction over an array in the loop, and loops over the axes that
GCC did not unroll in time (`entries` in `runtime/cpu/solvers.cpp`, `MRLANG_UNROLL`). 96^3,
4 cores: the last step of a generalized split 9.9 to 5.2 ms, a sweep over its field 10.4 to
7.8 ms.

What a step of an unrolled network keeps for its gradient is in halves too, from 32 MiB on
and where nobody else holds the array (`_lighter` in `_tape.py`): it is the point that the
proximal step was applied to, or a direction, and a gradient there is no more exact than the
image. On a card such an array waits in host memory, and half as much crosses. Eight steps
with 5 cg iterations, 4 coils, 4 cores, one gradient; "learned" with the weights and steps
learned, "data" with the gradient of the data alone:

| | single | half |
|---|---|---|
| total variation, 128^3, learned | 3937 ms, 1493 MiB | 4056 ms, 1165 MiB |
| the same, data | 3768 ms, 739 MiB | 3718 ms, 556 MiB |
| generalized, 96^3, learned | 2381 ms, 1379 MiB | 2444 ms, 1055 MiB |
| the same, data | 2092 ms, 767 MiB | 2261 ms, 617 MiB |

The conversion is one pass, as every 256 entries have a unit of their own (`Stored`): it
takes no longer than a copy. The gradients by the learned numbers change by 1e-5 to
2e-4, those by the data by 8e-4: at an entry whose magnitude is just at the threshold the
derivative jumps.

### What still comes back to Python

`mr.solver_plan` says for a solve what in its loop is Python code. One CPU core, 32 x 32,
4 coils, us a step:

| | in Python | in C++ |
|---|---|---|
| FISTA, wavelets of normalized images | 183 | 30 |
| ADMM, infimal convolution | 1160 to 1960 | 126 |
| conjugate gradients, 20 images with a mask each | 390 | 200 |
| the same, 50 images | 1150 | 550 |
| the same, 20 images of 128 x 128, 8 coils | 9.9 ms | 7.8 ms |

A series whose images have different operators is one list of steps, each of which reads
and writes from its place on (`Step::begin`), where the parts lie one behind the other in
memory.

On CPUs and cards the solver binds these moves to numbered buffers once
per program. On a card the moves run on the caller's stream. No extra
image is made for Python.

- `Permute`, `Extract` and its zero-extending adjoint, and shifts with
  periodic or zero boundaries use the existing solver copies in single
  and double precision. Adjacent axes collapse only where their strides
  permit the same flattening in both arrays. Up to four resulting axes
  fit the native move. The native call extension checks shapes, strides,
  extraction bounds and byte counts before packing the shared
  `SolverCopy` descriptor. A zero-padded shift by the entire axis
  uses the existing zero fill alone, so even a dropped NaN leaves zero.
  Mirror boundaries and larger uncollapsed ranks keep their host paths.
- `Sampled` and its adjoint use the sampling module for complex64
  data with 32-bit indices. Repeated positions add up, including with a
  complex temporal basis. The program holds the table, weights and basis
  while the native loop runs. An adjoint clears the reused output before
  scattering, even on a later iteration.

With matching `call`, `solvers`, `solvers64` and `sampled` modules, check
these moves against independent solutions with
`python -m pytest -q src/tests/test_solver_copies.py src/tests/test_solver_sampled.py`.
The tests forbid calls back into the corresponding Python products.
`src/tests/test_solver_kernels_on_host.py::test_bound_moves` checks the
card entry points by running them on a CPU, including the stream argument.

For FISTA, ADMM and Adam, `Box` with two fixed tensor bounds reads their
strides over the real components, including the last axis of a complex
unknown. Each bound stays in its own storage. The step borrows the two
views for the solve, so their storage and layout must stay valid for its
duration. The solver handles up to nine real axes, in the same precision
and on the same device as the unknown. In a list of Adam unknowns only
those with a gradient are projected. See `src/tests/test_solver_tensor_bounds.py`.

The inner solve of a frame-by-frame joint fit reuses the weights and
separable Fourier matrices of `SmoothMaps`. Alongside the real parameter
projection, the program applies one `Mix` per transformed axis. The
adjoint writes zero into the unused end of the last coefficient page.
`src/tests/test_solver_joint_maps.py` checks the full CG residual against
the original tensor contractions, including independent slices and a
case with no padding.

Calls back to Python remain for

- functions, networks and steps of one's own, trainable or unsupported tensor
  bounds, and balls with tensor-valued radii;
- gridding without its Toeplitz form, mirrored boundaries, unsupported
  layouts, and the moves above with older modules;
- custom smooth maps, a missing generated matrix orientation, other
  parameter projections and the separate coil-by-coil path of a joint fit;
- model linearization and binding each variable-size inner problem with
  `mr.Voxelwise`. The native list drives the recurrence and its terminal step.

### What a step does beside its products

Traced on an A40 (23f5f443), Cartesian lines, 8 coils, ms an iteration:

| | products | everything else | of which |
|---|---|---|---|
| FISTA, wavelets, 256^3 | 19.2, one | 3.7 | wavelets there and back 2.1, `z -= s (g - b)` 0.92, momentum 0.74 |
| ADMM, total variation, 192^3 | 51.8, five | 10.8 | conjugate gradients 6.5, the prior and its right-hand side 2.6 |

The products were still by lines there; by planes at 256^3 one takes about 11. The card
waits for the host 1 to 2 % of the time. The vector passes move their arrays at 545 to
580 GB/s, all that the memory has, so only fewer trips would help. What is left to join:

- the momentum in the last level of the wavelet, 4 arrays in place of 5: 0.35 ms;
- the gradient step in the product's last store, 3 arrays in place of 5: 0.45 ms. Or in
  the first level of the wavelet, but its coefficients then need an array of their own.
- In conjugate gradients nothing: with one pass for x, r and p the next one has to read r
  for the two inner products that this needs, 11 arrays either way.

Together 5 to 6 % of a FISTA step, for a change in every line kernel and in the wavelets.
Not built.

Built since: the gradient step, in the kernels that write their answer once, and with it a
proximal step that takes each entry by itself (`runtime/common/pointwise.h`: soft
thresholding of single entries, L2, non-negativity, bounds), an array less to read and one
less to write, 0.48 ms at 256^3 by count. Where the kernel has no such store, that is one
pass with the sum before it. On a processor, whose passes share their trips through the
cache, nothing is gained but for a volume of one coil (2.0 to 1.8 ms). Not timed on a card.

With optimized momentum, the native update (`LEAP`) also takes any such
proximal step as it writes the image. Its other output, for the momentum
of the next step, still uses the value before thresholding. Check both
the fused update and a joint prior that must stay separate with
`python -m pytest -q src/tests/test_native_solvers.py -k optimized_prox`.

For a gradient sum with a single output, composed launches on a card can
include the proximal step in the product. After the last coil, the store
of a complete image can replace the input with the step if all reads
of the product's input finished in earlier launches on the same stream.
The compiler checks that the last pass of every part in that launch reads
an intermediate, and that no work array borrows the input. A single-pass
product, fused planes, interleaved passes, split arrays, a partial output or
an additive call keep the separate step. Coupled proximal maps still run
after the product. Both the composed store and the optimized momentum
fusion on a card require `MRLANG_STEP_INSIDE=1` until device measurements
are available. Leave it unset for the baseline. This gate preserves the
existing behavior of the specialized line kernels and CPU loops.

Run `python -m pytest -q src/tests/test_composed.py -k composed_step` with
the lines and solver libraries built. The emulated and physical card tests
compare the stores against double-precision NumPy transforms for one coil
and for three with BF16 maps. The physical test also compares six FISTA
iterations with the separate passes (absolute and relative tolerances
`2e-5`). Device timing and register pressure remain to be measured.

With products by planes the same ADMM is about 46 ms an iteration: products 37, conjugate
gradients 6.2, the prior 2.3. A step of conjugate gradients moves 11 to 12 images at 0.10
ms each. Joining any two of its passes, or the prior's with the first of them, saves 1 to
2 % of an iteration at most. Not built either: what is left there is the product's.

FISTA from a zero start makes one product less than it has iterations: the first is of
zeros. This holds for the solves behind its gradients too, which start there.

`mr.Unrolled` leaves out that product too, and the first proximal step of a prior that
keeps an image of zeros as it is (`priors.THROUGH_ZERO`), in training twice: a tape knows
the arrays of a start from zero (`Native.zeros`) and makes no operation of them. Scalars
that only they were multiplied by still get their gradient, which is zero. Six steps
with a 3-D wavelet, 4 threads, a step of training: 489 to 418 ms at 128^3, 1055 to 864 ms
for a series of 8 volumes of 48 x 96^2, with 2 images less at the peak. Where all steps
would be one list, which may begin in half precision, a run without gradients stays as it
was: a list more takes 0.5 to 1.5 images.

### Residual tolerances across independent places

When a solve is split along an independent axis, the sum of the squared
residuals of the committed parts must meet the full relative tolerance.
For a part committing k of n places, with full right-hand-side norm B
and local norm b, ask for a relative tolerance of
`tol * sqrt(k/n) * B / b`. The shares k/n sum to one even when the last
part is widened backwards to reuse a fixed-size operator. The local
residual norm bounds the residual of the committed subset.

The native loop (`runtime/parts.h::Cut`) zero-fills the already solved
prefix of that final tile and only writes back its fresh suffix.
The Python fallback and recorded-part path (`_items.limit`) instead
solve the full overlap and overwrite it with the last result; the
preceding part then commits only its prefix. Both allocate by the
number of *committed*, not allocated, places. The full local right-hand
side norm remains the normalization; neither the requested tolerance
nor the fixed-width kernel is changed. Previously both loops allocated
a full-width tolerance share even to a partial contribution. In a
5-place solve at width 4 that allowed a sum of squared shares of 8/5.

### A stack of images

The normal operator of one image also solves for a stack of them (frames, repetitions). Where no prior
looks from one image to the next, every image is a problem of its own (`_places.images`): one after the
other, in the working memory of one, and if the solve goes a few places at a time, the coil maps of these
places are brought once for all images. A prior along the stack (`joint_axes=(0,)`, differences over
time) keeps it one problem, as do a monitor, residuals and, in ADMM, a derivative.

12 coils, 40 x 270 x 310, 3 x 2 with partial Fourier 6/8, 4 frames, 4 cores, ms a frame and MiB beside the
answer, as one problem and one by one:

| | as one | one by one |
|---|---|---|
| `cg`, 10 iterations (one by one before too, maps brought for every frame) | 468, 53 | 387, 27 |
| `fista`, L1, 10 iterations | 678, 359 | 427, 24 |
| `admm`, total variation, 4 x 5 iterations | 1456, 665 | 688, 29 |

FISTA and ADMM keep what a derivative needs only if one can be asked for (`_reaches`), and not whenever
PyTorch records, which is its default.

### A series from a file to a file

`mr.series` (`_files.py`) holds the data of the frame at hand and of the next one, and a few images. A thread
reads a frame ahead, another writes. `bench/series.py`, 12 coils, 4 cores, the file not in the system's cache, ms
a frame (calibration apart) and MiB at the peak, against reading all frames first:

| | frames | all at once | `mr.series` |
|---|---|---|---|
| 5 x 136 x 156, slice GRAPPA and GRAPPA | 300 | 6.6, 825 | 7.2, 6 |
| 4 x 240 x 240, `cg`, 10 iterations | 300 | 36, 7382 | 38, 73 |
| 40 x 270 x 310, `cg`, 10 iterations | 12 | 597, 4291 | 562, 937 |
| 40 x 270 x 310, GRAPPA | 12 | 209, 3984 | 156, 639 |

The memory is the same for 20 frames and for 300. Calibration takes 1.1 to 1.9 s, once.

### Priors across the frames of such a series

`mr.joint_series` (`_across.py`) is `mr.fista` or `mr.admm` on all frames together, where the images do not fit.
The encoding has to leave the places along the readout apart. If the prior does too (total variation or
sparsity in time), all frames of a few places are solved to the end, then the next. Blocks of locally low rank join
places, and with a random grid others in every iteration; but a block needs only its own places of the iteration
before. So one sweep along the readout does every iteration on every block as soon as that is there, which is
temporal blocking of stencils: what is held are the places between the first unfinished and the last brought. In less
memory the iterations are shared out over several sweeps, with FISTA's two vectors in a file between them.

`bench/joint_series.py`, 12 coils, 4 cores, 20 iterations (ADMM: with 3 of CG each), seconds from file to file and
MiB at the peak:

| | frames | images, MiB | all in memory | 1024 allowed | 256 | 64 |
|---|---|---|---|---|---|---|
| 4 x 240 x 240, low rank | 200 | 352 | 71.7, 2822 | 81.5, 739 | 80.8, 351 | 93.3, 210 |
| 4 x 240 x 240, total variation | 200 | 352 | 36.6, 2287 | 68.3, 156 | 66.6, 156 | 71.3, 77 |
| 5 x 136 x 156, low rank | 300 | 243 | 76.1, 2116 | | 79.8, 360 | 87.1, 237 |
| 40 x 270 x 310, low rank | 20 | 511 | | 27.0, 730 | | |

`memory` counts the images in work; the frame being read, the maps and one block's own arrays come on top, and one
block is the least it can hold. Low rank gives the same images to 1.3e-5. Total variation differs by 1 % there, as
the 3 steps of conjugate gradients in each iteration are chosen for the places at hand (`_places.py`); converged, the
two agree (`test_joint_series.py`). It takes nearly twice the time at 4 x 240 x 240 because the normal
operator is 3 times slower there a few places at a time, 3.4 ms for 1.1; at the other two sizes it is not slower.

### Total generalized variation

`priors.TotalGeneralizedVariation` is BART's `tgv_reg` (`src/iter/tgv.c`):
`a1 |G x + v| + a0 |E v|` for the best field `v`, one number a direction, with `E` the
symmetrized differences. BART makes `v` part of the unknown, so all four vectors of its
linear solve carry it: four images each in 3-D, and `E v` has nine. Here:

- `v` is held once. It moves a direction at a time, before the linear solve for the
  image and after it in the opposite order (symmetric Gauss-Seidel; Li, Sun and Toh,
  Math. Program. 155, 2016). Each move is one step down the slope, divided by the
  largest eigenvalue its part of the system can have, and is worked out in memory that
  the linear solve leaves idle.
- The linear solve is that of total variation, preconditioner included.
- `E v` keeps the upper triangle, off its diagonal times root 2: six images in 3-D.
- `w = z + u` is one array, as above.

That is 16 images in 3-D. After the same number of iterations the image is as near to
the solution as with a joint linear solve, or needs up to a third more of them (an
image of pure noise); the solution is bartorch's to 1e-6. On four CPU cores, 128^3
with 8 coils and a random half of the lines:

| | time | peak beside the data |
|---|---|---|
| total variation, an iteration of up to 10 linear steps | 354 ms | 180 MiB |
| total generalized variation, the same | 446 ms | 242 MiB |
| bartorch, total generalized variation, a linear step | 1090 ms | 2161 MiB |
| bartorch, total variation, a linear step | 409 ms | 704 MiB |

Its gradient is that of total variation: the same loop with the derivative of both
shrinkages. It has no residuals yet, and says so.

`mr.ADMMBlock` takes it too. There the field's step is `v + S K^H (z - u - K (x, v))`,
with `K` the map from image and field to the split and `S` a sweep over the
directions, which has a one-pass form in place. `K`, `K^H` and `S` are operations of
the list (`LIFT`, `DROP`, `SWEEP` in `runtime/layers.h`); the transpose of each is
one of them, that of `S` the sweep in the opposite order, so the backward pass follows
by itself. Eight steps on four CPU cores, 96^3 with 4 coils, 5 linear steps each:

| | forward | training step |
|---|---|---|
| total variation | 596 ms, 168 MiB | 1209 ms, 350 MiB |
| total generalized variation | 1320 ms, 397 MiB | 2667 ms, 917 MiB |
| the same, every operation in PyTorch | 5344 ms, 519 MiB | 19046 ms, 1335 MiB |

A step keeps the split for its gradient, nine images in 3-D against three. With `w`
alone between steps, and the terms `K (q, p)` of the backward pass added up as an image
and a field and formed only where they are read (`joint` in `runtime/common/list.h`), a backward
step works on 56 images where it had 92 (the nine kept and the gradients given and
returned included), and that training step takes 2300 to 2400 ms and 546 to 633 MiB
(before, on the same day, 2533 to 2743 ms and 890 to 937 MiB). On the A40 it went from
146 ms and 1000 MiB to 146 ms and 446 MiB, the split's images waiting on the host.

On an A40 at 5fe3a0d, `bench/solves.py` and `bench/layers.py`; with 8 GB free the
3-D solves take the same time:

| | total variation | total generalized variation |
|---|---|---|
| an iteration, 192^3, 8 coils | 154 ms, 378 MiB | 167 ms, 864 MiB |
| an iteration, 256^3, 4 coils | 203 ms, 897 MiB | 242 ms, 2049 MiB |
| an iteration, 512^2, 8 coils | 5.3 ms, 12 MiB | 5.6 ms, 22 MiB |
| training 8 steps, 96^3, 4 coils, at d35af46 | 96 ms, 225 MiB | 146 ms, 446 MiB |
| the same, every operation in PyTorch | 143 ms, 318 MiB | 811 ms, 932 MiB |

`mr.pridu` and `mr.PRIDUBlock` take it by the same operations, on the step that all
their priors share: the field is part of the unknown, as in BART, and both step sizes
come from the largest eigenvalue for image and field together. The solution is that of
`mr.admm` and bartorch's. A step is cheaper but many more are needed, so `mr.admm`
stays the one to use where its linear solve is well conditioned (64^3, 4 coils, a
random 40 % of the samples, four CPU cores, distance to the solution):

| | after | distance | time |
|---|---|---|---|
| `mr.admm`, total generalized variation | 10 iterations | 1.8 % | 0.50 s |
| | 40 | 0.9 % | 1.9 s |
| `mr.pridu`, the same | 100 | 19 % | 1.9 s |
| | 400 | 1.2 % | 6.5 s |

Other ratios of its two step sizes (0.003 to 0.3) left 3.6 to 12 % after 200 steps.

What `mr.pridu` holds (`_pridu.py`). BART's step begins with the operator and ends with
the image; here a step begins with the priors, one turn of the same circle. Then the
extrapolated image is read by the transform as soon as it is there, and its memory is
free after `A.N`. And what a prior is applied to next, `w = G ahead + u`, stands for the
dual `u = w - prox(w)`: as in ADMM, the shrinkage of finite differences is a factor an
entry, formed where it is read, and with only passes reading `w` it is in half precision
where the image alone is wanted and the steps are up to 200. The step sizes come from
the largest eigenvalue, whose estimate held more than the steps did with a field:
`Strained.gram` forms the product a component at a time, and Lanczos' method no longer
keeps the solution that nobody reads (for every solver: 3 arrays, not 4). In images,
beside `b`, 4 coils on the CPU at 96^3 and 160^3, times at 96^3:

| | before | now |
|---|---|---|
| total variation | 10.0, 30 ms a step | 6.0, 24 to 27 ms |
| total generalized variation | 37.0, 51 ms | 20.0, 49 to 60 ms |
| training 6 steps, total variation | 337 MiB, 479 ms | 317 MiB, 443 to 475 ms |
| the same, generalized | 702 MiB, 963 ms | 628 MiB, 864 to 899 ms |

The images differ by 5e-6, those of whole precision by rounding. Before a prior that
PyTorch runs, a step by itself forms the dual in an array of its own. On an A40 at 192^3
(0b1e83ba, `bench/layers.py`), a training step of eight layers beside the same operations
in PyTorch: total variation 194 and 290 ms, 1162 and 2648 MiB; generalized 351 and 1980
ms, 2674 and 7348 MiB.

FISTA's gradient is not needed after its step, so the coefficients of a wavelet prior
lie in the same memory. A prior that is called back, a network say, has that memory
while it runs, and in ADMM that of the linear solve.

`bench/solves.py` and the time spent outside `A.N`, on four CPU cores, before and
after (the best of twelve runs; peak memory beside the data):

| | an iteration | of it outside `A.N` | peak |
|---|---|---|---|
| ADMM, total variation, 128^3, 8 coils | 657 to 575 ms | 140 to 57 ms | 305 to 241 MiB |
| ADMM, total variation, 512^2, 8 coils | 38 to 34 | 8.0 to 4.6 | 34 to 29 |
| ADMM, L1, 128^3, 4 coils | 120 to 126 | 22.6 to 22.4 | 160 to 144 |
| FISTA, wavelets, 192^3, 4 coils | 165 to 167 | 63 to 63 | 441 to 387 |

The machine's speed varies by up to 60 % from run to run, so the L1 and wavelet
times are the same within what can be told. The rest of the peak is what `A.N`
works in: an image for every coil or thread.

On an A40, `bench/solves.py --device cuda`, before and after; with 8 GB free the
numbers are the same:

| | an iteration | peak beside the data |
|---|---|---|
| ADMM, total variation, 192^3, 8 coils | 231.9 to 217.9 ms | 702 to 486 MiB |
| ADMM, total variation, 512^2, 8 coils | 6.1 to 5.8 | 18 to 12 |
| ADMM, L1, 256^3, 4 coils | 153.9 to 153.2 | 1024 to 896 |
| FISTA, wavelets, 256^3, 4 coils (after only) | 62.1 | 658 |

The same sources compiled with `MRLANG_REAL=double` are the module for `complex128`
(`solvers64_*.so`), loaded when such data first arrives. Low rank and wavelets compute
in single precision only: in a double solve the loop calls their Python versions.
Against the loops in Python, on four CPU cores with 256 x 256 `complex128` images and
a diagonal operator: 20 iterations of cg 25 ms (34), of fista with an L1 norm 24 (43),
10 of admm with 5 inner ones 36 (96).

Without a tolerance cg goes on after it has converged. Its scalars then underflow, and
their quotients would let the search direction grow until it is NaN. So a step is zero
once `|r|^2` or `<p, K p>` is below 1e-31 (1e-292 in double precision).

The Python loops remain for devices without a module and as what the C++ ones are
tested against. `src/tests/card_on_host` compiles `runtime/cuda/solvers.cu` for the
CPU, one thread for each of a card's, so its logic is tested without one.

The low-rank step (`runtime/low_rank.h`) is one template too, over the number type.
On a card a thread block works on one image block. On the CPU the number is a vector
register with one value of each of 4 to 16 image blocks (`runtime/common/lanes.h`),
so every operation is a full vector operation, however small the matrices.

The eigenvectors of a block's Gram matrix come from LAPACK's method: reflections to a
real tridiagonal matrix (`chetd2`), rotations to a diagonal one with a shift (`csteqr`),
and the reflections once more (`cunm2r`). It replaced rotations of the whole matrix
(cyclic Jacobi). Microseconds a block of 8 x 8, one CPU core, whole step:

| joint entries | 8 | 16 | 32 | 48 |
|---|---|---|---|---|
| Jacobi | 3.7 | 21 | 170 | 490 |
| tridiagonal | 2.7 | 12.5 | 50 | 130 |

The shrunk matrix can also be had without any eigenvector, exactly, from a polar
decomposition and a projection by matrix iterations (Cai and Osher, 2010). Timed on the
CPU for the same accuracy, that took 2 to 30 times as long as Jacobi for 4 to 48
entries, so it is not used: it pays for large matrices, where no small Gram matrix exists.

The random shift goes into the indices, so the image is neither moved nor copied, as in
the single pass of T2 Shuffling (arXiv 1809.04195).

`overlapping=True` averages over every place of the grid of blocks: 512 of them for
8 x 8 x 8. They are done together (`runtime/low_rank_everywhere.h`). A voxel's `k` joint
entries only ever meet `k x k` matrices: the Gram matrix of each block, which is a sum
over a box, and the mean of the shrinkage matrices over the blocks that hold the voxel,
again a sum over a box. A box is a sum along each axis, at three additions an entry
whatever its side (van Herk; Gil and Werman). One eigenvalue problem a voxel is left.
The matrices, `k^2` numbers a voxel, exist for some planes at a time. Four CPU cores:

| blocks of 8 along each axis, rank 4 | one grid after another | together |
|---|---|---|
| 64 x 64 x 64 | 1120 ms | 22 ms |
| 256 x 256 | 36 ms | 6 ms |
| 256 x 256 x 256 | 512 passes | 1.65 s |

On the A40, at 5aa9d9c: 7315 to 58 ms for 256 x 256 x 256 (154 MiB beside the image), 285
to 1.2 ms for 64 x 64 x 64, 5.3 to 0.7 ms for 256 x 256.

One grid of blocks on the A40, `bench/low_rank_step.py`, at ed13fa3, ms and MiB beside the
image, against `torch.linalg.eigh` on groups of blocks:

| | compiled | `eigh` |
|---|---|---|
| rank 4, 256^3, blocks of 8 | 5.2, 0 | 60.1, 1024 |
| rank 4, 256^3, blocks of 5 | 11.4, 0 | 234, 1609 |
| 16 contrasts, 192^3, blocks of 8 | 14.8, 0 | 48.0, 1728 |
| 32 contrasts, 128^3, blocks of 8 | 19.5, 0 | 27.1, 1024 |
| 48 contrasts, 256^2, blocks of 8 | 13.1, 0 | 9.2, 247 |
| rank 4, 256^3, blocks of 8, and its gradient | 16.2, 1024 | 173, 2056 |

A small matrix asked for by a number known only at run time lies on the thread's stack,
which is the card's memory. With those loops written out (`EVERY`, `MRLANG_EACH`), on the
A40, blocks of 8, ms; the room beside the image (MiB) did not change:

| | e610d846 | 1fd4790b | 2a9af933 | MiB |
|---|---|---|---|---|
| one grid, rank 4, 256^3 | 7.2 | 5.1 | 5.1 | 0 |
| one grid, 8 images, 256^3 | 15.2 | 10.4 | 9.6 | 0 |
| together, rank 4, 256^3 | 56.7 | 36.0 | 36.1 | 154 |
| together, 5 images, 192^3 | | 47.7 | 25.3 | 134 |
| together, 6 images, 192^3 | 82.6 | 64.9 | 36.4 | 190 |
| together, 7 images, 192^3 | | 128.3 | 55.7 | 256 |
| together, 8 images, 192^3 | 166.3 | 133.0 | 90.8 | 331 |

The matrices of 7 and 8 images are more than a thread's 255 registers, so a part still
spills: 1360 and 2096 bytes. Writing the shrinkage matrix down entry by entry, without
keeping it, made that worse (1624 and 2520) and is not used.

The sums over blocks took half of that time, in passes of their own along y and z. Since then
they are made in the passes beside them, with a stretch of each column in shared memory:
Gram matrices with their sums along y; sums along z, shrinkage and the sums after it;
sums along y with the product into the image. On the A40, blocks of 8 unless said, ms a step,
the largest difference 1.5e-7:

| | passes of their own | joined | MiB |
|---|---|---|---|
| 2 images, 256^3 | 10.8 | 5.6 | 42 |
| 3 images, 192^3 | 9.6 | 5.9 | 50 |
| rank 4, 256^3, blocks of 5 | 37.6 | 18.5 | 88 |
| rank 4, 256^3 | 37.8 | 21.7 | 154 |
| 5 images, 192^3 | 26.5 | 18.1 | 133 |
| 6 images, 192^3 | 38.0 | 32.9 | 189 |
| 8 images, 192^3 | 94.6 | 93.6 | 331 |

Two faults made the first tries slower than before (61 ms at rank 4), both of too few threads
under way beside so much shared memory. A thread that waits for one number after the other
waits a microsecond each: now it asks for a whole row at once. And with a thread a column three
groups of 32 filled a processor, whose arithmetic then stood idle in the eigenvalue
problems: now 8 or 16 threads share the sums of a column and solve a plane each. Matrices of 8
images do not fit shared memory that way and keep the separate passes along y.

With more joint entries than voxels in a block, or on a card with matrices beyond
its shared memory, one grid follows another as before.

Where a block's side does not divide the image, the last block goes on at the image's
beginning, as BART's `md_circ_ext`, and gives no result there. The image is not extended
for it: such blocks go first, in up to three turns an axis (`in_order`), and read what
others replace later. The derivative adds to those entries, so it goes the other way
round. This step is not the proximal one of a function: its derivative is not its own
adjoint, nor is that of windows, and the gradient of a whole solve allows for it.

`window=3` with `block=5` is riesling's form: blocks stand 3 apart, each gives the 3 x 3
x 3 voxels in its middle. `block` may differ from axis to axis.

The derivative is compiled too, for layers and unrolled networks: `S D + B M` for a
block `M` along `D`, with `B` from divided differences (as `_SpectralShrink`), finite
where singular values are equal or zero. It is its own adjoint. A step keeps its input
and nothing else; overlapping blocks go together here as well. Windows and forward mode
stay with `eigh` in PyTorch.

BART skips a block when a bound on its largest singular value is under the threshold
(`batch_svthresh`). It takes the bound from `X X^T` (`csyrk`), which is one for real
data only: complex blocks with singular values over the threshold can come out as zero.
Seen with bartorch 0.0.63 on noise plus three components, 4 joint entries, 8 x 8 blocks:
3 of 64 blocks, one with a singular value of 25 at a threshold of 9.9. Here the bound is
from `X X^H`.

The blocks themselves, where they lie, which gives the result for an entry and in which
order they run in place, are `runtime/blocks.h`. What is done to a block is a second
file: `low_rank.h`, or `block_transform.h` for `priors.LocallySparse`, a cosine transform
(or any orthonormal matrices) of each block with coefficients shrunk together along the
joint axes. Beside low rank across coils that is the second penalty of CLEAR (Trzasko and
Manduca, ISMRM 2012, abstract 517). Both have the same C interface, so the solvers and
the lists of layers run either. A one-level or deeper Haar wavelet inside blocks of a
power of two is the global one with as many levels, so it has no kernel of its own.

Four CPU cores (AVX-512), one step in place, milliseconds and MiB beside the image:

| | low rank | `LocallySparse`, joint | `LocallySparse`, echoes transformed | global `dau2`, joint |
|---|---|---|---|---|
| 4 x 128^3, blocks of 8 | 8.8, 0 | 14.0, 1 | 16.5, 2 | 70.2, 334 |
| 4 x 192^3, blocks of 8 | 33.4, 0 | 49.1, 1 | 63.0, 2 | 273.8, 1112 |
| 8 x 256^2, blocks of 8 | 1.1, 0 | 0.7, 0 | 1.3, 0 | 4.9, 16 |

What they are worth, on one brain slice of 160 x 160 with simulated coils and echoes,
random samples, noise of 1 % of the maximum, each weight the best of a grid, 50 steps of
ADMM, two random patterns: error of the image in percent.

| | 8 coils without maps, 3-fold | 8 echoes, 4-fold |
|---|---|---|
| low rank | 3.7, 3.7 | 5.5, 5.5 |
| global `dau2`, joint | 4.8, 4.9 | 7.7, 7.6 |
| `LocallySparse`, joint | 5.1, 5.1 | 8.0, 7.9 |
| `LocallySparse`, echoes or coils transformed | 5.2, 5.2 | 5.7, 5.6 |
| low rank and global `dau2`, joint | 3.3, 3.4 | 5.1, 5.1 |
| low rank and `LocallySparse`, joint | 3.4, 3.4 | 5.2, 5.2 |

A second penalty beside low rank helps, as CLEAR's authors found; whether it is in blocks
matters little. Blocks save the memory of the coefficients and most of the time.

`priors.Average` makes one prior of several, for the solvers and blocks that take one: the
mean of their proximal steps, each as many times longer as there are priors. This is the
proximal average (Bauschke et al. 2008; Yu, NIPS 2013), and CLEAR's step. It is a kind of
step of the C++ solvers (`average` in `runtime/solvers.h`); in the lists of layers its
steps are operations of their own, with a gradient for every weight. FISTA keeps its plain
momentum with it, since the average is the step of another function for every length.
`mr.admm` with a list of priors solves the sum exactly. On the slice above, with low rank
and a joint `dau2` or `LocallySparse` on fixed grids, the image of FISTA is this far from
ADMM's, in percent, and in proportion to the step from there on:

| step | 1 | 0.5 | 0.25 | 0.1 |
|---|---|---|---|---|
| 8 coils without maps, 3-fold | 1.4 | 0.8 | 0.5 | 0.2 |
| 8 echoes, 4-fold | 1.1 | 0.6 | 0.4 | 0.2 |

At step 1 the error of the image is 0.3 points above ADMM's (4.1 for 3.8, 5.8 for 5.5).

The sum so far takes one more image, two from three priors on. In FISTA the first is the
memory of the gradient. Milliseconds an iteration on four CPU cores, with an operator that
is one multiplication; all peak at 5.0 to 5.2 images:

| | low rank | `LocallySparse` | both | both, called back in Python |
|---|---|---|---|---|
| 4 x 128^3 | 22.5 | 26.4 | 35.6 | 42.1 |
| 8 x 256^2 | 1.5 | 0.9 | 2.2 | 2.2 |

On an A40 (`bench/block_priors.py`; blocks of 8, `LocallySparse` and wavelets joint over
the first axis), milliseconds and, in brackets, the peak that PyTorch counts beside the
image in MiB:

| 4 x 256^3, 512 MiB | a step | a step and its gradient | an iteration of FISTA |
|---|---|---|---|
| low rank | 7.1 (0) | 34.7 (2304) | 18.5 (1664) |
| `LocallySparse` | 7.5 (0) | 46.7 (2304) | 19.0 (1664) |
| `dau2` | 24.4 (2629) | 129.6 (3940) | 23.1 (1733) |
| low rank and `LocallySparse` | 21.1 (512) | 78.8 (3072) | 31.3 (1664) |
| low rank and `dau2` | 38.2 (3141) | 161.7 (4964) | 35.7 (2245) |

With 8 GB of the card free the times are the same within 3 %, but for one of 22.3 and
19.4 ms. The wavelet's step by itself runs in PyTorch's memory, that of FISTA in the
solver's, so in a solve the blocks save 18 % of the prior's iteration and little memory;
the gradient of a layer is where they save most. An average called back in Python takes
the same time on a card. A transform along 32 echoes as well has matrices too large for
the card's kernel and runs in PyTorch: 2.2 ms and 80 MiB for 32 x 256^2, where the joint
one takes 0.7 and nothing. Taking the block pattern out of low rank changed none of its
times or peaks (`bench/low_rank_step.py`).

One kernel for low rank and a transform on the same blocks, gathered and scattered once,
would save the copy, the sum and a pass over the volume: at most 5 of the 35.6 ms above on
the CPU, and at most 13 of the 31.3 on the card, where a product with 6 coils takes about
100 more. There is none.

The wavelet step (`runtime/wavelet.h`) is built the same way, a line of the image
at a time: in shared memory on a card, several lines per vector register on the CPU.
It takes any size, with BART's edges, and works in the array of the coefficients.
Milliseconds for the transform on four CPU cores, three levels of `dau2`: 2.1 for
8 x 256 x 256 (10.4 with the generated kernel of `mr.Wavelet`), 8.5 for 128^3 (69).

On a card a pass along each axis reads and writes the whole volume, twelve times for
the finest level there and back, and the shifts and the threshold add six more. So a
level along two or three axes is one pass there (`k_split`, `k_join` in
`runtime/cuda/wavelet.cu`): a thread block takes a tile in the last two axes, walks
along the first with the planes that the filter reaches in shared memory, and writes
the bands shrunk. It goes from the solver's image to the array of the coefficients,
which are both there already, so it takes no more memory. Milliseconds on an A40, a
step of FISTA with nothing but the prior (`bench/wavelet_step.py`; the same with 8 GB
free):

| `dau2`, all levels | a pass an axis | a pass a level | peak, both |
|---|---|---|---|
| 4 x 256^3 | 128.6 | 17.1 | 1604 MiB |
| 4 x 256^3, joint over the four | 129.4 | 20.1 | 1604 |
| 128^3 | 7.5 | 0.9 | 52 |
| 8 x 512^2 | 2.8 | 0.8 | 48 |

In ADMM at 4 x 256^3, what an iteration takes beside its linear solve went from 103.6
to 24.5 ms; the normal operator with 6 coils takes 104.

With BART's edges there are more coefficients than entries, so shrinking them is not
exactly a proximal step; `edges="periodic"` is.

`src/mrlang/_native.py` describes a solve to them:

- `Pool`: every array of the solve, by number. All programs share one, and with
  it the intermediate arrays.
- `Program`: an operator as a list of steps between arrays. Compiled kernels are
  called directly, on a card also the generated line kernels: which library is tried
  first, what its answers mean, and which kernel stands in, is written once, in
  `runtime/common/lines.h`, for the loops and for Python. The general passes on a card
  are started the same way (`Composed.in_loop`). The NUFFT, PyTorch functions
  and operators that run in slabs are callbacks.
- `ProxStep`: a proximal step. The library's own priors run in C++ (soft
  thresholding with joint axes, L2, non-negativity, low rank, wavelets with
  random shifts). Subclasses and functions are callbacks.

`print(mr.solver_plan(A.N, priors, b))` says which of these stay in C++, and why
the others do not.

Memory: ADMM keeps the image, the residual of its linear system and two arrays per
prior. The search direction of the linear solve, the coefficients of a wavelet
prior and `G x` are needed at different times and share one block.

On a card that is short of memory cg keeps two of its four vectors in page-locked
host memory: the image, and then the residual. Only the solver's own passes touch
these, front to back, and a card reads and writes such memory where it is, so the
passes are the same and no staging buffer is needed. The operator's input and output
stay on the card. How many go is planned from the free memory (`_stream.apart`).
bartorch puts all four on one side (`CG(device=)`), and mri2qmap-bartorch chooses
between them with `--cg card|host`. `mr.cg(N, b, device="cuda")` takes `b` from host
memory and returns the image there. The Toeplitz normals write into the solver's
vector, instead of a volume of their own that is then copied.

On an A40, the 34 cg steps of mri2qmap-bartorch's Deli-CS experiment (256^3, 6 coils,
rank 4; `bench_tolerance.py cuda case=delics only=vectors`), MiB held + added:

| In host memory | Whole card | 8 GB free |
|---|---|---|
| before this change | 15.2 s, 4413 + 4363 | |
| nothing | 15.1 s, 4413 + 3851 | 17.6 s, 3773 + 3653 |
| the image | 16.5 s, - 512 | 19.0 s, 3773 + 3141 |
| and the residual | 18.3 s, - 1024 | 20.6 s, 3773 + 2827 |
| as planned | as nothing | 18.6 s, 3773 + 3339 |
| the caller's arrays too | 19.2 s, 3901 + 2827 | 21.3 s, 3261 + 2827 |

The images are equal bit for bit. With 8 GB free the operator's function is in host
memory as well, which is most of the difference between the columns.

ADMM places its duals first, then the splits of priors without a transform, the image
and the residual. The same sizes, 8 iterations of 3 steps with one prior, MiB added:

| In host memory | Whole card | 8 GB free | Added |
|---|---|---|---|
| nothing | 11.2 s | 12.7 s | 3851 |
| one array | 11.8 s | 13.4 s | 3339 |
| two | 12.6 s | 14.1 s | 2827 |
| three | 13.6 s | 15.1 s | 2315 |
| four | 14.8 s | 16.3 s | 1803 |

The images agree to 2e-7. A prior that is called back, such as a network, gets the
card memory of the block the linear solve shares for as long as it runs. An
`mr.Denoiser` takes its patches from host memory itself; any other gets a copy of the
volume on the card (`ImplicitPrior(from_host=)`).

ADMM's linear solves start from the image of the one before, which costs one product
with the normal operator more than the steps themselves. But a solve ends with its
residual, and the next right-hand side differs only in the splits and in `rho`. So the
next residual follows from the last one, the splits before and after, and `K x` where
`rho` has changed. BART, bartorch and mri2qmap-bartorch form it anew; here only every
tenth is, against rounding. Products with the normal operator, 48 x 48 radial total
variation, errors to the solution equal to 1 %:

| ADMM iterations | Before | Now |
|---|---|---|
| 100, 3 steps each | 399 | 309 |
| 400, cg to 1e-5 | 1018 | 658 |
| 400, preconditioned | 837 | 477 |

On CUDA, scalars stay on the card as partial sums. A read makes the card wait
(about 0.07 ms on an RTX 4060), and happens only for a stopping test or for ADMM's
residuals, all of them in one read.

### A scale for each direction, and infimal convolution

`scales=` of `TotalVariation` and `TotalGeneralizedVariation` multiplies the
differences along each axis, those of the field too: BART's `--tvscales`
(`src/iter/tgv.c`). The passes of `runtime/common/differences.h` take one number an
axis in `Grid`; without scales they are as fast as before for total variation and at
most 8 % slower for its generalization, normal operator not counted.

`priors.InfimalConvolution(p1, p2)` is `min_z p1(x - z) + p2(z)`: BART's `ictv_reg`
and `ictgv_reg` with `--tvscales2` for the second. BART's conjugate gradients look for
`x` and `z` together. Here `z` leaves the system first (`src/mrlang/_infimal.py`): the
differences are periodic, so a Fourier transform makes `a = G1^H G1` and `b = G2^H G2`
numbers, `z` follows from its own equation, and the image keeps

    (N + rho a b / (a + b)) x = b' ,   z = (a x + G2^H c2 - G1^H c1) / (a + b)

which costs a transform there and back a linear step. The spectra are made from one
table an axis as they are applied and never held. The other way, `z` and `x` in turn
as for the field of TGV, needs no transform inside the solve but three times the
iterations (a 2-D series of 16 x 48^2: 1e-3 after 30 against 100).

It runs as the steps of `ADMMBlock`, also in `mr.admm`, whose gradient then is that of
their fixed point. The solution is that of BART's own `pics` with both options, to
3e-6 for either kind (`test_against_bartorch.py`). 24 frames of 192^2 with 8 coils and
a quarter of the lines on four CPU cores, `bench/infimal.py`; the distance is to the
converged image, a step is one of conjugate gradients, and the memory beside the data:

| | mrlang | BART |
|---|---|---|
| total variation | 3.0 s, 50 MiB, 0.93 % | 6.9 s, 291 MiB, 2.4 % |
| total generalized variation | 4.3 s, 111 MiB, 0.95 % | 28.2 s, 623 MiB, 2.5 % |
| infimal convolution, total variation | 3.1 s, 200 MiB, 0.26 % | 26.4 s, 393 MiB, 1.3 % |
| infimal convolution, generalized | 4.5 s, 457 MiB, 0.72 % | 64.1 s, 987 MiB, 3.0 % |

Since then neither shrinkage is an array, nor the sums made of it (`Thin`, above). On a
day when the machine was slower: total variation 6.5 to 5.8 s and 192 to 138 MiB, the
generalized one 8.1 to 6.8 s and 455 to 267 MiB. With both `w` in half precision they
take 118 and 206 MiB in the same time, and the image changes by 1e-5.

On an A40, 200 steps, one solve, before that (d35af46) and with it (99ad8ee):

| | 24 x 192^2, before | after | 40 x 320^2, before | after |
|---|---|---|---|---|
| total variation | 0.41 s, 49 MiB | 0.42 s, 39 MiB | 2.27 s, 224 MiB | |
| total generalized variation | 0.44 s, 110 MiB | 0.44 s, 79 MiB | 1.57 s, 505 MiB | |
| infimal convolution, total variation | 0.69 s, 184 MiB | 0.66 s, 109 MiB | 2.06 s, 786 MiB | 1.94 s, 532 MiB (438 with halves) |
| infimal convolution, generalized | 0.79 s, 447 MiB | 0.72 s, 197 MiB | 2.54 s, 2006 MiB | 2.22 s, 845 MiB |

The one with halves at 40 x 320^2 took 2.50 s, the first run after a pause of the card,
and was not repeated.

On a processor the image of `mr.admm` now lies in the order that suits the products, as
with other priors (`_layout.plan`): 3 x 384^2, 8 coils, 40 % of the points, one core, 20
products: 1.8 to 1.0 s, 47 to 50 MiB.

The Fourier step runs in the loop: the compiled transforms, along up to three neighbouring
axes at a time, and between them one pass that works out the number of every entry
(`runtime/common/symbol.h`). 32^2, four coils, one core: 126 us an iteration of ADMM for
1160 to 1960 when each step came back to PyTorch, and 2.6 ms for the start of a solve
instead of 6.7 and more.

## Gauss-Newton

`gauss_newton` and `irgnm` are one loop in `runtime/solvers.h`. With damping it refuses
a step that would raise the cost and shortens the next one; without it every step is
taken, with a `lam` that falls from step to step (BART). The model and its derivative
are a callback, once per step. The products with the derivative are programs of compiled
kernels, as for cg.

With a prior (`irgnm(..., prior=)`, BART's `moba`) the loop is the same one, with fista
for the linear problems: the largest eigenvalue from ten products, then up to 10, 20,
40, ... iterations from where the last step ended. It holds no more than fista does
beside the model. The model with its derivative and the damped operator are made in two
callbacks a step. T1 maps and four coils from radial data at 192 x 192 in eight steps, on
four CPU cores: 9.8 s, as with the outer loop in Python, of which the C++ loops were
97 % already.

The trial point uses the search direction's array, which is free between two linear
solves, and a derivative is written over the one before it. Against the loop in Python
(only the outer one; its cg was C++ already), on four CPU cores, a fingerprinting fit
with 4 coils, 5 coefficients, 10 steps of 10 cg iterations:

| Image | Python | C++ |
|---|---|---|
| 32 x 32 | 36 ms, 1.6 MiB added | 24 ms, 0.6 MiB |
| 64 x 64 | 66 ms, 6.3 MiB | 55 ms, 2.2 MiB |
| 192 x 192 | 418 ms, 56 MiB | 362 ms, 20 MiB |

Memory comes first in what a fit keeps:

- Without an encoding the voxels are apart, and neither signal nor derivative is stored.
  The simulation kernel compares each sample with the data as it is made and adds up the
  products of the columns `[J, M(x) - y]` (`fit` of `mri.epg`, `_epg.products`): 64 bytes
  per voxel for T1, T2 and the amplitude, whatever the number of samples. Gauss-Newton
  takes their triangular factor, with one row more than there are parameters
  (`_model._Reduced`); `mr.varpro` eliminates the amplitude from them. The misfit itself
  is a column, not `y`: near the solution its products with the derivatives would
  otherwise be differences of large numbers.
- Slice profiles, several pools and trains run to their steady state have no such kernel.
  They get the factor by a QR factorization, a slab of voxels at a time (BlochSim's
  `_execution.py` cuts voxels the same way).
- With an encoding, `J` is kept whole. Damping needs the derivative of the point before
  when a step is refused. Two are held up to 64 MiB each; beyond, one, and a refused step
  simulates once more.
- The gradients of `mr.varpro` and the products of a Jacobian too large to keep work in
  the same slabs:
  16 MiB on a CPU, 64 on a card.

A fingerprinting fit without an encoding, 500 samples, T1 and T2, 10 steps of 10 cg
iterations on four CPU cores, peak of the process beside the data:

| 128 x 128 | derivatives kept | in slabs | summed in the kernel |
|---|---|---|---|
| `gauss_newton` | 13.0 s, 503 MiB | 3.8 s, 69 MiB | 0.6 s, 13 MiB |
| `varpro` | 9.9 s, 571 MiB | 6.8 s, 70 MiB | 0.7 s, 11 MiB |

The same on an A40, 256 x 256 (the images themselves are 250 MiB):

| 256 x 256 | in slabs of 64 MiB | summed in the kernel |
|---|---|---|
| `gauss_newton` | 509 ms, 184 MiB | 47 ms, 49 MiB |
| `varpro` | 156 ms, 66 MiB | 36 ms, 13 MiB |

The cost is summed in double precision over parts. Near the solution the single-precision
sums of the Python loop could refuse good steps.

### A few places at a time

Where the encoding leaves the places along an axis apart (a pattern alike along the
readout), so does the model, and every place is a fit of its own. `_fits.py` then runs the
whole loop for a few places after others, on a processor as many as the rule for linear
solves says (`arrange.h`), on a card as many as `fits` there says, and the images, what the
encoding makes of them and the derivative are held for those places alone. Each image goes
through the kernel of one image after the other: none takes a pattern for every image
beside maps that they share (`cost::series_apart`). The places' linear solves have step
lengths of their own, so after equally many iterations the misfit is not the same: up to 9 % lower or 5 % higher here. R2*, field and water from 8
echoes with a pattern each, 8 coils, `irgnm`, 6 steps of 10 cg iterations, four cores:

| | whole volume | a few places at a time |
|---|---|---|
| 48 x 96 x 96 | 6.1 s, 289 MiB, misfit 0.334 | 3.9 s, 80 MiB, 0.303 |
| 96 x 128 x 128 | 38.6 s, 1998 MiB, 0.340 | 15.8 s, 575 MiB, 0.328 |
| the same, wavelets in the plane, 40 | 197 s, 1858 MiB, 0.102 | 74 s, 623 MiB, 0.107 |

That was with the images of a part in one kernel. One after the other the second took 12.4
to 13.0 s, where the one kernel took 18.6 to 24.1 s that day.

An A40, other patterns, 192 x 192 x 192, images one after the other. The rule takes 28
places:

| places at a time | time | peak | misfit |
|---|---|---|---|
| all | 13.2 s | 5940 MiB | 0.233 |
| 48 | 3.32 s | 2447 MiB | 0.238 |
| 24 | 3.58 s | 1519 MiB | 0.240 |
| 16 | 3.88 s | 1211 MiB | 0.242 |
| 8 | 4.99 s | 1080 MiB | 0.244 |

A model says that it works voxel by voxel with `_voxels`: `MultiEcho`, `LookLocker` and the
sequences do, but not with a smooth map or a transmit field a pulse. `mr.SignalModel` does
where the function can be read as an equation ([signal equations](signal-equations.md)): what it
closes over is then known for every voxel. A function that cannot be read keeps the volume whole. A prior of `irgnm` may look within the
planes: its random shifts are the same for all parts. One that looks along the readout, a
preconditioner, a callback and images that are held to be real keep the volume whole.

### What a system couples within a voxel

`mr.Voxelwise` solves the steps with a prior by ADMM, preconditioned by a small matrix per
voxel. Its matrices, their factors and their inverses are passes over the voxels
(`runtime/series.h`, `Within`), and the inverse is a compiled step of the linear solve. 60
images of 128^3, three maps, 4 threads, against the same in PyTorch before, which made an
image for every map and image of the series:

| | PyTorch | compiled |
| --- | --- | --- |
| the matrices and their factors, once a Newton step | 2.8 s, 212 MiB | 1.0 to 1.3 s, 83 MiB |
| the preconditioner, once a product | 53 ms | 20 ms |

What is preconditioned is the same to 4e-6.

The native list advances the opaque states of a joint fit and calls a
distinct terminal step when the derivative is recorded or the last
solver changes. A new derivative and its preconditioned solve do not
retain the previous ADMM workspace. The nonlinear model, operator
binding and arbitrary user functions remain PyTorch callbacks. The
ordinary fused Newton path still takes precedence where eligible.
Inference across a series writes into its final tensor directly.
Recorded series retain a single stack operation for the backward pass.

On matching libraries run
`python -m pytest -q src/tests/test_native_gauss_newton.py -k 'irgnm or fit_series or opaque'`,
`python -m pytest -q src/tests/test_joint.py::test_irgnm_preconditioned_within_voxels`
and `python -m pytest -q src/tests/test_models.py::test_irgnm_steps_can_be_unrolled`.
The voxel control requires the series library. Compare full fits on the
card with `python src/tests/bench_fits.py cuda 128` and report both time
and peak memory. A framework callback is a barrier for its own lifetime,
not a reason to disable fusion inside the adjoining lists.

### Shorter steps

`search=True`, in `gauss_newton`, `irgnm` and `IRGNMBlock`, tries the full step first and
shortens it along the same direction as long as the cost has not fallen enough (Armijo).
The next length is the minimum of the parabola through what is known, between a quarter and
half of the last, up to five times (a tenth, the textbook's bound, was far too short for
signals that grow exponentially: 13 % misfit left where a quarter leaves 5 %). The rule is `Backtrack` in `runtime/common/search.h`:
it sees numbers only, so the value can be a misfit or any loss. In `gauss_newton` it comes
before the damping, which then grows only if no length is good. In `irgnm`, where every
step has an `alpha` of its own, the cost is the one with that `alpha`; BART takes every
step in full.

It is off by default. Full steps that are good enough cost nothing more, since the model is
evaluated there for the next step anyway, except after the last step of `irgnm`. Memory:
one more array of unknowns in `irgnm`.

A series with a transform per image never holds the images of all coils, with a search
either: the model is linear in the coils, so with `c` the unknowns without their maps
`|y - F(x)|^2 = |y|^2 - 2 <c, g> - <c, J^H E^H E J c>`, where `g` is the gradient that is
made anyway. That is one product more a step.

With `prior=` the cost has the prior's value in it (what `prior(x)` returns, constraints
apart: a shorter step keeps them), and a step has to lower it by the share that its own
linear problem foretells. Look-Locker with unknown coils, 48 x 48, 6 coils, 30 images of 3
spokes, wavelets on the maps, 10 steps, from maps of 1, no coils and one rate (1/s) for all
voxels, 3 s either way on four CPU cores:

| `alpha`, `redu`, data, rate | Full steps: misfit, median error of R1* | With the search |
|---|---|---|
| 1, 2, 30, 1.5 | 91 %, 447 % | 9.8 %, 15 % |
| 1, 3, 30, 6 | 5.6 %, 4.4 % | 5.6 %, 4.0 % |
| 1, 2, 300, 6 | 5.5 %, 5.8 % | 5.2 %, 3.4 % |
| 1, 3, 300, 6 | 5.4 %, 6.2 % | 4.7 %, 2.8 % |
| 0.1, 3, 300, 6 | 6.1 %, 5.7 % | 5.0 %, 2.6 % |
| 1, 3, 300, 1.5 | 4.4 %, 2.7 % | the same, no step was shorter |

With `inner=`, a solver of one's own, there is no search.

What it gains depends on the problem. Image and coils together (`nlinv`'s model, 48 x 48, 6
coils, every second line and 12 at the centre, 1 % noise), error after 6, 8 and 10 steps:

| `cg_tol`, `redu` | Full steps | With the search |
|---|---|---|
| 0.1, 2 (BART) | 27, 13, 6.7 % | 19, 10, 6.6 % |
| 0.1, 3 | 14, 6.5, 4.6 % | 13, 9.0, 5.8 % |
| 0.01, 2 | 413, 70, 14 % | 17, 9.9, 6.5 % |
| 0, 2 | 1052, 984, 302 % | 17, 9.9, 6.5 % |

There full steps rely on linear solves that stop early; one solved to its end sets the image
to zero, because `alpha` pulls it there while the coils are still zero. A
Look-Locker fit started five times off had its misfit jump up a hundredfold and come back;
the search removes the jumps and ends at the same error. Fingerprinting without an
encoding, 14 steps of `gauss_newton` with its default damping: from T1 and T2 far off
4.7 to 5.6 % and 99 to 97 % off; with `damping=1e-4` 9.7 to 1.4 % and 101
to 84 %, but 27 to 45 % from an amplitude twenty times too small. One length serves all
voxels, so a few bad ones can hold up the rest: `mr.varpro`, where every voxel has a
damping of its own, is the better start.

Not everywhere: `cg` knows its step, `fista` and `admm` have the largest eigenvalue of a
linear encoding from a few products, once for all, and images solved apart would take
different steps. `nmapg` has a search of its own, with the rule of its authors.

### Voxel by voxel

`mr.varpro` fits every voxel on its own, with the amplitude in closed form and a damping
of its own. The model is called for all voxels, whether it is a compiled sequence or
your own PyTorch code; everything between two calls is one pass over the voxels in C++
(`runtime/varpro.h`): the best amplitude, the misfit, its gradient and Gauss-Newton
matrix, whether the step is taken, and the next step from a small linear system. A CPU
does as many voxels at once as a register has lanes, a card one per thread, from the same
code. The number of unknowns is fixed at compile time up to three and read at run time up
to 16.

The gradient needs no loop: at the solution the same normal equations, solved once per
voxel, give the derivatives by the images and by the start, backward and forward.

Compiled sequences go in parts that hold 8 MiB with their data on a CPU, so that the data
stay in its cache from one step to the next and the memory does not grow with the volume.
64³ voxels, 10 steps, four CPU cores, before (the same steps in PyTorch) and now, memory
beside the data; a gradient by the images is as large as they are (200 and 32 MiB):

| Model | Fit before | Fit now | Gradient before | Gradient now |
|---|---|---|---|---|
| Fingerprinting, 100 samples, T1, T2 | 3.7 s, 82 MiB | 2.3 s, 9 MiB | 3.5 s, 290 MiB | 0.6 s, 200 MiB |
| the same with B1 | 5.1 s, 127 MiB | 3.4 s, under 10 MiB | 4.0 s, 267 MiB | 0.8 s, 203 MiB |
| PyTorch model, 16 samples, 2 unknowns | 5.0 s, 322 MiB | 1.8 s, 160 MiB | 0.51 s, 376 MiB | 0.16 s, 160 MiB |
| the same, 3 unknowns | 6.2 s, 508 MiB | 2.3 s, 224 MiB | 1.29 s, 530 MiB | 0.19 s, 224 MiB |

What is left is the model: a PyTorch model's own arrays are most of its memory.

## Steps after the solution

Where nothing regularizes a system, as in `mr.cg(A.N, b)` for undersampled data, it is
singular, and what rounding leaves of the residual lies in part where the operator is
zero. A step along that is as long as the operator is small there. Cartesian data of one
coil are solved in one step; a third, fourth and fifth made the image 2e5, 1e7 and 3e7
times too large, since the tolerance is only read every `check` steps. So with `lam=0` the
passes themselves make no step once the residual is below four units in the last place of
`b` (`stride` in `runtime/common/passes.h`), on a card without a word to the host. With
`lam` or ADMM's `rho` the longest step is bounded, and the last digits still help.

Where planes are solved a few at a time, those outside the object hold nothing but the
rounding of the others. Their own `b` is no measure then: each part has a tolerance made
from the whole image's, and `System.noise` says which share of it is rounding.

## Preconditioners

`M = mr.Circulant(A)` is the nearest circulant approximation of `A.N`:
`mr.cg(A.N, b, precond=M)`, `mr.admm(A.N, b, priors, precond=M)`,
`mr.ADMMBlock(..., precond=M)`, `mr.gauss_newton(E @ M, y, x0,
precond=mr.Circulant(E))`, `mr.irgnm(..., precond=...)`. `precond` also takes any
positive definite operator from the image to itself, as in bartorch.

It is a number per frequency of the image, exact in the least-squares sense (T. Chan's
circulant), with the coil maps taken in through their autocorrelation. It is made from
a few applications of the encoding's normal operator to single voxels, at the size of
the image. The solver's own terms are put in before the inverse is taken: `lam`, and
ADMM's `rho G^H G`, again whenever `rho` changes. With a subspace it is a Hermitian
matrix across the coefficients per frequency, and with several extra axes one per item.
Applying it is one pair of transforms of the image.

For a Gauss-Newton step, `J^H E^H E J + lam`, every voxel's `Re(J^H J) + eps` is
factored as `(S S^T)^-1`; the columns of `J S` are orthonormal, and `S C^-1 S^H` is the
preconditioner, with `C` the encoding's circulant averaged over the directions of these
columns. `S` is a `Mix` next to a `RealPart`, so all of it runs as compiled steps.
Models that provide products only (`TorchOp`) are solved without it.

The C++ loop tests the residual itself against the tolerance, not the preconditioned
one. The implicit gradients use the same preconditioner in their solves; there is no
gradient through it, since the solution does not depend on it.

Four CPU cores, 256 x 256, 8 coils, milliseconds (steps) to a distance from the
converged solution (`src/tests/bench_precond.py`); `lam` and `rho` relative to the
largest eigenvalue:

| | plain | circulant |
|---|---|---|
| 64 spokes, `cg`, `lam` 1e-3, to 0.1 % | 187 (50) | 74 (19) |
| 16 spiral arms, the same | 204 (37) | 54 (12) |
| 60 x 4 spokes, 4 coefficients, the same | 1770 (58) | 1219 (28) |
| 64 spokes, `admm`, total variation, `rho` 1e-2, to 0.3 % | 755 (29) | 319 (30) |
| 16 spiral arms, the same | 836 (29) | 464 (31) |
| 64 spokes, `admm`, wavelet, the same | 517 (9) | 144 (9) |
| 16 spiral arms, the same | 424 (8) | 94 (7) |

`mr.ADMMBlock` takes 2 inner steps by default with a preconditioner that is given to it
instead of 10, for the same image in every iteration; `mr.admm` ends them by the rule below. It holds 4 bytes
per voxel (`4 K (K + 1) / 2` with `K` coefficients and a real basis, 8 for a complex
one), and as much again during a solve where `rho` may change. The preconditioned
residual takes the place of the product `K p`, which nobody reads by then.

Cartesian data, 128 x 128, 25 to 30 % sampled: no gain for `cg`, up to twice the error
after the same number of steps; `admm` with 2 inner steps about twice as fast for `rho`
0.05 to 0.5, level for 0.005.

A fingerprinting fit of T1, T2 and amplitude (128 x 128, 10 steps with 10 inner ones,
`damping=1e-4`, starting from `mr.varpro` at median errors of 2.9 % and 5.3 %): plain
conjugate gradients leave the errors where they were, also with 40 inner steps; with
the preconditioner they fall to 1.9 % and 3.4 %.

`mr.admm` makes the circulant itself, from `A.N`, where it saves time: for data off the
grid and for the coefficients of a basis, from ten iterations on. The problem and what
ends its linear solves stay the same. `chosen` in `src/mrlang/_precond.py` decides; it
says no without a basis on the grid, where a solve takes one or two steps either way,
under several `rho`, with `cg_iters` or `cg_tol` given, where the solve falls apart into
smaller ones, and where the preconditioner would take more than an eighth of the free
memory. It serves one system, so its inverse is written over it: half the memory of one
that is kept. `precond=None` turns it off. `mr.cg` makes none: where the system is
singular the solution it finds would be another one.

In 3-D `A^H A` can be a NUFFT and its adjoint instead of a convolution, on an A40 for
six coils at 192³ without a basis. The circulant is made from its answers to a few voxels
all the same (64³, 4 coils, 20 iterations on four CPU cores: 6.9 to 2.7 s). On the A40
without a basis (97d039ed, `bench/preconditioned.py`):

| A40 | 10 iterations | 30 iterations | Peak |
|---|---|---|---|
| 192³, with the circulant | 1.4 s, 2.40 % off | 3.3 s, 0.86 % | 434 MiB |
| without | 1.8 s, 4.01 % | 5.4 s, 1.24 % | 352 MiB |
| 256³, with the circulant | 2.9 s, 2.38 % | 6.9 s, 0.88 % | 1024 MiB |
| without | 4.1 s, 3.81 % | 13.3 s, 1.13 % | 832 MiB |

With three coefficients, 192³ and 6 coils (6f0edcd):

| A40 | 10 iterations | 30 iterations | Peak |
|---|---|---|---|
| with the circulant | 5.3 s, 4.12 % off | 10.9 s, 1.90 % | 1284 MiB |
| without | 9.7 s, 4.87 % | 31.5 s, 2.11 % | 1054 MiB |

Inner solves that stop at a tenth, same card, 192³ and 8 coils, an iteration: total
variation 155 to 109 ms (312 MiB), generalized 162 to 118 ms (636 MiB).

`mr.ADMMBlock` makes the circulant itself too (`precond="auto"`), by the same rule, so
unrolled networks off the grid have it in training as well. Its `rho` is learned and may
differ between the layers. So the part that knows no `rho` is made once and stays with
`A.N`, and the inverse has storage of its own, one for the whole network, which is written
anew wherever `rho` changes, on the way back too. That is twice the memory of `mr.admm`'s:
8 bytes per voxel without a basis, `4 K (K + 1)` with a real one. `held` in
`src/mrlang/_precond.py` tells the size beforehand. Such a solve ends at a residual of
3e-4 of `b`, or after ten steps. At that the distance to layers with exact solves is that
of ten plain steps where these do well (`rho` 0.05) and 2 to 50 times smaller where they
do not (0.5 and 2). Layers with a fixed number of steps (`cg_iters` with `cg_tol=0`) get
none: it would bring them nearer to the solution, but save no time, and cost its memory.
There is none in a network whose memory is planned
(`mr.Unrolled(memory=)` with a denoiser), nor in `mr.FixedPoint`, whose gradient solves
to the end. Four CPU cores, 4 coils (6 in 2-D), radial, total variation, `rho` 0.5, a run
and a training step with `rho` learned (`bench/preconditioned.py --layers`); off: from
exact solves:

| Layers | run, plain | circulant | training, plain | circulant | off, plain | circulant |
|---|---|---|---|---|---|---|
| 8, 256², in 2-D | 317 ms | 86 | 662 ms | 342 | 0.52 % | 0.22 % |
| 8, 256², 3 coefficients | 1186 ms | 370 | 2364 ms | 1427 | 0.81 % | 0.19 % |
| 8, 80³ | 3.9 s, 30 MiB | 1.4 s, 41 MiB | 7.7 s, 298 MiB | 4.0 s, 293 MiB | 1.01 % | 0.06 % |
| 4, 48³, 4 coefficients | 1.9 s, 27 MiB | 2.0 s, 38 MiB | 3.9 s, 149 MiB | 3.5 s, 146 MiB | 1.89 % | 0.12 % |

The 3-D runs include making it. With four coefficients the gain is
in the error; `cg_tol=1e-3` trades it for time.

The same on the A40 at 192³ (97d039ed):

| Layers | run, plain | circulant | training, plain | circulant | off, plain | circulant |
|---|---|---|---|---|---|---|
| 8 | 2.2 s, 434 MiB | 0.8 s, 543 MiB | 4.5 s, 1325 MiB | 2.9 s, 1433 MiB | 1.93 % | 0.10 % |
| 4, 4 coefficients | 4.6 s, 1728 MiB | 2.8 s, 2309 MiB | 9.3 s, 5296 MiB | 7.7 s, 5809 MiB | 4.82 % | 0.20 % |

With 8 GB free the second case makes none: it would take more than an eighth of that. Where
`rho` is so small that the solves end at their ten steps with it too (0.012 of the largest
eigenvalue, 256³, 4 coefficients) it saves no time, only error.

Tried and left out: polynomial preconditioners (Iyer et al., arXiv 2204.10252) took
more applications of `A.N` than FISTA without, and changed the weighting of the data;
k-space weights (SigPy's `kspace_precond`) reached 10 % sooner and 1 % no sooner, for
another objective. `fista` takes no preconditioner: the proximal step would have to be
one in the preconditioner's norm. `admm` with one is faster than `fista` on the same
wavelet problem.

## Objectives of any other kind

`mr.adam(loss, x0, step=, prior=, monitor=)` minimizes any real function PyTorch can
differentiate: waveforms, pulses, whole sequences. The unknown is a tensor or a list of
them, real or complex, in single or double precision. The loop, the moments, the
schedule and the constraints are in C++ (`runtime/adam.h`, `runtime/common/adam.h`),
with the numbers of `torch.optim.Adam` (equal to 1e-12 in double precision after 200
steps). Update and projection are one pass over the arrays, in place.

What is called back depends on the loss:

- A function of the user's own: that call and its derivative, once an iteration.
- `mr.Misfit(F, y, lam=, prior=)`, `1/2 ||F(x) - y||^2 + lam/2 ||x||^2 + g(x)`, with a
  linear `F` and complex `x`: nothing, but for an energy `g` or a monitor. The gradient is
  `N x - b + lam x`, formed inside the update's pass; where the kernel has the places of
  the image apart, a CPU goes from the product through the update one place at a time,
  and no array holds the product. (The same trips as `fista`'s.)
- `mr.Misfit` with a nonlinear `F`: the model's evaluation, as in `gauss_newton`.
  PyTorch records nothing.

`Misfit` is also an ordinary function of `x`, so it can be one term of a larger loss.

Moments of a complex image of 32 MiB or more are in half precision, as the splits of
ADMM are. The first is stored as it is, the second as its root. That one changes by less
than a half resolves (`1 - beta2` is a thousandth), so it is rounded up or down by
chance, which is right on average. After 600 steps of a small SENSE problem `x` was 1e-3
from the run in full precision and the objective 17.0167 against 17.0167; bfloat16 gave
17.06. A run costs the same time.

Measured (`bench/descent.py`), 4 cores with AVX-512, 3-D Cartesian SENSE, 4 coils, ms an
iteration and MiB at the peak; the objective reached is the same in all rows:

| | 128^3 | | 192^3 | |
|---|---|---|---|---|
| `torch.optim.Adam` on `1/2 ||A x - y||^2` | 118 | 304 | 365 | 1026 |
| the same, `fused=True` on real numbers | 106 | 304 | 351 | 1026 |
| fused, with `N x - b` written by hand | 52 | 64 | 169 | 216 |
| `mr.adam`, the loss called back | 105 | 304 | 341 | 972 |
| `mr.adam(mr.Misfit(A, y))` | 19 | 65 | 79 | 164 |

The update alone, for a gradient that is given, in us: 1000 numbers 57 in PyTorch, 164
fused, 13 here (with the call for the loss); 10 million 29700, 12800 and 6700.

On an A40 (at 9329805), the same rows, ms and MiB; its update alone takes 1000 numbers
298, 241 and 40 us, 10 million 1403, 632 and 485:

| | 128^3 | | 192^3 | | 256^3 | |
|---|---|---|---|---|---|---|
| `torch.optim.Adam` | 4.6 | 304 | 16.2 | 1026 | 37.3 | 2432 |
| `fused=True` | 4.2 | 304 | 14.9 | 1026 | 34.4 | 2432 |
| fused, `N x - b` by hand | 4.4 | 64 | 11.5 | 216 | 22.5 | 512 |
| `mr.adam`, called back | 4.3 | 304 | 15.0 | 972 | 33.9 | 2305 |
| `mr.adam(mr.Misfit(A, y))` | 3.2 | 80 | 9.6 | 217 | 21.7 | 513 |

At 256^3 `Misfit` holds what the plain normal equations hold: moments in halves pay for
the product, which a card does not take apart into places.

Constraints are projections after every update (`mr.priors.Ball` for a peak limit,
`Box`, or a function). Adam scales each real number by itself, and a projection onto a
disc is not the right one in that metric: with separate scales for the real and the
imaginary part, the descent settles away from the constrained minimum. So numbers a `Ball`
ties together share one scale.

### With a model of the curvature

`mr.lbfgs(loss, x0, memory=6)` takes the same losses where they are smooth and free of
noise, and has no step to choose. It is BART's `lbfgs` (`runtime/lbfgs.h`) with three
changes:

- **The two loops run over numbers.** BART goes through the history a pair at a time,
  a product and an update each. Here one pass makes the products of the gradient with
  all pairs and one sums the direction (Chen, Wang and Zhou 2014); the products of the
  pairs with one another follow from those of the gradients. Every pair is read twice
  an iteration instead of four times, and a card is waited for a few times instead of
  twice a pair.
- **BART's `xprev`, `gprev`, `r` and `q` are gone.** The last gradient waits where the
  `y` made of it will be, the last point where `s` will be. Those places are free: the
  pair in them is the oldest, and the direction has been formed.
- **The search** (`Wolfe` in `runtime/common/search.h`) has BART's conditions, and goes
  to where the slope would be zero instead of by factors of 0.5 and 2.1. The first
  steps may be a thousand times longer or shorter than the one before, so the scale of
  the unknowns does not matter: the same iterations from `1e-6 x` to `1e5 x`.

For `mr.Misfit(A, y)` with a linear `A` everything but an energy is a parabola along the
direction, known from one `N d`. A trial is then a value of the energy, and without one
the step is exact: conjugate gradients, by a longer way. `mr.cg` is the solver for that.

The pairs of an image of 32 MiB or more are in half precision, each array in a unit of
its own. The model is built from what is stored, not from what was meant.

Values of the loss until the gradient is 1e-8 of the first (PyTorch's own rule for its
own), `mr.lbfgs` and `torch.optim.LBFGS` with the strong Wolfe search, 8 starts each:
Rosenbrock with 20 unknowns 137 to 157 and 150 to 181, a quartic with 100 unknowns 34 to
39 and 43 to 53, a logistic fit 28 to 31 and 36 to 44, to the same minimum.

`bench/descent.py lbfgs`, six pairs, the case of the table above on the CPU, ms an
iteration and MiB:

| | 128^3 | | 192^3 | |
|---|---|---|---|---|
| `torch.optim.LBFGS` | 300 | 560 | 1430 | 1998 |
| `mr.lbfgs`, the loss called back | 242 | 480 | 863 | 1296 |
| `mr.lbfgs(mr.Misfit(A, y))` | 92 | 240 | 363 | 487 |

With 1000 unknowns a value of the loss and all around it take 150 to 170 us, against 370
to 430 in PyTorch.  At 128^3 the history costs about 18 ms of an iteration. No constraints: BART has none
either, and a projection after the step would make the model wrong.

The same on an A40 (0b1e83ba), ms an iteration and MiB:

| | 128^3 | | 192^3 | | 256^3 | |
|---|---|---|---|---|---|---|
| `torch.optim.LBFGS` | 5.7 | 560 | 24.1 | 1890 | 57.2 | 4480 |
| `mr.lbfgs`, the loss called back | 5.5 | 480 | 18.3 | 1296 | 39.4 | 3072 |
| `mr.lbfgs(mr.Misfit(A, y))` | 4.1 | 256 | 13.9 | 540 | 26.6 | 1280 |

Where the encoding leaves the readout apart, `mr.lbfgs(mr.Misfit(A, y))` runs a few places
after others, each part with a history and a search of its own. That is what holds memory
here: 128 x 192 x 192, 8 coils, four cores, 359 to 86 MiB at 122 ms an iteration either way.
`mr.adam` holds five images and gained nothing from it (68 to 80 ms), so it keeps the volume
whole.

For `mr.Misfit` without `lam` or an energy it ends, whatever the tolerances, once the
gradient is the rounding of the products (four units in the last place of `A^H y`): see
"Steps after the solution". This benchmark, which sets both to zero, ended at twice the
objective at 128^3 before that.

`runtime/common/admm.h` is ADMM for small real problems in C++ without PyTorch, a
template that the caller gives its least-squares step and projections. Gradient lobes
(`runtime/design/lobe.h`) are such problems, a few milliseconds each. The loop in
`runtime/solvers.h` is the one for images.


## Real images

`cg`, `fista`, `admm`, `nmapg` and `max_eig` take a real `b` with a function of real
images (`src/mrlang/_real.py`). The arrays of the C++ loops are complex, and nothing in
these loops but inner products depends on that, so two real numbers go as one complex
one: no array is larger. Priors are called back on the real image. With a prior behind a
transform (total variation, wavelets), whose kernels take complex images, the image is a
complex one without imaginary part, which takes twice the memory; these raised an error
before. An operator of mrlang maps complex images, and so the solution is complex too.

Before, these loops ran in Python. 128^3, a product with weights as the operator, 4
cores, C++ / Python: `cg` 83 / 84 ms and 48 / 40 MiB, `fista` with an L1 norm 132 / 116
ms and 32 / 32 MiB, `admm` 244 / 277 ms and 64 / 72 MiB, `nmapg` 371 / 656 ms and 96 / 96
MiB. The loops in PyTorch are left for devices without the module, and as the reference
of the tests.

On a card, `cg` and `admm` with an encoding of a complex image around which only the
constraint to real images stands (`mr.RealImage`, or a phase inside the maps) solve on
the whole image. The product is the encoding's own, and the step that takes `a q` off the
residual drops the imaginary part (`Program::is_real` in `runtime/solvers.h`), so there is
no pass before the product and none behind it, and its last store takes `<p, q>` with the
differences of the prior. The search direction is real, so `<p, q>` needs no change.
Pairs of real numbers, half the size, stay where they save more than the two volumes
around each of their products: with several priors, with duals in full precision, or under
a budget set by hand.

## ADMM's rho

The solution does not depend on `rho`; how many iterations it takes does, more than on
anything else. BART's 0.5 suits data scaled to a maximum of about one with strong priors.
Iterations to 1 %, 96 x 96, 8 coils, of `rho` from 2 to 0.003 (a dash: not in 150):

| | 2 | 0.5 | 0.1 | 0.03 | 0.01 | 0.003 |
|---|---|---|---|---|---|---|
| total variation, Cartesian | - | 97 | 20 | 8 | 8 | 12 |
| the same, radial | - | - | 69 | 21 | 10 | 21 |
| wavelet, Cartesian | - | - | 40 | 14 | 13 | 29 |
| total variation, 4 coefficients, Cartesian | 148 | 38 | 9 | 4 | 3 | 4 |
| low rank, 4 coefficients, radial | - | 44 | 10 | 6 | 11 | 30 |

Rules that change `rho` on the way were tried first. Balancing the residuals as BART does
(`dynamic_rho`) starts from the wrong side and rarely arrives. Balancing them relative to
their sizes (`relative_norm`, Wohlberg 2017, riesling's rule) reaches 1 % in 5 to 20
iterations for total variation, 13 to 43 for wavelets, whose `rho` it makes ten times too
small, and there it does not reach 0.1 %. Spectral steps (Xu, Figueiredo and Goldstein
2017) end near the best value or ten times above, depending on where they start, and hold
four more arrays of the size of `G x`.

The best fixed value is in proportion to the prior's weight. An image and a weight twice
as large give the same iterations, so it goes with weight over image, and what is
constant is the threshold of the shrinkage, weight / `rho`, in units of the image. 42 cases
(four priors; weights of 0.1, 1 and 10 times a usual one; Cartesian and radial, with and
without a basis; 64 x 64), iterations to 1 % over those of the best of six thresholds,
geometric mean:

| threshold / image | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|
| iterations / best | 4.1 | 2.1 | 1.36 | 1.16 | 1.41 | 2.3 |

A fifth was the first choice for `rho=None`, the default of `mr.admm`. It is best for the
way to 1 % from zero; what a solve costs is products, and most are wanted beyond that. So
it was measured again, with products to 1 and 0.3 % and volumes among the cases (72 x 72
and 24 to 32 voxels an axis, lines, radial and spiral, with and without a basis), and is
a seventh now, 1.4 times the `rho`; for blocks of low rank, whose first singular value is
far above the others, a tenth (`LocallyLowRank._strength`). Products over those with a
fifth, geometric mean, planes and volumes, to 1 and 0.3 %:

| `rho` over that of a fifth | 1.4 | 2 | 2.8 |
|---|---|---|---|
| total variation, planes | 0.91, 0.76 | 0.95, 0.64 | 1.28, 0.55 |
| the same, volumes | 0.88, 0.86 | 1.01, 0.68 | 1.06, 0.69 |
| TGV, planes | 0.73, 0.73 | 0.72, 0.46 | 0.67, 0.32 |
| wavelets, planes | 1.04, 0.40 | 1.07, 0.33 | 1.45, 0.50 |
| low rank, planes | 0.78, 0.78 | 0.68, 0.64 | 0.66, 0.64 |
| the same, volumes | 0.79, 0.83 | 0.74, 0.77 | 0.79, 0.82 |

(A case that did not arrive in 100 iterations counts as three times its products there,
which makes the second numbers of TGV and wavelets rough.) Off the grid with a basis the
smaller `rho` stays the better one, by up to a third.

The image that gives `rho` its size, five steps of conjugate gradients, is then the start,
unless there is an `x0`: it was thrown away before. Against a start from zero that is 5 to
18 % fewer products to 1 %, for wavelets between 18 % fewer and 1 % more. `x` takes its
array, on every way through (`_own`), so the peak of memory stays: 37.1 MiB for total
variation at 96^3, 54.9 for four coefficients at 64^3, 57.8 for low rank, 40.2 for
wavelets, all as before within 0.3.

Both together on other data (`bench/iterations.py`: other sizes, seeds, noise and
weights, 64 cases), products over those before, to 3, 1, 0.3 and 0.1 %: total variation
0.89, 0.93, 0.86, 0.77; TGV 0.84, 0.86, 0.67, 0.87; low rank 0.84, 0.84, 0.84, 0.82;
wavelets 0.82, 0.90, 0.95, 0.51; wavelets with total variation 0.79, 0.83, 0.82, 0.63. The
worst is low rank with a strong weight on a spiral, 1.6 times as many.

One more rule that moves `rho` was tried: the dual's step over the split's, both of the
size of an image, is near one at the best `rho`, above two where it is too small and
below a half where it is too large. It tells the direction in nearly all of 22 cases, and looked
at after 5, 10, 20, 40 and 80 iterations it rescues a `rho` that is four times off. In the
form that holds no more arrays it was no better than the constant above.

What is known before a solve does not tell the losing cases apart. In 87 more cases, with
six values of `rho` each, the choice above took 1.2 times the products of the best of the
six in the mean and 2.2 times at worst. For low rank neither the weight against the
operator's largest eigenvalue nor what five steps of conjugate gradients leave of the
residual goes with the best `rho`: with the strongest weight it was a third of the chosen
one on a radial plane, and twice as large or more on radial and spiral volumes. For total
variation the operator's strength on the image, `c = <x, b> / <x, x>` after those five
steps, seemed to: `rho / (1 + rho / c)` took 1.10 times the best for 1.23 on 24 cases
that had not chosen it. On other ones it did not last: the same products over 32 cases in
planes (0.96 to 1 %, 1.00 to 0.3 and 0.1 %), and among five volumes one that took 2.5
times as many. Not built.

In `_rhos` the size of the image
is that after five steps of conjugate gradients, there where the image is not
empty. For data off the grid with a basis the
first step alone gave an image five to ten times too small, and so a `rho` as much too
large. Distance to the solution after 20 iterations, 16 x 24 x 24, 6 coils, 4
coefficients, with that and with now: spiral, total variation 12.8 to 3.3 % (23 and 37
products); radial, total variation 9.1 to 2.9 (28, 46), wavelets 78 to 21 (22, 38), low
rank 50 to 1.4 (23, 65). Images that a prior looks at one by one, such as the coefficients
of a basis, count by their mean size: the largest one alone made `rho` three to ten times
too small for 0.2 % on Cartesian data, their geometric mean three times too large on radial
data. (With the mean, a threshold of 0.2 takes 1.3 and 1.6 times the best value's
iterations to 1 % with a basis; the table above has the largest one.) Every prior says how its threshold compares with such an image:
entries shrunk together by the square root of their number, blocks by their weight over
the square root of their entries.

Of several priors each has the `rho` that fits it, where its transform can take it:
finite differences `s` times as large with a weight `s` times smaller are the same prior
with a `rho` `s^2` times larger (`_fit`), so the loops know one `rho` only. Those on the
image itself share the geometric mean of theirs. Wavelets and total variation, weights a
factor of 10 to 30 apart, distance after 15 and 30 iterations with the mean for both and
with one each: Cartesian 1.24, 0.48 and 0.29, 0.11 %, with a basis 0.60, 0.12 and 0.05,
0.02 %; radial 1.40, 0.37 and 0.28, 0.11 %. In two of eight cases, both off the grid with
a basis, the mean was closer, by up to a third.
 A denoiser or a
constraint has no threshold, and gets 0.5. `mr.ADMMBlock` keeps 0.5, since `rho` is a
parameter of a network there.

## FISTA's momentum

In a reconstruction of radial or spiral data in 3-D the normal operator is 85 to 95 % of
an iteration (`bench/noncartesian.py`), so that fewer iterations are what is left to gain.
`mr.fista` takes the proximal optimized gradient method of Kim and Fessler: the same
problem, one product and one proximal step an iteration.  Iterations to 3, 1, 0.3 and
0.1 % of the converged image, six coils, 5 % noise (`bench/momentum.py`); these cases were
not used to choose anything below:

| data | prior | FISTA | optimized |
|---|---|---|---|
| radial 36x28x32, rank 4 | low rank | 63, 107, >150, >150 | 36, 53, 72, 91 |
| spiral 32x28x36, rank 4 | low rank | 61, 102, >150, >150 | 34, 52, 71, 93 |
| spiral 32x32x32 | wavelets | 31, 66, 116, >150 | 25, 58, 120, >150 |
| spiral 28x36x32, rank 4 | wavelets, strong | 102, >150 | 93, >150 |
| Cartesian 24x32x40, rank 4 | low rank | 14, 24, 48, 83 | 11, 18, 32, 45 |
| Cartesian 24x40x32, rank 4 | wavelets | 9, 15, 27, 40 | 7, 12, 22, 31 |
| Cartesian 96x80 | wavelets | 22, 39, 63, 110 | 17, 30, 49, 68 |
| Cartesian 96x96, rank 4 | low rank | 10, 22, 37, 74 | 8, 18, 29, 40 |

Three things differ from the paper.

- **A limit instead of a restart.**  Its momentum grows until the image swings around the
  solution, and the paper then starts again.  A limit on `t` of 10, growing by 1 every 8
  iterations after the 20th, took as many iterations as the restart, a quarter more or fewer.
  It is the same for every image, so that places and frames solved apart take the steps
  of the whole, and it needs no scalar from the card.
- **FISTA's memory.**  The method keeps the gradient step and the proximal step's argument
  of the iteration before.  With weights known ahead, both are only read as one sum, which
  takes the place of FISTA's `z`.  128^3, 6 coils, rank 4, wavelets on a processor: 215 MiB
  either way, at the same time an iteration.
- **A longer step does not end in infinity.**  The method diverges once the step is above
  one over the largest eigenvalue, which is estimated from below.  0.65 of the way it goes
  beyond FISTA moves that bound to 1.096, for up to 13 % more iterations.  FISTA bears 4/3,
  and keeps the cases where the step is given by hand.

Its proximal steps are up to 2.6 times as long as FISTA's.  A denoiser that does not look
at the step would have another solution, so FISTA stays there too, and for gradients, whose
linear problem knows the proximal step at one length.  A problem with next to no
regularisation has no single solution, and neither method reaches one.  Greedy FISTA (Liang
2022) needed more iterations to 0.3 % in nine of eleven other cases.

## Time to the same accuracy

`bench/accuracy.py`: the same problem in mrlang and in bartorch (BART's solvers), 128 x
128, 8 coils, four CPU cores. The distance is to mrlang's converged image, from which
bartorch's is 1e-6 to 3e-4 away (but for low rank). Milliseconds to 1, 0.3 and 0.1 %, and the peak of memory
beside the data. A `>` is the last run that was tried, not there yet after about 1.5 s. The
radial data have 32 spokes, and with a basis 4 for each of 48 frames, of which 4
coefficients are solved for.

| | bartorch | mrlang |
|---|---|---|
| CG, Cartesian | 79, 105, 137, 1 MiB | 12, 16, 21, 1 MiB |
| 4 coefficients | 239, 472, 891, 8 MiB | 47, 102, 153, 4 MiB; circulant 32, 49, 55, 6 MiB |
| radial | 295, 574, 527, 1 MiB | 67, 98, 116, 2 MiB; circulant 30, 34, 43, 2 MiB |
| radial, 4 coefficients | > 1664, 7 MiB | 460, 642, 635, 8 MiB; circulant 180, 162, 213, 10 MiB |
| FISTA, wavelet, Cartesian | 233, 368, 608, 1 MiB | 29, 48, 68, 2 MiB |
| 4 coefficients | 581, 725, 809, 8 MiB | 67, 93, 139, 5 MiB |
| radial | 684, 1234, > 1615, 2 MiB | 125, 237, 364, 2 MiB |
| radial, 4 coefficients | > 2513, 7 MiB | 1377, > 1583, 8 MiB |
| FISTA, low rank, 4 coefficients | > 2315, 8 MiB | 54, 72, 95, 5 MiB |
| radial, 4 coefficients | > 2697, 8 MiB | 516, 858, 1322, 7 MiB |

ADMM, bartorch with BART's `rho` of 0.5 and with the one that mrlang finds:

| | bartorch, 0.5 | bartorch, our `rho` | mrlang |
|---|---|---|---|
| total variation, Cartesian | 1090, > 1618 | 230, 291, 525, 5 MiB | 21, 38, 67, 1 MiB |
| 4 coefficients | > 1812 | 451, 840, 1225, 19 MiB | 51, 113, 191, 9 MiB |
| radial | > 1549 | 837, > 1528, 6 MiB | 88, 117, 427, 4 MiB |
| radial, 4 coefficients | > 1859 | > 1574, 17 MiB | 482, 614, 870, 13 MiB |
| generalized variation, Cartesian | > 1714 | 453, > 3346, 13 MiB | 40, 87, 216, 2 MiB |
| 4 coefficients | > 1615 | 1265, 2216, 36 MiB | 58, 155, 364, 10 MiB |
| radial | > 1962 | 1287, > 1521, 13 MiB | 153, 513, 1265, 4 MiB |
| radial, 4 coefficients | > 1918 | > 1766, 35 MiB | 661, 1194, > 1506, 15 MiB |
| wavelet, Cartesian | 1660, > 1660 | 341, 1040, > 1656, 4 MiB | 28, 57, 110, 2 MiB |
| 4 coefficients | 633, 1331, > 1642 | 598, 989, > 1684, 14 MiB | 80, 140, 335, 9 MiB |
| radial | > 1528 | 1256, > 1706, 3 MiB | 106, 69, 104, 4 MiB |
| radial, 4 coefficients | > 2432 | > 1819, 13 MiB | 397, 1241, > 1509, 13 MiB |
| low rank, 4 coefficients | > 2481 | > 2266, 15 MiB | 57, 152, 284, 9 MiB |
| radial, 4 coefficients | > 1537 | > 1945, 16 MiB | 286, 400, 569, 13 MiB |

What makes the difference:

- FISTA takes the same number of iterations in both (45, 80, 140 on Cartesian wavelets):
  all of it is time per iteration.
- CG takes the same number without a preconditioner; the circulant cuts them to a half or
  a third off the grid and with a basis.
- For ADMM it is `rho` first, then the end of the linear solves, then the
  preconditioner.
- The low-rank rows of bartorch say little about its speed: BART skips blocks by a
  product without a conjugate, which zeroes some complex ones, and so ends elsewhere.
- The times differ by up to a third from run to run on this machine.

## References

| Piece | Reference |
|---|---|
| `cg`, `power`, `fista` | BART `src/iter/italgos.c` (`conjgrad`, `power`, `fista`), `src/iter/iter2.c` (continuation, hogwild) |
| `admm` | BART `src/iter/admm.c`; inner solves that end by the residual of their warm start: none of the references (BART's `cg_eps` and riesling's `aTol` are relative to the right-hand side) |
| `gauss_newton`, `irgnm` | BART `src/iter/italgos.c` (`irgnm`); bartorch `nlop/_irgnm.py`; the damping is Levenberg and Marquardt's |
| `pogm` | Kim and Fessler, J. Optim. Theory Appl. 178 (2018), algorithm 3; the limit, one array for two and the damping: none |
| `adam` | BART `src/iter/iter6_ops.c` (`adam_update_apply`), `src/iter/italgos.c` (`sgd`); defaults and bias correction of PyTorch; moments in half precision and the joined gradient: none |
| `lbfgs` | BART `src/iter/italgos.c` (`lbfgs`, `line_search_backtracking`), its history of six; loops over numbers: Chen, Wang and Zhou, NIPS 2014; the places of the last point and gradient, pairs in half precision: none |
| one scale for numbers that a constraint ties together | none |
| small ADMM template | BART `src/iter/admm.c`, with the loop of `runtime/design/lobe.h` |
| blocks and their states | bartorch `optim/_blocks.py` |
| `mr.PRIDUBlock`, `mr.pridu` | BART `src/iter/italgos.c` (`chambolle_pock`); bartorch `PRIDUBlock` in `optim/_blocks.py` |
| `mr.FixedPoint` | bartorch `optim/_fixed_point.py`; one recorded step instead of two |
| Anderson acceleration | the implicit layers tutorial of Kolter, Duvenaud and Johnson, chapter 4 |
| a step's list and its transpose | none |
| implicit gradient of a linear solve | BART `src/nlops/norm_inv.c`; bartorch `optim/_autograd.py`, `_Resolvent` in `optim/_blocks.py` |
| wavelet step, any size, with its edges | BART `src/wavelet/wavelet.c` (`wavelet_down3`, `wavelet_up3`, `coord`) |
| low-rank step, also with overlapping blocks | BART `src/lowrank/lrthresh.c`, `batchsvd.c`; blocks continue at the opposite edge here, so that the image does not fade towards its edges |
| blocks with a window in their middle | riesling `cxx/rl/prox/llr.cpp` |
| all blocks of a voxel together; sums over boxes | none; van Herk 1992, Gil and Werman 1993 |
| implicit gradients of FISTA and ADMM as the same solver, linearised | none; bartorch's `FixedPoint` (`optim/_fixed_point.py`) iterates the vector-Jacobian product of a plain step |
| derivative of singular-value shrinkage; derivative along the trajectory | none (standard formulas) |
| circulant preconditioner, by the maps' autocorrelation | SigPy `sigpy/mri/precond.py` (`circulant_precond`); BART `src/noncart/precond.c` for one coil |
| `precond=` as an operator on the left | bartorch `optim/_linear.py` |
| its version for subspaces, `rho G^H G` and Gauss-Newton; made without the doubled grid | none |
| merged vector passes, shared memory between stages | none |

The choice of `rho` by the threshold is from none of the references; bartorch's
`mean_diagonal` serves `rho` in proportion to the operator, for denoisers.

ADMM's residuals cost one more adjoint `G^H` per iteration here and two in BART:
the sums of `G^H z` and `G^H u` are kept, and the next right-hand side is made from
them.

## ADMM's inner solve

Until 2026-12-25, and in `mr.ADMMBlock` still, ten conjugate-gradient steps with a
relative tolerance of 1e-5 were the default. Milliseconds on four CPU cores until the image is within 1 % of the converged one,
total variation, 128 x 128, 8 coils, `rho` 0.5 and 0.05, with operators scaled so
that the largest eigenvalue is about one:

| Inner solve | density-weighted radial | Cartesian, 30 % |
|---|---|---|
| 10 steps, 1e-4 | 407, 91 | 287, 358 |
| 10 steps, 1e-3 (BART) | 223, 64 | 223, 716 |
| 5 steps, no tolerance | 374, 54 | 364, 472 |
| 3 steps, no tolerance | 204, 38 | 498, 674 |
| 2 steps, no tolerance | 165, 37 | never, 640 |

Fewer steps win on easy problems and stall on the undersampled Cartesian one. On
radial data without density weights, BART's tolerance did not reach 1 % within 400
iterations at `rho` 0.5, and 1e-4 stalled too. The reason is the warm start: the
tolerance is relative to the right-hand side, so once the image moves little per
iteration, the inner solve stops before it has done anything. Distance to the
solution and time after 40 iterations, 48 radial spokes, `rho` 0.05:

| Tolerance | distance | time |
|---|---|---|
| 1e-4 | 2.0 % | 115 ms |
| 1e-5 (default) | 0.06 % | 204 ms |
| 1e-6 | 0.02 % | 317 ms |

On the Cartesian and noisy radial problems tried, 1e-5 was at least as close as
1e-4 for 1.1 to 2.3 times the time, and 1e-6 was no closer.
`rho` matters more than any of this: on the radial data a value ten times smaller
was four to eight times faster.

What the warm start makes useless is a tolerance relative to the right-hand side. One
relative to the residual that the warm start leaves has neither fault: a solve ends once
the residual has fallen to a part of it (`cg_drop`, now 0.3), after ten steps at the latest, and always
does something. `mr.admm` does this unless `cg_iters` or `cg_tol` is given. Neither the
problem nor what the iterations converge to depends on it. The scalar it compares is
the one the tolerance needs anyway. Distance to the solution and products with `A.N`,
total variation, 64 x 64, `rho` 0.05:

| ADMM iterations | 10 | 20 | 40 | 80 |
|---|---|---|---|---|
| Cartesian: 10 steps, 1e-7 | 3.44 %, 100 | 1.02 %, 201 | 0.21 %, 403 | 0.019 %, 765 |
| to a tenth | 3.80 %, 38 | 1.09 %, 83 | 0.22 %, 165 | 0.020 %, 329 |
| to 0.3 | 4.59 %, 22 | 2.25 %, 43 | 0.68 %, 85 | 0.106 %, 169 |
| to 0.03 | 3.55 %, 64 | 1.04 %, 135 | 0.21 %, 257 | 0.019 %, 501 |
| radial: 10 steps, 1e-7 | 4.84 %, 100 | 2.19 %, 201 | 0.49 %, 403 | 0.081 %, 778 |
| to a tenth | 5.07 %, 45 | 2.28 %, 81 | 0.52 %, 143 | 0.081 %, 275 |

On data where ADMM itself converges fast (random, `rho` 0.3) a tenth needs about a
third more iterations than exact solves, still for a third fewer products. Milliseconds
to 0.3 % at 128 x 128 with 8 coils (`rho` 0.2 for the low-rank and wavelet
rows, 0.05 for the others), two threads, plain and with `mr.Circulant`:

| | 10 steps, 1e-5 | 3 steps | to a tenth | circulant, 2 steps | circulant, to a tenth |
|---|---|---|---|---|---|
| total variation, Cartesian | 62 | 34 | 43 | 29 | 39 |
| the same, 4 coefficients | 212 | 55 | 94 | 76 | 57 |
| the same, radial | 724 | 453 | 559 | 277 | 273 |
| generalized, Cartesian | 113 | 90 | 93 | 79 | 91 |
| the same, 4 coefficients | 247 | 97 | 115 | 107 | 93 |
| the same, radial | 783 | 604 | 755 | 311 | 285 |
| wavelet, 4 coefficients | 272 | 140 | 141 | 126 | 91 |
| low rank, 4 coefficients | 162 | 73 | 45 | 69 | 41 |

Three fixed steps are as fast here, but stalled above; the rule finds its number of steps
itself. The preconditioner is worth its memory (an image and half of one) on radial data.

The tables above are of a tenth. With 0.3, the default since, more iterations of fewer
steps get there with fewer products. Products with `A.N` until 1 % and 0.3 %, 16 to 20 x
24 x 24, 6 coils, 5 % noise, `rho` by itself, for a tenth and for 0.3:

| | circulant | without |
|---|---|---|
| Cartesian, total variation | 30, 53 and 19, 34 | 51, 85 and 33, 55 |
| Cartesian, 4 coefficients, wavelets | 10, 25 and 10, 19 | 25, 53 and 25, 46 |
| radial, total variation | 53, 90 and 37, 62 | 99, 155 and 57, 90 |
| radial, wavelets | 88, 149 and 61, 102 | 123, 199 and 94, 151 |

After 30 iterations the image is as close, or a little less (0.49 and 0.63 % for the
wavelets), for two thirds of the products. A solve then takes one or two steps, and the
limit of ten is hardly ever met.
