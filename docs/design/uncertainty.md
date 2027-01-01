# Uncertainty of whole programs

`mrlang.uncertainty` gives the covariance of what a program returns, images, maps or numbers,
from the noise in the data it reads (issue #230). Code: `src/mrlang/uncertainty.py`,
`runtime/moments.h`, `runtime/cpu/moments.cpp`, `runtime/cuda/moments.cu`, and
`transposing` in `src/mrlang/_autograd.py`. Tests: `src/tests/test_uncertainty.py`, which also
runs the card's kernels on the host. The interface is provisional.

    def program(y):
        images = mr.cg(A.N, A.H(y), lam=1e-3)
        fit, amplitude = mr.varpro(model, images, start)
        return fit[..., 0], fit[..., 1]

    y = uncertainty.Noisy(y, std=0.02, coils=psi)
    found = uncertainty.covariance(program, y, joint=True)
    found.std(0), found.correlation(0, 1), found.linearity

## The contract

**Coordinates.** Everything is in real numbers. A complex number is its real and its imaginary
part, and an output that is complex has two entries in the covariance, `"re"` and `"im"`.

**Noise.** Normal, of mean zero. `std` is the standard deviation of *one real number*: for
complex noise `n`, `E|n|^2 = 2 std^2`. A coil covariance is per real number too,
`psi = E[n n^H] / 2`, and the noise is `s L z` with `psi = L L^H`, `z` independent numbers of
variance one, and `s` the `std` by place. `C` is the covariance of all this together. Data
that were whitened have `std = 1` where whitening used the same convention. Weights for the
sampling density are not inverse variances.

**Sources.** Every argument of the program is one source, independent of the others. What the
program does with a source twice, it does with the same noise. Data that share only a part
of their noise are written as such: make them inside the program from sources that are
independent. No covariance between sources is guessed.

**What is held fixed.** Everything the program does not get as an argument. With coil maps
made beforehand the result is conditional on them; to count their noise, make them inside
the program from their data.

**The result.** With `J` the derivative of the program at the data given, entries of
`J C J^T`. For an affine program that is the covariance; else it is the first order.
It is the spread from repeated noise. It is not

- a bias: that of a regularised image is not seen;
- a posterior covariance, an inverse Hessian or a Cramér-Rao bound, though for an unbiased
  least squares fit of a signal without noise the last is the same;
- the error of a wrong model, of motion, or between scanners.

**Randomness in the algorithm** (priors that shift at random) is not noise in the data. In
`replicas` a prior made inside the program shifts alike in every run; one made outside goes on
with its shifts, and they count.

## Three ways

| Method | What it costs | When it is exact |
| --- | --- | --- |
| `"gradients"` | one gradient for each output of a voxel; no draws | to first order: for numbers (a mean over a region, with all its correlations), and for maps where a voxel depends on its own data only |
| `"probes"` | one `J v` for each draw | to first order, up to the error of the draws |
| `replicas` | one run of the program for each draw | up to the error of the draws, with no derivative and no linearity |

`error` is that of the draws, `1 / sqrt(2 K)`, for normally distributed outputs. Probes always
are. Of `replicas` it is a reference only: a threshold that one draw in a hundred passes shows no
noise at all in 37 % of runs of 100, and the standard deviation is off by 0.63 of itself, not 0.07
(exact reference by GPT, bd8b3560). No number of draws tells of what they did not meet.

The native estimate in `runtime/common/budget.h` (#230) compares the
number of pullbacks with the requested probe count. For a scalar, a
single pullback gives the derivative. For maps the planner first checks
source geometry and charges one preliminary test plus every set of the
separating family in `_apart`. A failed locality test rules out local
gradients. The test uses random weights and is not a symbolic proof of
locality. A locked gradient request on a nonlocal map raises an error.
Only `auto` can choose between first-order paths. Replica moments use
the nonlinear program every time and are never substituted for either.

The memory planner reserves space for the requested covariance entries,
the pullback seed, a requested diagnostic and factor application. It
keeps as many source gradients as the remaining budget allows. A diagonal
only needs one. A joint covariance needs at least two. To compute rows
`[a,b)` of the upper triangle, keep their gradients and stream one later
column at a time. The next panel can recompute that column from the same
primal graph. Its cost counts in the automatic decision. A diagnostic
direction is accumulated only when its row is retained. As for the
ordinary derivative, this requires a deterministic pullback on that graph.
[`Propagation.lean`](../../verification/MriVerification/Propagation.lean)
proves progress, the live slot bound and exactly one visit per requested
pair for this schedule. [The implementation tests](../../src/tests/test_uncertainty_plan.py)
enumerate every joint output count and capacity through 32 and compare
actual VJP lifetimes, values, automatic choices and diagnostics.

A single recorded pullback serves all tangent probes. For replicas the first
run determines the output sizes and already contributes to the estimate.
One quarter of the available bytes is shared across whole draw buffers.
Fixed sources, including custom laws, take precedence. Indexed Gaussian
draws can give up their buffers, largest first, as memory tightens.
An opaque reader can still materialize the whole input. Graph storage,
workspace inside the program, allocator overhead, widening temporaries
and the minimum number of gradients can all exceed the requested budget.
This bounds the gradient slots and does not guarantee a process-wide peak.

For ordinary tensor arithmetic and views, the native planner can group
up to eight tangent directions. It charges source, result and all visible
edge sizes per lane, subject to the same quarter for draw buffers. On CPU
one direction must fit the estimated per-core cache, as must the group's
inputs and outputs together. Solver transposes, custom or indexed draws,
unknown graph nodes and missing planner support stay serial. Full groups
use PyTorch's batched gradient edges. The remainder and independent
diagnostic are scalar. The native moment store consumes one group per
submission for up to 32 real output channels, in counter order. Older
moments libraries receive one submission per direction. `Propagation.probes` proves that this ordering
preserves any accumulator, assuming each lane computes the same value.
Run `python -m pytest -q src/tests/test_uncertainty_plan.py` with matching
modules on each target. Require exact agreement for every signed covariance
and diagnostic in the permutation and conjugation test, including tails.
A CUDA skip leaves device validation open.

A development check used 65 probes through `x*y + (x-y).roll(1,2).conj()`
for two complex inputs of shape `(4,h,h+1)` on one CPU worker. At `h=11`
two pairs of runs used 39–42 ms of process time at width one and 22–24 ms
at width eight. At `h=81` the larger group cost 438–502 ms against
408–409 ms serially, motivating the cache check. On this host the final
selector kept width eight for the first shape and chose one for the second.
Every covariance entry matched bitwise. This is local evidence only.

With matching modules, one CPU worker, 128 by 128 variable projection,
eight strip means and all 36 signed covariance entries, the full run
used eight gradients and eight pullbacks (0.66 s, 19 MiB additional
sampled RSS). A 2 MiB advisory target gave two gradients and 35 pullbacks
(2.36 s, 9 MiB). The largest change in a covariance was zero. These
single runs show the storage and recomputation tradeoff. Repeat on the
target card with `--device cuda` added to both commands and compare pairs
at relative tolerance 3e-5 and absolute tolerance 1e-12.

```sh
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests MRLANG_JIT=0 OMP_NUM_THREADS=1
python -m pytest -q -rs src/tests/test_uncertainty_plan.py src/tests/test_uncertainty.py
python bench/uncertainty.py varpro region --regions 8 --size 128 --save /tmp/full
python bench/uncertainty.py varpro region --regions 8 --size 128 --budget 2MiB --against /tmp/full
```

Check for an older call module warning. Such a module uses the previous
selection rule and lacks the native budget plan. Install matching
modules or rebuild with `python tools/build_modules.py --only call`.

**Numbers.** `var(w . x) = |L^T J^T w|^2`: one gradient.

**Probes.** The mean of `v v^T` over draws `v = J L z`, not centred, since their mean is known
to be zero. It has no bias as an estimate of `J C J^T`, and a voxel's block of it is positive
semidefinite. With `K` draws a standard deviation is off by `1 / sqrt(2 K)`, relative and as one
standard deviation: 50 draws for 10 %. `K` is set beforehand; there is no stopping when it looks
good, which would need another analysis. The figure is that of one voxel, not of the worst
one of an image.

**One run for all draws.** `g(w) = J^T w` is linear in `w`, so the gradient of `<g(w), v>` for
`w` is `J v`, whatever `w` is. One gradient is therefore recorded with `w = 0`, and each draw is a
gradient through that. PyTorch does this for its own operations and for mrlang's linear
operators; a solver or a fit (`_autograd.Once`) then answers with the derivative it has in
forward mode, which is one solve of its tangent equation. Nothing of the iterations is
kept. A step of an unrolled network is a list of operations in C++, whose derivative is made
from it as its transpose is (`Tangent` in `runtime/common/list.h`), at the same arrays that
were kept for the gradient; a fixed point adds up `d + J d + J J d + ...` for the change `d` that
the data make in one step. PyTorch's forward mode itself would run the program again for every draw, and
cannot run a signal model written in PyTorch, which nests it.

**Finite iterations.** Choose the derivative in the program itself. For a
prescribed two-step reconstruction write `mr.cg_steps(A.N, b, lam=0.1,
iters=2, checkpoint_every=1)`. The recorded sensitivity includes changes in
the steps, the data and the operator. Checkpointing may recompute segments
during differentiation. `mr.cg` differentiates the solution equation, even
with a short iteration cap. The test `test_one_finite_sensitivity_serves_forks_and_repeated_directions`
compares three forward and reverse applications from one program evaluation
against a dense two-column Krylov solve with shared calibration data. A
custom backward that detaches a source's pullback cannot supply probes.
Ordinary gradients for numbers and full nonlinear replicas remain available.

**Linearity.** `covariance` runs the program twice more, with one further draw of the noise
added and taken away, and gives half the difference less `J v`, relative to the noise in the
output, as `linearity`. It is large where the noise is too large for first order, where a
solver stopped before its solution, where a prior switches, and where a branch
lost its derivative (`detach`). It is a measurement along one draw, not a bound.

It also counts how far the middle of the two runs is from the output, which the difference does
not see: `x^2` at 0 has no derivative and a noise of `sqrt(2) std^2`, and is refused; at half a
`std` from 0 first order is 40 % low, and `linearity` 1.7, where the difference alone gives 0 (GPT, 472cc260).
Values of `linearity` elsewhere in this note are from before that, of the difference alone, but
for the next table.

Above 0.05 the program runs twice more with an eighth of that draw, as `derivative`. What a
bent program adds goes away with the step, a derivative that is another program's does not, and
rounding grows, so a warning comes where both numbers are above 0.1 (`derivative` is of the difference alone). SENSE with every third line
of 64 x 64, 6 coils, the magnitude of `mr.cg` after some iterations, 200 draws and repeats:

| iterations | median of draws / repeats | `linearity` | `derivative` | |
| --- | --- | --- | --- | --- |
| 3 | 1.07 | 0.49 | 0.10 | |
| 5 | 1.57 | 0.61 | 0.47 | warning |
| 8 | 1.13 | 0.50 | 0.16 | warning |
| 12 | 1.01 | 0.51 | 0.05 | |
| 40 | 1.00 | 0.50 | 0.04 | |

`linearity` alone does not tell 8 iterations from 40: most of it is the magnitude where there is
no object. For a run that is meant to stop early take `replicas`. The derivative of the steps
themselves would take a product with the encoding for every step and draw, as a repeat does, so
it would save nothing in a map.

## Draws and sums

A number comes from Philox 4x32-10 by seed, source, draw and place (as in BART's
`src/num/philox.inc`), so that threads, parts and devices do not change it beyond the rounding of
`log` and `cos`. Probes and replicas of one seed are different draws.

Seed and source are unsigned 64-bit integers. Draw numbers are in
`[0, 2**44)`. The counter rejects values outside these ranges.

**Other additive laws.** A `Noisy` subclass can override `draw` for
`replicas`. For example, with real data and unit scale:

    class Signs(uncertainty.Noisy):
        def draw(self, seed, source, number, into=None):
            noise = super().draw(seed, source, number, into)
            return noise.ge_(0).mul_(2).sub_(1)

    result = uncertainty.replicas(program, Signs(y), count=256, seed=7)

The method fills and returns the supplied contiguous buffer with the
noise, including any scaling and joint dependence. It must leave the
source unchanged, retain no buffer and reproduce a draw from the same
seed, source and number. Distinct sources need independent streams.
Each custom source uses one full source-sized buffer even under slab
processing. Every branch reads that same sample. Only the built-in
Gaussian sampler can generate pieces independently. `covariance` refuses
custom samplers and their `replicas` result has `error=nan`. Neither the
distribution nor a sampling error is inferred from a variance alone.

Check the two exact finite laws, independent simulated repeat acquisitions,
and finite-iteration sensitivity with the following command on CPU or CUDA.

    python -m pytest -q src/tests/test_uncertainty.py -k 'replica_law or repeat_acquisitions or finite_sensitivity or detached_pullback'

The repeat test fixes the true signal across a two-atom decision boundary.
It compares bias and spread with separately simulated noisy acquisitions,
and empirical interval coverage with the exact probabilities of the two
outcomes. That check does not imply nominal coverage on a clinical scan.

`add_voxel` adds the chosen products of the outputs of a voxel; for replicas around the
running mean (Welford), and `MERGE` joins the sums of two parts (Chan, Golub, LeVeque). A part
without draws is left out of a merge. At most 32 outputs of a voxel are taken jointly,
variances for any number.

How exact that is, against the same sums in double precision (2026-12-31, a processor; 4 coils,
50 draws, covariances of three complex outputs; `test_uncertainty.py` keeps one case):

| | off by, relative to the variances |
| --- | --- |
| noise in the data from 1e-30 to 1e30, standard deviations of the outputs from 1e-19 to 1e17: draws | 1e-7 |
| the same: maps from probes | 1e-6 |
| the same: numbers from gradients | 2e-7 |
| best combination of 32 coils whose covariance has a condition from 1e2 to 1e8, gradients | 2e-7 |
| replicas, standard deviation 1e-4 / 1e-5 / 1e-6 of the mean, 100 runs | 3e-4 / 3e-3 / 5e-2 |

So the units of data and maps do not matter. The sums are variances in single precision: above
some 1e18 for a standard deviation they are not finite, which is said and gives nan; below 1e-20
they lose digits, and at about 1e-23 they are zero without a word. Outputs whose noise is less
than a millionth of them are at the end of single precision themselves; the mean of the
replicas, in the same precision, then adds an error of a few percent, below the 7 % that 100
runs leave. Sums in double precision would take twice the memory of the maps and mend cases
that no scan has.

The program must not write into its data (`y *= w`) for a derivative by them: that is refused,
and `replicas` allows it.

A draw is as large as the data, with many coils more than all else that a program holds. From
256 MiB on, or from a quarter of the memory there is, it is therefore not made at once
(`src/mrlang/_drawn.py`): the program, or its derivative, gets a tensor without values, and an
operator that is a sum over the coils, such as the adjoint of an encoding, has the numbers of a
coil made as it comes to it. They are the same numbers, since each depends on its place alone.
What else reads the tensor gets the whole draw. Counted on a processor, 8 coils, 8 echoes, in
MiB beside the data, which are 32 (256 x 256, CG for each echo and then the fit) and 8 (128 x
128, straight to the samples):

| | the program once | probes, before and in parts | replicas | mean of a region |
| --- | --- | --- | --- | --- |
| CG for each echo, then the fit | 31 | 66, 34 | 64, 33 | 73, 48 |
| straight to the samples | 10.6 | 19.5, 9.9 | 17.5, 9.5 | |

A gradient by the data, for a number, is still as large as they are. On a card, what takes more
than `mr.memory(budget=)` in the end is said in a warning, with both sizes: the budget is kept
by every operator and solve, not by what a program of the user's own holds between them.

Memory includes the graph of one run, a bounded group of directions and outputs,
and the chosen sums. No full Jacobian or covariance between voxels is formed.
Joint covariances of `T` numbers retain at most `T` source gradients.

## What is supported

Checked in `test_uncertainty.py`, on a processor in single precision.

| In the program | Numbers | Maps | |
| --- | --- | --- | --- |
| PyTorch operations, mrlang's linear operators, NUFFT | yes | yes | |
| `mr.cg` | yes | yes | converged; a run cut short has the derivative of its solution, and a warning says so where that matters |
| `mr.fista`, `mr.admm` with L1 or total variation | yes | yes | where a prior made the image flat, first order can be far off |
| the same with wavelets that shift at random | approximate | approximate | the derivative is that of the mean over shifts. In an object of 32 x 32, against repeats: median of the standard deviation 2.5 % low, single voxels up to some tens of percent off, `linearity` 0.7. Take `replicas` |
| `mr.varpro`, `mr.gauss_newton`, `mr.irgnm` | yes | yes | leaves out the second derivatives of the signal model times the misfit that remains, those by the unknowns and those by what the model is made of (known maps, flip angles). Counted in full, since 2026-12-29: how an encoding (coil maps, field map) changes the direction in which no misfit may be left, `(dE)^H (y - F(x))`, and the same for a model written in PyTorch that is linear in its unknowns. Before, `gauss_newton` with noisy coil maps had a derivative of the wrong size wherever a misfit stayed. One mixed second derivative without the one by the unknowns would be worse than none: they cancel where a parameter only scales an unknown |
| `mr.gauss_newton`, `mr.irgnm` on the samples of all echoes, alone, with L1 or with `mr.admm` inside | yes | yes | maps without the images in between. The linear solves have to converge: with too few of their iterations `linearity` is above one. `irgnm` has the derivative of its last step. With wavelets that shift at random as above |
| `mr.Unrolled`, `mr.FixedPoint`, `mr.pridu` | yes | yes | of all that has a gradient in C++, networks included; also where a few places are solved after others. Not along what is learned. A few steps of ADMM with total variation keep many differences close to the threshold, where first order is short: an ellipse of 128 x 128 with noise of a fifth of the threshold had a median standard deviation 26 % too low, and `linearity` 0.6 |
| `LocallyLowRank`, `LocallySparse` whose blocks give the middle of what they read, in the steps above | yes | refused | only the transpose is written |
| `mr.lbfgs` | refused | refused | no derivative by the data |
| `tools.nlinv`, its coils in `mr.Sense` as kernels or maps | yes | yes | run to its end (`iters=32, alpha_min=1e-2, cg_tol=1e-2` for 16 lines): BART's 8 steps end while the image still changes, and the derivative of the last one is then far off. Also at the end that derivative leaves out the curvature of the model times what is left of the data, see below. Take magnitudes: the phase is shared freely between image and coils |
| `mr.FieldCorrected` with a field map from the data | yes | yes | see below. The readout times are taken as known: a gradient to them is refused |
| GRAPPA calibration | refused | refused | it has no gradient by its calibration data: take `replicas` with the calibration inside the program |
| `mr.Dictionary.match` | refused | refused | the best atom jumps: its values have no derivative, and what a program returns of them is refused where `check` is on. Either take `replicas`, whose spread has the steps of the dictionary in it, or let `mr.gauss_newton` start at the atom: the fit has a derivative, that of the likeliest values between the atoms |
| `mr.Dictionary.project`, `priors.InDictionary` | not checked | not checked | the derivative holds the atom fixed, so noise along the atoms' own change is left out: take `replicas` |

What is refused says so and names `replicas`, which runs anything.

## What is proved, and what is not

The statements are in `verification/MriVerification/Uncertainty.lean` (#235, tracker #173):
the covariance of an affine map and of a chain, the counterexample for shared noise, complex
noise and whitening, the variance of a number from one gradient, the transpose of a
transpose, that probes have no bias, that chosen entries are those of the whole matrix and
blocks stay positive semidefinite, and that sums in parts are the sums of the whole.

They are about real numbers and about these formulas. Not proved, and only tested: the C++ and
CUDA code, rounding, that Philox is as good as independent normal numbers, that a solver
has converged, that a program is nearly linear, that the noise is what `Noisy` says, that a
voxel depends on its own data only (found out for every pair with random weights at the data
given, not derived from the program), and that what
`transposing` records is the gradient the theorem is about. The processor's draws, factor and
sums were compared with the statements on 400 random cases in double precision, to 2e-7.

## Time and memory

A processor with 4 threads, 256 x 256, 8 coils, 8 echoes, twofold undersampling: CG for each
echo, then a T2* fit; joint standard deviations of rate and amplitude. Memory is above
what the process had before.

| | Time | Memory |
| --- | --- | --- |
| the program once | 0.17 s | 14 MiB |
| 50 probes | 12.7 s | 153 MiB (then; as below since) |
| 50 replicas | 11.7 s | 48 MiB |

Both give the same standard deviations (median ratio 1.000, 14 % spread, which is what 50
draws each give). So for a program that is little more than linear solves, probes save no
time: a tangent solve costs what the solve did. Replicas are as good here.
Gradients are what saves: the mean of both maps over a region took 1.8 s, and 50 replicas
36 s on the same, busy, machine, for a figure that is still 10 % uncertain.

A nonlinear solve is another matter, because a draw needs one linear solve and a replica
all of them. 16 x 16, 8 echoes, 4 coils, one thread, rate and signal straight from the
samples: 100 probes in 0.6 s and 100 replicas in 9 s with `mr.gauss_newton`; 1.6 and 22 s
with a sparse `mr.irgnm`; 8 and 63 s with `mr.admm` inside. Median standard deviations agree to
0.7 %, and those of single voxels as far as 100 draws go.

What PyTorch hands out at the peak, beside the data (32 MiB), for both programs at 256 x 256,
with the check at the end:

| | replicas | probes | mean of a region |
| --- | --- | --- | --- |
| CG for each echo, then the fit | 64 MiB | 66 MiB | 85 MiB |
| straight to the samples (four times that of 128 x 128) | 76 MiB | 78 MiB | |

These solver transposes use one draw at a time and one array for it. The
recorded `J^T w`, as large and never read, is not kept (`_Along`), the check draws into the
same array, and the recorded program is given back before it. With a draw for the check and
these it was 172 and 150 MiB on an A40, where replicas had the same 64 and 76.
`test_draws_hold_the_data_once` counts it.

On an A40, 256 x 256, 8 coils, 8 echoes, 20 draws (`bench/uncertainty.py`):

| | the program once | replicas | probes |
| --- | --- | --- | --- |
| CG for each echo, then the fit | 0.04 s | 0.73 s | 0.43 s |
| straight to the samples | 0.69 s | 13.84 s | 3.18 s |

The median ratio of the standard deviations was 0.98 to 1.00.

With `mr.memory(budget=)`, echoes at 3328 x 3328, where a draw of all coils at once took
10563 MiB: a coil at a time with 8 GB, and a warning with 4 GB, which is less than the program
took by itself with 8 GB.

| A40, 8 GB | the program once | replicas | probes |
| --- | --- | --- | --- |
| CG for each echo, then the fit | 5.5 s, 4563 MiB | 115 s, 4901 MiB | 155 s, 5155 MiB |

Straight to the samples at 3072 x 3072, 4 draws: 672 s and 6120 MiB with 8 GB, where a draw of
all coils at once took 671 s and 10728 MiB (the program once: 191 s, 5616 MiB). 4 repeats: 763 s
and 5904 MiB.

A draw takes as long as a replica here. What probes have on top is the same for any number of
draws: a gradient that finds out whether voxels are apart, and three runs' worth for
`linearity` (`check=False` leaves these out). That gradient is one, of random weights on half
of the voxels, with linear solves that end at 0.1: 0.5 s where two exact ones took 1.5 s
(256 x 256, one core, echoes; 3.6 and 6.7 s straight to the samples).

It can only turn a program down. One coupling, `y = (x0 + x1, x1)`, passes three of four such
masks, and one gradient would then give the variances 1 and 4 for 2 and 1 (found by GPT on
#335; the two random signs before it passed one of two). So a program that passes, a fit, has
to pass with sets of voxels of which one has the first and not the second voxel of every pair:
19 gradients for 256 x 256 voxels, 27 for a volume of 256 (`_apart`, Sperner's theorem). Each
has to be zero outside its set, exactly. Where that and the gradients for the result are more
than the draws asked for, the draws are taken. The weights are random numbers from `seed`: a
program made for one seed, with two couplings that cancel for just its weights, passes (GPT on
#335); one that does not know the seed does not. With 256 x 256 voxels and 8 echoes on one core,
a Gauss-Newton fit takes 4.2 s with the check, and 50 draws of it 10 s.

Every solver, 50 draws against 50 repeats, so equally exact, 8 coils, one core
(`bench/uncertainty.py`). The memory is that of the process, to a few MiB. 256 x 256, and
64 x 64 for the two that go straight to the samples of 8 echoes:

| | once | repeats | draws | median ratio of the standard deviations |
| --- | --- | --- | --- | --- |
| `cg` for each echo, then a fit | 1.0 s | 57 s, 75 MiB | 50 s, 82 MiB | 0.99, 1.00 |
| `fista`, L1 | 0.3 s | 17 s, 10 MiB | 20 s, 10 MiB | 1.00 |
| `admm`, total variation | 0.8 s | 43 s, 40 MiB | 50 s, 14 MiB | 0.93 |
| 10 steps of ADMM, `Unrolled` | 0.2 s | 12 s, 45 MiB | 22 s, 26 MiB | 0.93 |
| `pridu`, total variation | 0.9 s | 45 s, 96 MiB | 63 s, 30 MiB | 0.93 |
| `FixedPoint`, L1 | 0.1 s | 5 s, 10 MiB | 8 s, 14 MiB | 1.00 |
| `varpro` | 0.1 s | 9 s, 17 MiB | 2.6 s, 18 MiB | 1.00 |
| `gauss_newton` on the samples | 1.4 s | 75 s, 7 MiB | 13 s, 8 MiB | 0.98, 1.00 |
| `irgnm` on the samples | 1.7 s | 88 s, 6 MiB | 11 s, 7 MiB | 0.99, 1.00 |

The same on an A40, 1024 x 1024, and 256 x 256 for `irgnm`; what PyTorch hands out at the peak:

| | once | repeats | draws | median ratio |
| --- | --- | --- | --- | --- |
| `fista`, L1 | 0.33 s | 9.9 s, 112 MiB | 10.9 s, 124 MiB | 1.00 |
| `admm`, total variation | 0.46 s | 22.9 s, 128 MiB | 25.9 s, 144 MiB | 0.93 |
| 10 steps of ADMM, `Unrolled` | 0.11 s | 5.4 s, 128 MiB | 11.4 s, 232 MiB | 0.93 |
| `pridu`, total variation | 0.58 s | 21.6 s, 132 MiB | 34.7 s, 304 MiB | 0.93 |
| `FixedPoint`, L1 | 0.05 s | 2.4 s, 112 MiB | 3.7 s, 144 MiB | 1.00 |
| `varpro` | 0.05 s | 2.4 s, 240 MiB | 0.36 s, 244 MiB | 1.00 |
| `irgnm` on the samples | 0.78 s | 38.9 s, 72 MiB | 4.8 s, 74 MiB | 0.99, 1.00 |

So draws win where the program is not linear, by 3 to 8 times. For one image repeats are as good
or up to twice as fast, and for `Unrolled` and `pridu` they take about half the memory on a
card: take `replicas` there. (These two rows are with #362, before it 304 and 312 MiB.)

The 7 % are what a first order leaves out, not a wrong derivative. The noise carries
differences over the threshold of total variation, and with less noise they go away
(`Unrolled`, 128 x 128, 100 draws and repeats around the same data):

| noise of the data | 2e-3 | 1e-3 | 5e-4 | 2e-4 |
| --- | --- | --- | --- | --- |
| median ratio | 0.93 | 0.97 | 0.99 | 1.00 |
| `linearity` | 0.16 | 0.09 | 0.05 | 0.02 |

Five times the weight, 1e-3 with noise of 2e-3, makes much of the image flat: the draws are
29 % too low there, and `linearity` is 0.6. The same `linearity` can come with a smaller error
(`irgnm`: 0.18 and 1.4 %), because it is over the whole image and along one draw.

`covariance` does not go over to replicas by itself. Probes were at worst level with them in
time and in memory, and what the two find is not the same number where a program is not
linear: a choice by the clock would make a result depend on the machine's load. It takes
gradients where there are fewer outputs than probes, and names replicas where a derivative is
missing.

## Coils found in the same data

A program that finds its coils and uses them has the scan's noise twice. Nothing has to be
declared for it: `y` is one source, whatever reads it. Simulated, 6 smooth coils:

| | standard deviation of the image, in that of a real number of `y` |
|---|---|
| 48 x 48, every second line and 16 middle ones, noise 2e-3: scan alone | 1.80 |
| the same, coils from the same data, 60 repeats | 1.80 (the coils alone: 0.03) |
| 32 x 32, every second line, coils from a scan with ten times its noise: scan alone | 2.25 |
| the same, both, 200 repeats | 3.66 |
| the same, both, `probes` | 3.45 |

So maps as smooth as those of `nlinv` add little to the noise of an image unless their data are
much noisier than it. The 6 % are the derivative of the Gauss-Newton step: for the coils' part
alone it is 18 % off a difference of two runs, with any size of the difference. `linearity`
shows it (0.19 and 0.27).

Coils of one noisy calibration scan in two scans, the second with 0.6 of the first one's signal
(the last case above, 200 draws and 200 repeats): the images have a correlation of 0.29
(repeats 0.30), and none with the coils held fixed. The coils' noise cancels in the logarithm
of their ratio, whose standard deviation is that with fixed coils (median voxel 1.00 of the
repeats); taken as independent it would be half as large again. 4.6 s for the draws and 97 s
for the repeats, on one core.

## A field map found in the same data

The segments of `mr.FieldCorrected` are fitted outside PyTorch, and an echo train has kernels
of its own, so neither has a derivative by the field map as it is written. None is needed: a
sample at time `t` has the phase `exp(2 pi i f t)`, so whatever applies the encoding `A`,

    dA x = T A (df x),    T = 2 pi i t for every sample,

and the gradient by `f` is `Re(conj(x) A^H T^H g)`: one more run of the kernels there are, with
no array for a segment (`_autograd._ByField`). It is once differentiable. 256 x 256, 8 coils,
an echo train of every second line, counted on a processor: 20 steps of CG 11.5 MiB, with the
gradient by the field map 21.3 MiB, twice the time.

Two echoes 2 ms apart, CG for each, the phase between them as the field map, and a third
scan corrected with it, 32 x 32, 4 coils, noise 2 % of the data; median standard deviation of
the corrected magnitude, where repeats are 400 and 200:

| | scan alone | with the field map's noise | repeats | `linearity` |
|---|---|---|---|---|
| every second line of an echo train of 20 ms | 0.0148 | 0.0412 | 0.0419 | 0.08 |
| spiral, 8 interleaves of 20 ms | 0.086 | 0.092 | 0.087 | 0.22 |

In the echo train the field map brings most of the noise. The spiral leaves out the corners of
k-space, and is the less linear of the two: single voxels are up to 20 % too high there.

One field map for two scans, the second with 0.6 of the first one's signal, 16 x 16, noise 1 %:
the two images have a correlation of 0.76 (repeats 0.76), and the logarithm of their ratio a
standard deviation of 0.0152 (repeats 0.0152). Taken as independent it would be 0.031. Nothing
is declared for this either: the echoes are one source that both read.

What an encoding is made of was gone through for gradients dropped without a word (33 inputs,
forward, adjoint, normal operator and CG, against differences): maps, kernels, weights,
positions, bases, phases, segments and point spread functions have theirs. GRAPPA's calibration
and the positions of ramp resampling are refused by name.

## One scan against many

`bench/uncertainty_scans.py`: maps of R2 and of the signal's size from a simulated multi-echo
scan, 32 x 32, 6 echoes, 6 coils, every second line and 16 middle ones, the coils by `nlinv`
from the first echo inside the program. 100 scans, each with its own noise; the standard
deviation from one of them (100 probes, mean of 3 scans) over that of all, inside the object:

| | noise of R2 | ratio R2, signal | correlation of the two, one scan and all | 95 % intervals that hold the mean of all, R2 and signal |
|---|---|---|---|---|
| reconstruction, then fit | 0.7 % | 1.01, 1.00 | 0.85, 0.85 | 95 %, 95 % |
| | 3.5 % | 0.99, 1.00 | 0.84, 0.85 | 94 %, 95 % |
| | 10.6 % | 1.00, 1.00 | 0.85, 0.85 | 95 %, 95 % |
| straight to the samples | 0.7 % | 0.99, 1.00 | 0.82, 0.82 | 95 %, 95 % |
| | 3.3 % | 0.99, 0.99 | 0.82, 0.83 | 94 %, 94 % |
| | 9.8 % | 1.01, 1.00 | 0.83, 0.82 | 95 %, 94 % |

With total variation in the reconstruction (`prior`, 60 scans), at weights that take the noise
of R2 down by 10 to 60 %, the ratios are 1.00 to 1.05, and the intervals hold the mean of all
scans in 94 to 97 % of the voxels. The bias of the prior is not in them either.

The mean over 8 x 8 voxels, by its gradient: ratio 0.99 to 1.00 for R2 and 0.93 for the
signal, where 100 scans know the standard deviation to 7 %.

An interval is for noise alone. The coils that `nlinv` finds are a little off with any noise,
and so is the size of the signal: with the least noise by 2.3 to 2.5 standard deviations of a
voxel, and the intervals held the true signal in 64 to 66 % of the voxels, and never for the
mean of the region. With the true coils both are as they should be (95 %, and 92 to 96 %). R2,
in which the coils cancel, was hardly touched.

`linearity` is over the whole image: with the most noise it was 3 and 8 for R2, from the voxels
beside the object, while the ratio inside was right.

## Next

- Simultaneous probes through solver and other opaque transposes require independent batched derivative rules (M5).
- The derivative of a converged Gauss-Newton fit with the curvature it leaves out (M4).
