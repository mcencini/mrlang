# Signal equations that a user writes

A user has a formula for the signal of a voxel and writes it in PyTorch:

```python
def ivim(x):                                   # (..., 4) -> (..., b-values)
    s, f, d, fast = (x[..., i : i + 1] for i in range(4))
    return s * (f * torch.exp(-b * fast) + (1 - f) * torch.exp(-b * d))

x = mr.gauss_newton(E @ mr.SignalModel(ivim), y, x0)
```

Before, PyTorch differentiated it by each unknown in turn and all derivatives were held: images
times unknowns times contrasts, 7 GiB for a diffusion tensor with 31 contrasts at 128³.  Now the
function is read once, and the runtime works out signal and derivative together, voxel by voxel, in
every product.  Nothing of the size of the derivative exists.

## From the function to a program

1. **Reading** (`src/mrlang/_equation.py`).  The function runs once on a stand-in whose entries are
   names of numbers, not numbers.  All voxels have the same names, so this takes 1 to 1.5 ms whatever
   the size of the image.  What comes out is the arithmetic of one voxel as a list of operations.
2. **Simplifying and differentiating** (`runtime/formula_writer.h`).  Equal operations become one,
   constants are folded.  The product with `J` carries a change along with the values; the product with
   `J^H` goes back through the operations, a contrast at a time, and through what the contrasts
   share once at the end.
3. **Placing**.  Operations come when a contrast needs them, so that few numbers are alive at a time;
   products and sums become one step, a sine and cosine of the same angle too.  Each number gets a
   register.
4. **Running** (`runtime/cpu/formula.cpp`, `runtime/cuda/formula.cu`).  One kernel runs any program.
   A processor does each step for 32 to 256 voxels at once, whose registers stay in the first cache.
   On a card a thread does one voxel, with its registers in shared memory.

Nothing is compiled on the user's machine.

## Products with a large matrix

A regression with a thousand features, a small network in every voxel or a distribution of
many rates is a product with a large matrix, a function of each result, and a product with
another matrix:

    y = shape(x @ turns.T + shift) @ weight

One by one these would be tens of thousands of steps. The reader keeps such a product as it
is, from 32 columns on (`_Rows` in `_equation.py`), while the function only shifts and
scales it and takes a cosine, sine, `tanh`, `exp` or `relu` of it. A second matrix makes one
step of it, with the numbers in a table that all voxels share (`Table` in
`runtime/formula.h`). Anything else done with the product writes it out as before.

The step has three forms: the sums, their change with a change of `x`, and the way back. The
writer takes them where it takes the slope of other operations, so all programs have them.
Where the sums and their derivative are needed for the same `x`, and the derivative does not
wait for the sums, they are one step, as the angles are the same.

A processor takes the rows one after another for four registers of voxels, whose sums stay
in the first cache. A card's thread takes 16 or 32 rows at a time for one or two voxels, in
registers; a block first copies the next 1000 numbers of the table to its shared memory, so
that its threads read the global memory once between them. The angles want a table's numbers
input after input, and the sums want them row after row: a card has them both ways, and a
thread keeps its sums in registers until the last row. Nothing that has the size of rows
times voxels exists.

A thread gets the registers of its kernel's largest branch, used or not, and they decide how
many blocks a processor of the card runs. So there is a kernel for up to 4, 8, 16 and 24 sums
and one for any number (`Room` in `runtime/formula.h`), each told how many blocks are to
fit. Images are read where they are needed, often again, and a voxel's place is worked out
each time. So axes that follow each other in every array are made one (`brief`): dividing a
voxel's number by the sizes of an image took as long as 1000 rows.

The fewer registers a program needs, the more voxels are on a card at a time. Two rules keep
them few. Of the numbers a step needs, the one that takes the most steps to come to is
worked out first: a long sum then adds up as it goes, and its terms do not wait for each other.
And what was read may be read again, so it takes no register during a table's rows. That tells
how few registers there may be (`read_again`). With that number the steps are laid out once more,
and what was read stays as long as there is room: what is needed last goes first (`keep`, Belady's
rule), as long as as many voxels fit on a card (`blocks_of`). The regression with 10 complex
contrasts needs 22 registers a voxel, and 43 with its gradient, where all that is read would take
20 alone.

Outside a table's rows most of a card's time is waiting: for a step, for the registers it reads,
for an image. So up to four steps that need nothing of each other are done at once (`at_once`).
Sums and products of any kind go together, as each is `+-x y + z`; so do readings, and writings. The
writer moves steps up to make such groups where registers allow it (`together`). And where
voxels have one axis the address of an image is in the step itself, so that nothing has to be read
to find it.

What a step gives may lie where its inputs were (`LATE`). Beside very many rows even the other
steps cost little: where it saves enough registers (`cost`), what is needed later is worked out
again after them.

`tools.PERK` is written this way ([perk.md](perk.md)).

## The best row, and a row by its number

    index = (x @ rows.mH).abs().argmax(-1)
    y = numbers[index]

are two more steps with a table, NEAREST and TAKEN in `runtime/formula.h`. For the first,
real or complex, no scores are kept, and where the rows are of norm one most are left out by a
bound that does not change the answer ([dictionary-matching.md](dictionary-matching.md)). The second
serves lists that are looked up by any whole number, such as a curve between two of whose entries
an equation interpolates. Neither has a derivative by the number: it jumps.

`mr.Dictionary` is written this way.

Tables are kept by their numbers as long as an equation uses them, so a fit that reads its
function again at every step does not copy them, or put rows into groups, again.

## The normal operator of a fit

`J^H E^H E J` is worked through some contrasts at a time where the encoding leaves them apart:
images of these, the encoding's normal operator, back to the unknowns.  Only these images are held.
Together they take 16 MiB on a processor and 256 MiB on a card, or one contrast if that is more.  The
encoding of a contrast is kept for the next product; a mask stays as small as it was given.

The gradient and the misfit of a step are made the same way (`_formula.Normal.compare`): beside
`E^H y` a fit then holds no images of all contrasts, neither the signal nor what the encoding makes
of it.

An encoding that mixes the contrasts (a subspace, for one) gets all their images at once.

## What is read

Known maps (a B1 map, say), complex numbers, `torch.where`, products of matrices, `einsum`, sums,
stacking, indexing, also by whole numbers of the voxel's own, `argmax`, writing into arrays the function made itself, and the usual functions: `exp`,
`log`, `sqrt`, `sin`, `cos`, `tanh`, `erf`, `atan2`, powers and what is made of them.

PyTorch runs a function as before if it

- decides by the values with `if`, or mixes voxels;
- needs a gradient by an array it closes over;
- is a network, or longer than 2^18 operations; on a card, if it needs more than 384 registers, or
  1408 with a table;
- brings its own derivative (`jacobian`, `A_jvp`, `A_vjp`);
- has unknowns that are not `float32`, or more than four axes of voxels.

Gradients of a solve by its data go through as for any other operator.

## Times

Processor, Xeon 2.1 GHz, 4 threads, AVX-512; ms / MiB at the peak beyond unknowns and data, result
included (`src/tests/bench_formula.py`), 128³.  *Held*: PyTorch's derivatives, as before.

|  | IVIM: 4 unknowns, 9 b-values | tensor: 7 unknowns, 31 contrasts | sodium, two pools: 5 unknowns, 16 contrasts |
| --- | --- | --- | --- |
| signal, equation | 33 / 144 | 104 / 496 | 73 / 256 |
| signal, PyTorch | 163 / 360 | 433 / 1241 | 855 / 920 |
| `J d`, equation | 43 / 208 | 127 / 608 | 109 / 336 |
| `J d`, held | 73 / 209 | 363 / 610 | 140 / 332 |
| `J^H v`, equation | 27 / 32 | 54 / 57 | 77 / 41 |
| `J^H v`, held | 34 / 96 | 241 / 168 | 95 / 120 |
| working out the derivatives, held only | 1906 / 1326 | 7084 / 7502 | 10521 / 3726 |
| normal operator with 8 coils, equation | 714 / 222 | 2529 / 341 | 1214 / 269 |
| normal operator with 8 coils, held | 631 / 1658 | 2767 / 5432 | 1206 / 2848 |

Whole fits, three Newton steps with at most 20 iterations of CG each, eight coils, undersampled:

| | held | equation | error held / equation |
| --- | --- | --- | --- |
| IVIM, 96 x 128 x 128, 9 b-values | 40.7 s / 3654 MiB | 36.6 s / 1657 MiB | 0.1625 / 0.1625 |
| tensor, 64 x 96 x 96, 31 contrasts | 49.6 s / 5948 MiB | 28.6 s / 2113 MiB | 0.0560 / 0.0556 |

Three steps are not a finished fit; they are the same work for both.  What was left of the memory
were mostly the images of all contrasts, of the data, the signal and the misfit, and those of the
coils for all of them.  Since 2026-12-28 only `E^H y` is held for all contrasts.  Two unknowns, 31
contrasts of 64 x 96 x 96, 8 coils, points at random (139 MiB for one series of images): `irgnm`
175 MiB for 1142 before, `gauss_newton` 206 for 1115, in the same time.

Results agree with double precision to about 1e-7.

An A40, 192³ (f19e7f75).  The held derivatives themselves are not in these peaks: 8 bytes an
unknown, contrast and voxel, 1.9 GiB for IVIM and 11 GiB for the tensor.

|  | IVIM | tensor | sodium |
| --- | --- | --- | --- |
| signal, equation | 6.1 / 486 | 11.8 / 1674 | 11.6 / 864 |
| signal, PyTorch | 14.2 / 1216 | 38.6 / 4194 | 33.8 / 3078 |
| `J d`, equation | 6.8 / 702 | 20.1 / 2052 | 20.9 / 1134 |
| `J d`, held | 9.9 / 702 | 49.0 / 2052 | 21.2 / 1134 |
| `J^H v`, equation | 3.3 / 108 | 14.6 / 190 | 25.4 / 136 |
| `J^H v`, held | 6.7 / 324 | 28.1 / 568 | 13.7 / 406 |
| working out the derivatives, held only | 153 / 4482 | 563 / 25299 | 610 / 12339 |
| normal operator with 8 coils, equation | 94.9 / 864 | 336 / 1107 | 197 / 945 |
| normal operator with 8 coils, held | 275 / 676 | 1418 / 1594 | 562 / 972 |

## Mixed second products on CPU

For a smooth voxel equation, `SignalModel.second_order(x, d)` returns
a reusable linear operator B. Applying it to a real direction v gives
D²F(x)[d,v]. Its real adjoint `B.H(w)` gives the Hessian of the real
pairing with a fixed complex image w, applied to d. For example, the
exact Hessian of half the squared error includes the residual term.

```python
import mrlang as mr
import torch

t = torch.tensor([0.1, 0.3, 0.75, 1.25])
model = mr.SignalModel(lambda p: p[..., :1] * torch.exp(-t * p[..., 1:]))
x = torch.ones(8, 8, 2)
d = torch.full_like(x, 0.25)
data = torch.ones(4, 8, 8, dtype=torch.complex64)
J = model.linearize(x)
B = model.second_order(x, d)
hessian_d = J.H(J(d)) + B.H(model(x) - data)
```

The default path traces a PyTorch JVP on fake tensors with FX and
reads the resulting tangent equation. Alternatively pass
`jvp=lambda p, v: ...` with contrasts last, providing the actual
directional derivative of the model. This is required for models
that declare their own Jacobian or derivative products. The caller
is responsible for the rule's correctness. Both paths bind d as a
known voxel map. The existing native formula writer differentiates
the tangent equation with respect to the point and schedules forward
and adjoint products. Replaying B requires no dense derivative and no
further calls to the Python equation.

Use detached float32 CPU arrays shaped `(*spatial, channels)` with
one to four spatial axes. The operator copies the point and direction.
Keep other captured arrays fixed. Supply a pure, deterministic equation
on a smooth domain. The reader rejects unsupported operations such as
branch selection and table lookups. It cannot certify smoothness or
finite arithmetic at the supplied values. FX operator decompositions
vary by PyTorch version. If the traced tangent cannot be lowered, an
explicit smooth JVP can still work. This API computes fixed-direction
products and makes no guarantee about differentiating the operator
construction, learned captures or higher derivatives of solver programs.

Run `python -m pytest -q src/tests/test_signal_curvature.py` with the
CPU formula library. The tests compare complex mixed products against
four-corner differences and the full least-squares Hessian product
against double-precision reverse differentiation.

## Stationary fit sensitivity

For a smooth unencoded signal equation, a detached solution of
`||F(x) - y||² + λ ||x - x0||²` defines a local response to changes
in data, prior and positive regularization weight. For example, using
the exponential model, data and parameter array above, vary the data
along their current value and keep the prior and penalty fixed.

```python
fit = mr.gauss_newton(model, data, x, lam=3.0, damping=0, iters=15)
dx = model.stationary_jvp(data, x, data, solution=fit, lam=3.0)
w = torch.ones_like(fit)
gy, gx0, glam = model.stationary_vjp(data, x, w, solution=fit, lam=3.0)
```

With `r = F(x) - y` at the candidate, the method solves

```text
H v  = J.H(J(v)) + second_order(x, v).H(r) + λ v
H dx = J.H(dy) + λ dx0 - dλ (x - x0)
```

Pass optional changes as `dx0=` and `dlam=`. For a real solution
cotangent w, `stationary_vjp` solves `H v = w` once and returns
`J(v)`, `λ v` and the Python scalar `⟨x0 - x, v⟩`. Pair the data
cotangent with a perturbation using `(gy.conj() * dy).real.sum()`.

The derivation assumes the same stationary branch persists.
CG reuses the native primal and
tangent equations, updating a private direction map before each
synchronous product. No Jacobian or Hessian matrix is stored.

The method checks each voxel independently. One Hessian application per
parameter channel gives a Gershgorin lower bound m for each symmetric
block by accumulating absolute row sums. It must exceed 64 float32
epsilons times the block infinity norm. This conservative numerical
test can reject a positive definite block. The norm of the gradient of
half the objective must be at most `2e-5 m (1 + ||x||)`, limiting
the size of a Newton correction. The right hand sides are normalized
per voxel before CG. After rescaling, the recomputed residual norm
must be at most `2e-5` times the local right hand side norm. Failure
raises. Increasing `iters` from its default of 50 changes the CG budget.

Use detached CPU complex64 data and directions with contrasts first,
float32 prior and solution arrays with channels last, and Python real
scalars for the penalty and its change. The method requires automatic
tangent lowering. It returns an explicit first derivative of the local
solution, with no training through captured arrays, solver history or
the sensitivity solve. It leaves the existing Gauss–Newton backward
rule unchanged.

`src/tests/test_stationary_signal.py` compares a complex signal fit
with independent double-precision Newton refits in both directions
for each cotangent. It also checks a scalar case where dropping
residual curvature changes the sensitivity by more than five percent.

### Stationary fits with a fixed acquisition

For data in acquisition space, give both products the same fixed
linear operator E used for the fit. For example, with a CPU SENSE
encoding whose input matches the contrast-first signal, use

```python
fit = mr.gauss_newton(model, E, data, x, lam=3.0, damping=0, iters=15)
options = dict(encoding=E, solution=fit, lam=3.0)
dx = model.stationary_jvp(data, x, data, **options)
gy, gx0, glam = model.stationary_vjp(data, x, torch.ones_like(fit), **options)
```

With `J = DF(x)` at the candidate, the equations become

```text
r    = E.H(E(F(x)) - y)
C v  = second_order(x, v).H(r) + λ v
H v  = C v + J.H(E.H(E(J(v))))
H dx = J.H(E.H(dy)) + λ dx0 - dλ (x - x0)
```

The data pullback is `E(J(v))` for `H v = w`. The prior and penalty
pullbacks are unchanged. E and its real adjoint must stay fixed and
act on complex64 CPU arrays. The implementation applies each direction
explicitly, so a specialized approximate normal cannot change the
stationary equation. For coil map, sampling or temporal basis changes,
request the explicit products below.

Spatial coupling invalidates independent voxel normalization. The
stationarity and residual tests above therefore use global norms and
CG uses one scale for the entire right hand side. Only C is guaranteed
to be voxel-local. Its smallest Gershgorin lower bound over all voxels
also bounds H from below because the remaining term has quadratic form
`||E(J(v))||²`. This check can reject a positive definite H when C alone
fails the test. The response solve always includes both terms.

`test_encoded_against_refits` in `src/tests/test_stationary_signal.py`
uses a weighted two-coil acquisition on a 3 × 3 grid. It checks both
products against independent Newton refits with an explicit centered
complex128 DFT and checks each pullback direction separately.

### Stationary fits with trainable coil maps

For Cartesian SENSE with one set of complex64 CPU maps shared by all
contrasts, pass a map perturbation shaped `(coils, *spatial)`. Using
the preceding fit, hold the data fixed and vary the maps along `dm`.

```python
dm = torch.randn_like(maps)
dx = model.stationary_jvp(data, x, torch.zeros_like(data), dmaps=dm, **options)
w = torch.ones_like(fit)
gy, gx0, glam, gm = model.stationary_vjp(data, x, w, map_cotangent=True, **options)
torch.testing.assert_close((dx * w).sum(), (gm.conj() * dm).real.sum(),
                           rtol=5e-5, atol=5e-6)
```

The VJP adds a fourth result only on request. The map products read
the current maps of `E`, which may require gradients. They return
detached responses and leave `maps.grad` alone. After changing maps,
refit before asking for the next local sensitivity. Use a detached
solution, data, prior, directions and cotangent.

Write `E(s) = T(maps * s)` for the spatial FFT followed by an optional
temporal basis and optional real sampling. At `s = F(x)`, let `e = E(s) - y` and
`D(s) = T(dm * s)`. Differentiating both occurrences of E in the
stationarity equation changes the response right hand side to

```text
H dx = J.H(E.H(dy - D(s)) - D.H(e)) + λ dx0 - dλ (x - x0)
```

The adjoint contribution `D.H(e)` matters even with data held fixed.
For the same solution `H v = w` used for the other cotangents, sum
over contrasts only, keeping each coil separate.

```text
gm = -sum_contrasts(conj(J(v)) * T.H(e) + conj(s) * T.H(E(J(v))))
```

This path requires full-precision shared maps on a 2-D or 3-D grid.
It excludes rounded maps and multiple map sets. For changes to sampling
or a temporal basis, use the additional products below. `test_map_response`
checks full sampling and weighted contrast-specific masks against
complex128 Newton refits. It checks
every map cotangent against a dense mixed derivative of the independently
written objective.
The volume test uses a quadratic signal with a scalar closed-form
solution for each voxel's response under a unitary transform.

### Stationary fits with trainable sampling weights

For a Cartesian fit with an explicit float32 `mask`, use `dmask` with
the same shape. This varies continuous real multipliers on measured
k-space. It assumes fixed sample locations. A change to which data were
acquired is discrete and lies outside this derivative. If the measured
data are also reweighted, include that change in `dy`.

For example, vary sampling weights and coil maps together, holding the
data fixed. Use the preceding fit at the current weights and maps.

```python
dp = torch.randn_like(mask)
dx = model.stationary_jvp(
    data, x, torch.zeros_like(data), dmaps=dm, dmask=dp, **options
)
gy, gx0, glam, gm, gp = model.stationary_vjp(
    data, x, w, map_cotangent=True, mask_cotangent=True, **options
)
pair = (gm.conj() * dm).real.sum() + (gp * dp).sum()
torch.testing.assert_close((dx * w).sum(), pair, rtol=5e-5, atol=5e-6)
```

With only `mask_cotangent=True`, the fourth result is `gp`. With both
flags it follows the map cotangent. It sums over all broadcast axes
and restores the original mask shape, including singleton dimensions.
The same shared-map and CPU restrictions apply as above. Request a
weight product when the sampling weights require gradients. The
products are detached and do not write to `mask.grad`.

Let U be the unmasked coil encoding and E = mask · U. Add
`dp * U(s)` to the acquisition perturbation `D(s)` above and
`U.H(dp * e)` to its adjoint on the residual. With `H v = w`, the
sampling cotangent before broadcast reduction is

```text
-Re(conj(U(J(v))) * e + conj(U(s)) * E(J(v)))
```

At zero-weight sites the first term can still be nonzero. The
implementation applies U directly. `test_sampling_response` checks
these sites, joint and separate perturbations, and four broadcast
patterns against independent complex128 refits and dense derivatives.
`test_sampling_volume` checks a 3D fit with a shared scalar weight.

### Stationary fits with a trainable temporal basis

For Cartesian SENSE with a dense `basis` of shape
`(coefficients, frames)`, the signal model supplies one image per
coefficient. The basis combines these into frames before sampling.
Pass a detached `dbasis` matching the basis shape and dtype (float32
or complex64). For example, with fixed maps and a fixed mask, use

```python
E = mr.Sense(maps, basis=basis, mask=mask)
fit = mr.gauss_newton(model, E, data, x, lam=3.0, damping=0, iters=15)
options = dict(encoding=E, solution=fit.detach(), lam=3.0)
db = torch.randn_like(basis)
dx = model.stationary_jvp(data, x, torch.zeros_like(data), dbasis=db, **options)
gy, gx0, glam, gb = model.stationary_vjp(
    data, x, torch.ones_like(fit), basis_cotangent=True, **options
)
torch.testing.assert_close(dx.sum(), (gb.conj() * db).real.sum(),
                           rtol=5e-5, atol=5e-6)
```

Combine directions in one call. Requested cotangents follow the penalty
in map, mask, basis order. Request a basis product when the basis requires
gradients. The products read current weights and leave `basis.grad` alone.
Refit after a weight update.

Let U be the coil multiplication and spatial FFT, and P the optional
sampling. The basis adds `D = P @ Mix(db.T) @ U` to the acquisition
perturbation. The cotangent at coefficient k and frame f sums over
coils and spatial positions.

```text
gb[k,f] = -sum(conj(U(J(v))[:,k]) * P.H(e)[:,f]
               + conj(U(s)[:,k]) * P.H(E(J(v)))[:,f])
```

Take the real part for a real basis. `test_basis_response` checks isolated
and joint changes against independent complex128 refits and each basis
entry against a dense mixed derivative. One frame has a zero basis column
and a nonzero residual, isolating the first term.

### Stationary fits with a trainable trajectory

For non-Cartesian SENSE, pass `dtraj` with the shape and grid units of
the float32 CPU trajectory. Coordinates are ordered `kx, ky[, kz]`.
The first coordinate corresponds to the last spatial axis. The example
keeps sample weights and any basis fixed. If the measured data also
change with the trajectory, include their derivative in `dy`.

For example, vary the trajectory with the measured data held fixed.
Use explicit NUFFT products and tight accuracy when fitting so that
the stationarity check uses the same acquisition as the fit.

```python
E = mr.Sense(maps, image_shape=model(x).shape, traj=traj, weights=weights,
             toeplitz=False, tolerance=1e-6, upsampling=2)
fit = mr.gauss_newton(model, E, data, x, lam=6.0, damping=0, iters=15)
options = dict(encoding=E, solution=fit.detach(), lam=6.0)
dk = torch.randn_like(traj)
dx = model.stationary_jvp(data, x, torch.zeros_like(data), dtraj=dk, **options)
gy, gx0, glam, gk = model.stationary_vjp(
    data, x, torch.ones_like(fit), traj_cotangent=True, **options
)
torch.testing.assert_close(dx.sum(), (gk * dk).sum(), rtol=1e-4, atol=5e-6)
```

Include `dmaps` to vary shared complex64 maps at the same time. With
both flags enabled, the map cotangent precedes the trajectory
cotangent. Products read the current maps and trajectory and leave
their gradients alone. Refit after updating either.

For coordinate d, let `R_d = -2πi r_d / N_d` on the centered image grid.
The trajectory perturbation and its adjoint on the residual are

```text
D(s)   = sum_d dk[...,d] * E(R_d * s)
D.H(e) = sum_d conj(R_d) * E.H(dk[...,d] * e)
```

The VJP applies E to the ramp times each of `J(v)` and `s`, pairs
the results with `e` and `E(J(v))`, and takes the negative real sum
over coils and any independent contrasts. Each coordinate uses two
additional transforms. No Fourier matrix is materialized in the solve.

`test_trajectory_response` uses independent complex128 Fourier matrices
for a 2D fit with shared sampling and a 3D fit with a temporal basis.
It checks trajectory and joint map perturbations against Newton refits
and every entry of both cotangents against dense mixed derivatives.

### Stationary fits with non-Cartesian weights and bases

For non-Cartesian SENSE, pass `dweights` in the shape of the original
`weights`, including any singleton axes. A scalar gives one direction
for all samples. Pass `dbasis` matching the original `basis`, shaped
`(coefficients, frames)` or `(coefficients, *leading_sample_axes)`.
Both accept float32 or complex64 CPU parameters with detached directions
of the same dtype. Include a product for each weight or basis that
requires gradients. Refit after updating these parameters.

For example, vary both with fixed maps and trajectory. Here `data`
contains the samples acquired with the basis.

```python
E = mr.Sense(maps, traj=traj, weights=weights, basis=basis,
             toeplitz=False, tolerance=1e-6, upsampling=2)
fit = mr.gauss_newton(model, E, data, x, lam=6.0, damping=0, iters=15)
options = dict(encoding=E, solution=fit.detach(), lam=6.0)
dw, db = torch.randn_like(weights), torch.randn_like(basis)
dx = model.stationary_jvp(
    data, x, torch.zeros_like(data), dweights=dw, dbasis=db, **options
)
gy, gx0, glam, gw, gb = model.stationary_vjp(
    data, x, torch.ones_like(fit), weight_cotangent=True, basis_cotangent=True,
    **options
)
pair = (gw.conj() * dw).real.sum() + (gb.conj() * db).real.sum()
torch.testing.assert_close(dx.sum(), pair, rtol=1e-4, atol=5e-6)
```

For joint changes, the requested cotangents follow the penalty in
map, weight, basis, trajectory order. Include any change in measured
data in `dy`. All products use one response solve.

Let `U` denote the unweighted encoding and `Q_a` the weighted NUFFT
of coefficient a after coil multiplication. Varying the weights adds
`dw * U(s)` to the acquisition perturbation and `U.H(conj(dw) * e)`
to its adjoint on the residual. Varying row a of the basis adds
`db[a] * Q_a(s)` and `Q_a.H(conj(db[a]) * e)` respectively.
The VJP sums over all broadcast axes and projects to the real part
for real parameters. It uses the unweighted transform at zero weights
and processes one basis row at a time in sample space.

`test_trajectory_response` checks isolated and joint changes against
complex128 refits, including scalar and broadcast weights, frame and
per-sample bases, zero weights and a zero basis frame. Dense mixed
derivatives check every cotangent. The refresh test rejects a stale
fit after either parameter changes and compares the updated response
with a freshly constructed encoding.

### Mixed second responses at a stationary fit

`stationary_mixed` returns the mixed derivative of the fitted parameter
array along two independent, straight perturbations of the inputs. Each
dictionary takes the tangent names from `stationary_jvp`. Missing changes
are zero. In the non-Cartesian example above, change the sample weights
and temporal basis independently.

```python
d2x = model.stationary_mixed(
    data, x, dict(dweights=dw), dict(dbasis=db), **options
)
```

This differentiates the smooth stationary branch twice. Use a detached
solution, the same CPU assumptions as for `stationary_jvp`, and an
automatically differentiated equation admitting a third derivative.
Three linear solves share the same Hessian and each must pass the
residual check. The result is a detached product. It does not describe
a finite number of Gauss–Newton iterations.

Let a and b denote the two input directions, u and v their first
solution responses, s the signal and J its Jacobian. Write e = E s − y,
r = E.H e. The mixed response z solves the following system, using the
real adjoint for J and its directional derivatives. The suffix ab on e
and r omits the contribution of z, which is already included in H z.

```text
e_a  = E J(u) + E_a s - y_a
r_a  = E.H e_a + E_a.H e                    (likewise for b and v)
e_ab = E F''[u,v] + E_a J(v) + E_b J(u) + E_ab s
r_ab = E.H e_ab + E_a.H e_b + E_b.H e_a + E_ab.H e
H z  = -J.H r_ab - J_u.H r_b - J_v.H r_a - J_uv.H r
       - λ_a (v - x0_b) - λ_b (u - x0_a)
```

The CPU formula reader binds u and v as voxel maps in the second
directional derivative. Its native adjoint contracts the third derivative
with r. This retains residual curvature without assembling a dense
third-order array. E_ab includes both orders of changes to distinct
factors, and two spatial ramps for trajectory pairs. Zero weights and
zero basis entries require no division.

Run `python -m pytest -q src/tests/test_stationary_signal.py` with the CPU
formula and NUFFT libraries. The non-Cartesian tests compare swapped
directions and four-corner differences of independent complex128 direct
Fourier refits at two step sizes on 2D and 3D grids. They vary trajectory,
maps, weights, data, prior, penalty and the basis where supplied. Other
checks cover Cartesian map and basis products, a linear signal, a
nonlinear voxel fit and refusal of invalid directions or inaccurate solves.
