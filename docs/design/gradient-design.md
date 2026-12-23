# Gradient design

`mr.design` holds the first step of gradient and pulse design in mrlang: the
fastest waveform along a k-space path, and what a scanner limits about a
waveform, written so that it can be differentiated.

```python
import mrlang as mr

g = mr.design.traj_to_grad(           # k: (points, 2 or 3), cycles per metre
    k, max_grad=40e-3, max_slew=150.0, dt=10e-6,
    pns_model=model,                  # SafeModel or ChronaxieModel
    forbidden_bands=[mr.design.Band(540, 640), mr.design.Band(1030, 1250)],
)                                     # (samples, 3), tesla per metre

g = mr.design.refine(k, g, ...)                 # shorter, same limits (below)
readout = mr.design.align_adc(k, g, bandwidth=250e3)   # ADC window on the path
flow = mr.design.lobe((1e-5, 0.0), max_grad=40e-3, max_slew=150.0)  # shortest lobe, M1 = 0
weighting = mr.design.diffusion_encoding(1000e6, ...)  # shortest echo time for a b-value

r = mr.design.pns(g, model, dt=10e-6)           # nerve response, per axis
mr.design.read_bands(g, 10e-6, bands).failing   # failing windows per band
f, a = mr.design.spectrum(g, 10e-6)             # what the bands are read from
mr.design.moments(g, 10e-6)                     # zeroth, first, second moment
mr.design.event_moments(g, 10e-6)               # what a simulation needs of an event
```

Everything is in SI units, and a waveform is `(..., samples, 3)`, the last
axis being the scanner's x, y, z.

## What a model can promise

The nerve models and the band reading predict what a scanner will measure.
They do not replace it: a waveform that passes here can still be refused by
the scanner's stimulation monitor or resonance check, which use the vendor's
coefficients for the installed coil.  The scanner's checks are the authority.
The coefficients in the tests and the benchmark are PyPulseq's example
hardware and example bands, not a scanner's.

## Where the code comes from

Matteo decided (2026-12-22) to copy pypulseqpp's sweep and checks into mrlang
rather than depend on pypulseqpp.  Nothing here is new except the adjoints.

| Here | Copied or adapted from | Kept | Changed |
| --- | --- | --- | --- |
| `runtime/design/path.h` | MRArbGrad `utility/SplineIntp.h`, `utility/Intp.h`, `mag/Mag.h` (`Spline_TrajFunc`), `mag/Mag.cpp` (`ramp_front`, `ramp_back`), at commit e5b5b6d of mcencini/MRArbGrad | the arithmetic of the natural cubic spline and of the ramps | no virtual calls, no settings in globals; the part of the fit that depends on the knots alone is done once for x, y and z |
| `runtime/design/sweep.h` | pypulseqpp `src/cpp/bindings/shaped_mag.cpp`, `shaped_mag.h` (itself MRArbGrad's `Mag::solve` with limits read along the path) | every rule and constant: the backward and forward walk, lowering the slew before a nerve response over target, capping the amplitude where the gradient turns at a forbidden frequency, widening failing bands | a limit along the path is looked up from where it was asked for last, not by bisection; the tables of the band reading are made once per design |
| `runtime/design/pns.h` | pypulseqpp `src/cpp/pulseq/pns.cpp` (`Safe`, `Chronaxie`, `respond_waveform`); SAFE follows `safe_pns_prediction` (BSD 3-Clause) | the filters, the 24-node quadrature of the chronaxie kernel | one waveform, not a sequence; **the adjoints are new** |
| `runtime/design/spectrum.h` | pypulseqpp `src/cpp/pulseq/resonance.cpp` | what a window reads: taper, bins of a band, the second reading that tells leakage from a line in the band | pypulseqpp sums a whole sequence block by block and reuses repeated blocks; one waveform is summed directly |
| defaults in `src/mrlang/design.py` | pypulseqpp `_traj_to_grad.py`, `_opts.py` | slew margin 0.1 %, PNS target 90 %, 20 ms windows, 8 and 6 mT/m thresholds | SI units instead of Hz/m |

Licences: `third_party/MRArbGrad`, `third_party/pypulseqpp`.

**Equal results.**  For the settings above the waveform is the one
`pypulseqpp.traj_to_grad` returns, sample for sample: 72 cases (two spirals
and a rosette, two slew limits, no model, SAFE, two chronaxie models, no
bands, bands, bands with tolerances) differ by exactly zero from pypulseqpp
0.0.111.  `test_design.py` repeats ten of them where pypulseqpp is installed
and pins sample counts where it is not.  The module is compiled without
fused multiply-adds (`EXACT` in `tools/build_modules.py`), because the sweep
decides by comparisons: the three instruction levels give the same waveform.

## The gradients

`mr.design.pns` is a `torch.autograd.Function`: the value is one pass over
the waveform in C++, the gradient one pass backwards (the filters run in
reverse, fed by the adjoint of the response).  It agrees with finite
differences (`torch.autograd.gradcheck`) for both models.  `spectrum`,
`slew`, `moments` and `event_moments` are a few tensor operations each and
differentiate through PyTorch.

`traj_to_grad` is not differentiable: it returns a different number of
samples when its inputs change.  `refine` starts from its result.

`event_moments` is the interface agreed with the signal simulation
(`mr.EPGSequence`): per gradient event the zeroth and first moment in rad/m
and rad s/m, the integrals of k and of k k^T for diffusion, and the duration.

## Refining the timing by gradients

The sweep holds a nerve model and forbidden bands by rules.  Where the nerve
response is over its target it lowers the slew limit over the 1 ms before;
where the gradient turns at a forbidden frequency it caps the amplitude.  The
rules are fast (10 ms) and cautious: the rosette of the benchmark takes
12.7 ms under the nerve model and 31.3 ms once two bands are added.

`mr.design.refine(k, g, ...)` takes the rules' waveform and the same limits
and looks for a shorter one along the same path:

```python
limits = dict(max_grad=40e-3, max_slew=150.0, dt=10e-6,
              pns_model=model, forbidden_bands=bands)
g = mr.design.traj_to_grad(k, **limits)         # rosette: 31.34 ms, 10 ms to design
g = mr.design.refine(k, g, **limits)            # 14.76 ms, 4 s to design
```

The formulation is OPTIKS's (McCready et al., IEEE TMI 2025, MIT;
`third_party/optiks`):

| Here | From OPTIKS, commit a1790d8 | Changed |
| --- | --- | --- |
| the unknown is the speed along the path, `fastest * sigmoid(unknown)`, where `fastest` is what the gradient limit and the path's curvature allow; time is the integral of one over the speed; the waveform is the path read at the raster's times | `src/optiks/optiks.py` | the unknowns sit where the given waveform is at every half raster, not evenly along the path (even spacing is `points=`); the number of samples is fixed and the tail past the path's end is held there |
| `_interp` | `tensorInterp`, `src/optiks/utils.py` | none |
| `_barrier`, and the loss: duration plus barriers on the slew and the nerve response | `leaky log barrier`, `time_min`, `slew_lim`, `safemodel_lim` in `src/optiks/loss_functions.py` | the nerve response is `mr.design.pns` (C++ adjoint) over the three axis assignments; the band term is a barrier on what `mr.design.spectrum` reads in each band, where OPTIKS penalises the norm of the spectrum |
| the start | their `initsol` option | always the rules' waveform |
| what is returned | the last iterate | the shortest iterate that passed every check, or the given waveform when there is none: the result is never longer and never over a limit that the given one held |

The curve is the sweep's own spline (`mrlang_cpu_design_curve` evaluates
`runtime/design/path.h`), so the refined waveform traces the same path; it
ends on the path's last sample to 1e-12 cycles per metre and returns to rest.

Measured (`src/tests/bench_gradient_design.py`; 1000 steps of `mr.adam`, cloud
CPU, 4 threads; nerve model and bands are example values):

| Path | Slew limit | Held under | Rules | Refined | Gain | Time |
| --- | --- | --- | --- | --- | --- | --- |
| spiral, 16 arms | 100 T/m/s | nerves | 10.34 ms | 10.34 ms | 0 % | 1.9 s |
| | 150 | nerves | 10.02 | 9.70 | 3.2 % | 2.1 s |
| | 200 | nerves | 10.31 | 9.74 | 5.5 % | 2.1 s |
| | 100 | nerves, bands | 13.14 | 11.33 | 13.8 % | 3.5 s |
| | 150 | nerves, bands | 12.63 | 10.09 | 20.1 % | 3.9 s |
| | 200 | nerves, bands | 12.89 | 10.12 | 21.5 % | 4.1 s |
| spiral, 1 shot | 100 | nerves | 56.03 | 56.03 | 0 % | 4.6 s |
| | 150 | nerves | 52.27 | 51.49 | 1.5 % | 4.0 s |
| | 200 | nerves | 52.12 | 50.88 | 2.4 % | 5.0 s |
| | 200 | nerves, bands | 57.89 | 52.83 | 8.7 % | 6.6 s |
| rosette | 100 | nerves | 12.67 | 12.67 | 0 % | 2.1 s |
| | 150 | nerves | 12.71 | 11.93 | 6.1 % | 1.9 s |
| | 200 | nerves | 12.91 | 11.84 | 8.3 % | 2.0 s |
| | 100 | nerves, bands | 31.27 | 16.18 | 48.3 % | 4.8 s |
| | 150 | nerves, bands | 31.34 | 14.25 | 54.5 % | 5.2 s |
| | 200 | nerves, bands | 31.38 | 13.79 | 56.1 % | 5.5 s |

What the numbers say:

- Under a nerve model alone the rule is close: nothing to gain where the slew
  limit already keeps the response under its target (100 T/m/s), 2 to 8 %
  above.  A waveform that rides the nerve limit for most of its length (the
  single-shot spiral) gains least.  The refined spiral no longer gets slower
  when the slew limit is raised from 150 to 200 T/m/s, as the rule's does.
- Bands are where the rule loses most, and the refinement recovers 9 to
  56 %.  The rosette with bands is within 10 to 25 % of the rosette without.
- The band check of the refinement is stricter than `read_bands`: no window
  may read above the threshold at all (no second reading that forgives
  leakage, no tolerance on the gradient).
- It costs seconds where the rule costs milliseconds: 2 to 11 ms per step
  (the times vary by a third between runs on the cloud CPU),
  most of it PyTorch's bookkeeping on arrays of a few thousand numbers.  The
  loss is in Python on purpose for now: the terms are the public measures, so
  a new term (a moment, an acoustic weight, a signal from the simulation) is
  one line.
- The descent is the shared optimizer, `mr.adam` (the solver module, next to
  `mr.cg` and `mr.admm`): the design gives it the loss and a monitor that
  keeps the shortest iterate passing every check.  Before, the loop here was
  PyTorch's `torch.optim.Adam`.  The two take the same steps up to rounding
  (a compiled step cannot round as PyTorch's does), and 1000 steps of this
  problem amplify the last digit: over 12 cases the refined durations moved
  between 4.6 % shorter and 2.3 % longer, 0.1 % on average.  When the solver
  module later changed how its step rounds (it now multiplies by the
  reciprocal, as PyTorch does), the 16 durations of the table moved again,
  between 4.4 % shorter and 4.1 % longer.  Read the table with that spread;
  every result passes all limits either way.
- 1000 steps is not the end for the band cases: 3000 steps take the rosette
  at 150 T/m/s from 14.25 to 13.56 ms.

## The ADC window of a readout

Matteo (2026-12-22): for a readout, the ADC must overlap the wanted section
of the path exactly; its duration is its number of samples times its dwell,
and its start is on the ADC raster.

A waveform from the sweep or the refinement lasts what the limits allow, on
the gradient raster (10 us).  An ADC lasts samples times dwell, and dwell and
start are whole numbers of ADC raster steps (100 ns).  `mr.design.align_adc`
makes the two meet:

```python
readout = mr.design.align_adc(
    k, g, bandwidth=250e3,        # dwell: 4 us, the longest on the ADC raster
    samples=None,                 # the fewest that cover the section, or a given number
    dead_time=10e-6,              # the earliest the ADC may start
    section=None,                 # (first, last) samples of the path; the whole path
    adc_raster=100e-9, dt=10e-6,
    fov=0.22,                     # warn where samples lie over 1 / fov apart
)
readout.gradient                  # the waveform, played slower by readout.stretch
readout.start, readout.dwell, readout.samples   # the ADC
readout.k                         # where each ADC sample is taken, cycles per metre
readout.spacing                   # the farthest two neighbouring samples lie apart
```

It finds when the waveform is at the section's first and last sample, picks
the number of samples (or takes the given one), plays the whole waveform
slower by `samples * dwell / (time the section takes)`, and lets it rest at
the path's start until the ADC's start is on its raster and past the dead
time.  A number of samples too small to cover the section at the limits is an
error that names the smallest number that does.

The 16-arm spiral with nerve model and bands, refined (10.12 ms): 2530
samples of 4 us from 10 us to 10.13 ms; at the ADC's first instant the
waveform is at the path's first sample to 1e-16 cycles per metre, at its last
instant at the path's last sample to 3e-13; slew, nerve response and bands
still pass.

| Here | From pypulseqpp `src/pypulseqpp/sequences/_readout/_trajectories.py` | Changed |
| --- | --- | --- |
| `adc_dwell` | `_raster_dwell` | none |
| the slower waveform: position at the new raster's edges read from the given waveform's, then its steps | `_stretch_gradient` | the stretch is chosen so that the section lasts the ADC exactly, where pypulseqpp fits the ADC inside and leaves the rest at the end; a rest in front, which need not be on the gradient raster |
| `Readout.k` | `_sample_gradient_trajectory` | none |
| number of samples as a multiple of `divisor` | `_adc_samples` | rounded up, to cover, not down |

What it cannot promise:

- Where the ADC's start or end is not on the gradient raster, the waveform is
  at the section's sample to within what it moves in a part of one raster
  step (its gradient is constant over a step): under a thousandth of a pixel
  for a start from rest.
- A section inside the path starts where the waveform passes nearest to that
  sample.  The sweep's waveform traces the path to a few percent of a pixel
  (more under a nerve model: the 16-arm spiral at 200 T/m/s ends 0.6 cycles
  per metre, 14 % of a pixel, from the path's end; pypulseqpp's does the same,
  the waveforms being equal).  The refined waveform traces it to 1e-12.
  `Readout.k` is where the waveform really is, so a reconstruction should
  use it.
- Slower means the amplitude and the slew fall by the stretch and the
  spectrum moves down by it.  Read the bands again after a large stretch.
- The dwell sets how far apart samples lie.  To keep them within `1 / fov`,
  design with `max_grad <= 1 / (fov * GAMMA * dwell)` (pypulseqpp's
  `max_speed`): at 250 kHz and 36 mT/m the samples of the example are
  6.1 cycles per metre apart, more than the 4.5 of a 22 cm field of view.
  `align_adc` does not do this for the caller (Matteo, 2026-12-23: "Only
  warn").  Given `fov=` (one number, or one per axis of the path) it warns
  where neighbouring samples lie farther apart than the field of view
  allows, says by how much and names that gradient limit, and returns the
  same readout as without `fov`.  `Readout.spacing` is the number itself,
  for a check that a warning cannot slip past.

## Lobes with given moments

Matteo (2026-12-22): "Remember the gropt part for moment balancing".

`mr.design.lobe` returns the shortest lobe of free shape, on one axis, whose
moments are the ones asked, within the gradient limit, the slew limit and,
with a nerve model, the nerve target:

```python
limits = dict(max_grad=40e-3, max_slew=200.0, dt=10e-6)
mr.design.lobe((1e-5,), **limits)                # spoiler or rewinder: an area, 0.45 ms
mr.design.lobe((1e-5, 0.0), **limits)            # flow compensated: M1 = 0, 0.95 ms
mr.design.lobe((1e-5, 0.0, 0.0), **limits)       # and M2 = 0, 1.62 ms
mr.design.lobe((0.0, 11.74e-9), **limits)        # velocity encoding, 1.30 ms
mr.design.lobe((1e-5, 0.0), **limits, origin="end")          # moments about the lobe's end
mr.design.lobe((-8e-6,), **limits, start=25e-3)  # from a readout's last amplitude to rest
mr.design.lobe((1e-5, 0.0, 0.0), **limits, pns_model=model, axis=1)   # 2.01 ms on any axis
```

Moments are in T/m s^(k+1), as `mr.design.moments` returns them; the result
is `(samples,)` in T/m, and `mr.design.event_moments` of it is what the
signal simulation takes per gradient event.

**Where it comes from.**  The problem is GrOpt's (Loecher, Middione, Ennis,
Magn Reson Med 84:3234, 2020).  GrOpt's code is GPL-3.0, so
`runtime/design/lobe.h` is written from the paper and the code was not read.
From the paper: for a fixed number of samples the lobe is any point within
all the constraints, each a bound on a linear map of the waveform (the
samples, their steps), found by the alternating direction method of
multipliers with projections onto the bounds; the shortest lobe is the
smallest number of samples for which a point is found.

What is done differently, and why:

- **The moments are an equality inside the solver's least-squares step**, not
  constraints with a tolerance.  The step then is a tridiagonal solve (the
  samples and their steps) and a correction of rank three (the moments), both
  exact, so every iterate has the moments to rounding and only the two boxes
  remain to be met.  GrOpt reports tolerances on the moments; here there is
  none to choose.
- **The nerve model is a constraint of the solver, held by cutting planes**
  (`pns_hold="cuts"`, the default).  GrOpt has it as a constraint too; how it
  enters there was not taken from the paper, this is ours.  Both models are
  convex in the waveform: SAFE is a sum of magnitudes of linear filters of
  the slew, the chronaxie model the magnitude of one.  So at a sample where
  the response is over the target, the tangent of the response there (its
  slope is the adjoint `pns.h` already has for `refine`) is a linear bound
  that every waveform within the target meets and the current one does not
  (Kelley's cutting planes).  The solver runs on limits and moments alone,
  one bound is added per stretch over the target, on the worst axis, and it
  runs again, until the response is under the target everywhere.  The bounds
  are a third split of the same `admm.h` loop; in the least-squares step they
  are a low-rank correction of the tridiagonal solve, with a Cholesky factor
  that grows by one row per bound.  The solver stops loosely (1e-3) while
  bounds are still being added and to 1e-6 at the end; bounds aim at 99.5 %
  of the target, so the lobe ends under it and not on it.
- **The sweep's rule is kept as the quick way** (`pns_hold="slew"`; `sweep.h`,
  from pypulseqpp's `shaped_mag.cpp`): the slew limit is lowered over the
  millisecond before every sample whose response is over the target, eased,
  and the lobe found again, up to 8 times per duration.  It ends within 1 %
  over the target, and longer than there is need for.
- **A duration is given up** when the distance to the limits stops shrinking
  (2 % in 200 steps) or after 4000 steps.  The result can therefore be a
  raster step or two above the shortest there is.  It is never over a limit:
  the solver works 2e-6 inside the limits and stops within 1e-6 of them.

**Checked** (`src/tests/test_design.py`): an area alone gives the triangle or
the trapezoid, to 1.5 raster steps (0.23, 0.51, 1.26 ms at 40 mT/m,
150 T/m/s); velocity encoding is no longer than two trapezoids back to back
(1.38 ms); each moment asked is met to 1e-12 of the size of what is summed;
amplitude and every step, the first and last included, are within the
limits; with SAFE and with the chronaxie model the response is under the
target on every axis, or on the one axis named.  Whether a lobe of a given
length exists under a nerve model is a linear program (for SAFE with one
unknown more per magnitude), which SciPy's HiGHS decides exactly: for the
six lobes of the table and both models, the lobe found with cuts is the
shortest there is in six cases and one raster step longer in six.  The
chronaxie half of that is a test.

**Measured** (`src/tests/bench_gradient_design.py`; 40 mT/m, 200 T/m/s,
raster 10 us, cloud CPU, one thread; nerve model: PyPulseq's example
hardware, read on the worst of the three axes):

| Moments (T/m s^(k+1)) | Limits only | its nerve response | time | With nerve model (cuts) | time | Shortest by linear program | Slew rule | time | Slew of the whole lobe lowered instead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| area 1e-5 | 0.45 ms | 116 % | 1.3 ms | 0.46 ms | 3 ms | 0.46 ms | 0.51 ms | 1.5 ms | 0.57 ms (121 T/m/s) |
| area 4e-5 | 1.20 | 121 % | 8.9 ms | 1.25 | 10 ms | 1.25 | 1.37 | 3.2 ms | 1.37 (107) |
| area 1e-5, M1 = 0 | 0.95 | 154 % | 4.3 ms | 1.03 | 18 ms | 1.03 | 1.18 | 4.8 ms | 1.31 (97) |
| area 1e-5, M1 = M2 = 0 | 1.62 | 161 % | 8.0 ms | 1.78 | 84 ms | 1.78 | 2.01 | 5.8 ms | 2.36 (82) |
| M0 = 0, M1 = 11.74e-9 | 1.30 | 154 % | 4.4 ms | 1.37 | 25 ms | 1.37 | 1.50 | 5.8 ms | 1.62 (87) |
| M0 = 0, M1 = 11.74e-9, M2 = 0 | 2.54 | 166 % | 17.5 ms | 2.68 | 102 ms | 2.67 | 2.92 | 12.7 ms | 3.08 (81) |

Held by cuts, the nerve model costs 2 to 10 % of length where the slew rule
costs 13 to 24 % and lowering the slew of the whole lobe, which is what
pypulseqpp's bridges do, 14 to 46 %.  The response ends between 89.6 and
90.0 % of the limit.  The time is that of GrOpt's reports (1 to 40 ms) for
the short lobes and above it for the long ones; the slew rule stays within
it.

The chronaxie model (example values of the tests: chronaxie 0.36 ms,
rheobases 20, 25, 30 T/s per unit) weighs fast slewing more and binds
harder, so the gap is wider and the cuts are more:

| Moments | Limits only | Cuts | time | Shortest by linear program | Slew rule | time |
| --- | --- | --- | --- | --- | --- | --- |
| area 1e-5 | 0.45 ms | 0.82 ms | 18 ms | 0.81 ms | 0.99 ms | 2 ms |
| area 4e-5 | 1.20 | 2.11 | 0.19 s | 2.10 | 3.09 | 9 ms |
| area 1e-5, M1 = 0 | 0.95 | 1.83 | 0.18 s | 1.83 | 2.67 | 5 ms |
| area 1e-5, M1 = M2 = 0 | 1.62 | 3.18 | 0.50 s | 3.17 | 5.44 | 9 ms |
| M0 = 0, M1 = 11.74e-9 | 1.30 | 1.97 | 0.12 s | 1.96 | 2.25 | 6 ms |
| M0 = 0, M1 = 11.74e-9, M2 = 0 | 2.54 | 3.80 | 0.73 s | 3.79 | 4.88 | 9 ms |

Here a lobe rides the limit for most of its length, the bounds needed grow
with the number of samples (one per sample in the end), and so does the
time: half a second for a 3 ms lobe on a 10 us raster.  `pns_hold="slew"`
is there for when that is too long.

**Three axes that end together: `lobes`.**  What sits between two events of
a sequence is a block on three axes (a slice rephaser, a phase encoding and a
readout prephaser).  `mr.design.lobes(rows, ...)` takes one row of moments
per axis and returns `(samples, 3)`: the block is as long as the longest of
the three shortest lobes, and the other two are designed again at that
length (`lobe(..., samples=)`), where the solver's first step, the smoothest
waveform with those moments, is already within the limits.  For areas of
1e-5 (with M1 = 0), 4e-6 and -2e-5 at 40 mT/m and 150 T/m/s the block is
1.07 ms, the first axis is its shortest lobe at 40 mT/m, and the other two
peak at 5 and 26 mT/m instead of 40; 12 ms to design.  With a nerve model
the response read is that of the three axes together
(`pns(...).norm(dim=-1)`): each axis is held on its own first, and where the
three together are over the limit all are held lower by the ratio and
designed again: that is `pns_hold="slew"`.

With `pns_hold="cuts"`, the default, the three axes are one problem
(`shortest_block` in `lobe.h`).  Their samples follow one another in the
solver's unknowns, with one silent sample between two axes that keeps their
steps apart; each axis has its own moments among the equalities; and only
the cuts tie them together.  What is cut is the response of the three
together, the root of the sum of squares per sample.  It is convex too (a
norm of convex responses that are not negative), and its tangent is the
tangents of the axes, each weighted by its share of the response at that
sample.  Which axis takes how much of the limit, and when, is thereby part
of the answer; the rule above gives every axis the same share at all times.
The block is no shorter than the longest of the three lobes alone, so the
search starts there and goes upward.

The fewest samples for which a block exists is a second-order cone program.
It was solved with Clarabel, outside of the tests (the package is not a
dependency; the lengths it gave are in `test_design.py`).  40 mT/m,
200 T/m/s, 10 us raster, response held to 0.9, samples:

| Block (areas in T/m s; fc: first moment nulled) | Model | Limits only | Exact | Cuts, three axes together | time | Cuts per axis, then a ratio (before) | Slew rule, then a ratio | time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-5 fc, 4e-6, -2e-5 | SAFE | 95 | 96 | 96 | 0.01 s | 97 | 103 | 0.01 s |
| 2e-5, 2e-5, 2e-5 | SAFE | 70 | 84 | 84 | 0.45 s | 94 | 101 | 0.02 s |
| -1.2e-5, 6e-6, -2e-5 | SAFE | 70 | 69 | 70 | 0.01 s | 70 | 70 | 0.01 s |
| 1e-5 fc, -2e-5 fc, 5e-6 | SAFE | 155 | 166 | 166 | 0.24 s | 172 | 204 | 0.05 s |
| 1e-5 fc, 4e-6, -2e-5 | chronaxie | 95 | 184 | 185 | 1.2 s | 196 | 285 | 0.02 s |
| 2e-5, 2e-5, 2e-5 | chronaxie | 70 | 159 | 160 | 0.8 s | 180 | 258 | 0.01 s |
| -1.2e-5, 6e-6, -2e-5 | chronaxie | 70 | 115 | 116 | 0.35 s | 121 | 160 | 0.02 s |
| 1e-5 fc, -2e-5 fc, 5e-6 | chronaxie | 155 | 264 | 266 | 2.8 s | 298 | 373 | 0.02 s |

Together the axes are within 0 to 2 raster steps of the shortest block there
is, 0 to 11 % shorter than cuts per axis with a ratio, and where the model
binds the response ends at 0.897 to 0.900 of the limit.  (In the third SAFE row the limits alone
decide, and the exact program finds one sample less than the solver does
without a model.)  The price is time: seconds under the chronaxie model,
where the block rides the limit and needs a cut per sample.

**Eddy currents nulled at the lobe's end: `eddy_nulled=`.**  An eddy current
of time constant c is driven by every step of the gradient and decays as
exp(-t/c); what is left at the end of a waveform is the sum of its steps,
each weighted by the decay since.  `mr.design.eddy_residual(g, dt,
constants)` reads it, in T/m, and `lobe(..., eddy_nulled=(c1, c2))` makes it
zero for up to three constants: one more equality of the least-squares step
each, next to the moments, so it is met to rounding (1e-12 of what the plain
lobe leaves) and not to a tolerance.  It is GrOpt's constraint and the one of
EN-CODE (Aliotta, Moulin, Ennis, Magn Reson Med 79:663, 2018), from the
papers.  An area of 1e-5 at 40 mT/m and 150 T/m/s: 0.51 ms plain, 1.32 ms
with a 1 ms constant nulled, 3.01 ms with 0.3 and 5 ms nulled.  A real coil
has several constants and amplitudes, which only a measurement gives.

**Moments over part of a lobe: `parts=`.**  GrOpt's paper has moments over
any stretch of the waveform with their own time zero; here they are
`mr.design.Part(start, end, moments, zero)`, up to four per lobe.  Each is
one more row among the equalities of the least-squares step, nonzero over
the part's samples only, so it is met to rounding like a moment of the
whole.  A lobe too short to hold a part is no lobe, which the search for the
shortest one takes as "longer".

```python
Part = mr.design.Part
# 1.5 ms that encode a velocity, then on to a spoiler's area, in one lobe
g = mr.design.lobe((3e-5,), parts=[Part(0.0, 1.5e-3, (0.0, 11.74e-9))], **limits)
# flow compensated at two echoes, 1 and 2.5 ms in, with an area at each
g = mr.design.lobe((None,), parts=[Part(0.0, 1e-3, (5e-6, 0.0), zero=1e-3),
                                   Part(0.0, 2.5e-3, (1e-5, 0.0), zero=2.5e-3)], **limits)
```

Whether a lobe of a length exists is still a linear program, so each case is
checked against SciPy's HiGHS (a test; 40 mT/m, 200 T/m/s, 10 us):

| Lobe | Found | Shortest by linear program | time |
| --- | --- | --- | --- |
| area 1e-5 in the first ms, none over all | 1.35 ms | 1.35 ms | 6 ms |
| 1.5 ms with M0 = 0 and M1 = 11.74e-9, area 3e-5 over all | 2.35 | 2.35 | 11 ms |
| M0 and M1 = 0 at 1 ms and at 2.5 ms, areas 5e-6 and 1e-5 | 2.50 | 2.50 | under 1 ms |
| the last ms rewinds 1e-5, M0 = M1 = 0 over all (time from the end) | 1.92 | 1.91 | 15 ms |
| area 1e-5, first moment 2e-9 about the middle of the first 0.8 ms | 0.80 | 0.80 | under 1 ms |

With a nerve model the cuts apply as they are.  `lobes` takes parts per
axis (`parts=[[...], [], []]`): without a model two blocks come out at the
linear program's length (335 and 400 samples), under the chronaxie model at
396 and 424 where the cone program gives 394 and 422, in 0.7 and 1.5 s.
The slew rule is a poor match for parts: lowering the slew can leave a part
of fixed length without a lobe that fills it, and then there is an error
where cuts find a block.  `diffusion_encoding` does not take parts.

Where the block as the limits alone allow it already passes the nerve model,
it is returned as it is, to the sample.  (A single `lobe` under a model is
found to a hundredth of its length even then.)

**Left out after measuring: forbidden bands for a lobe.**  `read_bands` on
the lobes of the table reads 0 to 0.13 mT/m inside the two example bands
(540 to 640 and 1030 to 1250 Hz), and 2.1 mT/m for a lobe of ten times the
area at 80 mT/m and 200 T/m/s, against a threshold of 8 mT/m: one lobe in a
20 ms window does not drive a resonance.  What does is a lobe repeated at a
band's frequency (an EPI train, a spiral), which is a matter of the echo
spacing or of `traj_to_grad` and `refine`, not of one lobe's shape.

## Diffusion encoding: the shortest echo time for a b-value

`mr.design.diffusion_encoding` designs the diffusion weighting of a spin
echo, and `mr.design.b_value` reads the b-value of any waveform.

```python
found = mr.design.diffusion_encoding(
    1000e6,                      # s/m^2, which is 1000 s/mm^2
    max_grad=74e-3, max_slew=50.0,
    start=5.8e-3,                # excitation's centre to where encoding may begin
    refocus_duration=4.3e-3,     # silent about the middle of the echo time
    time_to_echo=27.1e-3,        # readout before the centre of k-space
    nulled=1,                    # 0: plain; 1: velocity; 2: and acceleration
)
found.gradient      # (samples,), T/m, on a 0.1 ms raster
found.echo_time     # 0.0867 s
found.refocus       # (0.0412, 0.0455): where the refocusing pulse goes
mr.design.b_value(found.gradient, 100e-6,
                  inversions=(found.echo_time / 2 - found.start,))  # 1.0e9
```

The problem is the one of CODE (Aliotta, Wu, Ennis, Magn Reson Med 77:717,
2017), which GrOpt's paper takes up: one waveform of free shape from the
excitation to the readout, zero while the refocusing pulse plays and counted
as inverted after it, with moments nulled at its end.  For an echo time the
largest b-value is looked for; the shortest echo time that reaches the
b-value asked for is found by halving.  A usual encoding puts the same lobes
on both sides of the pulse and leaves the time before it, which the readout
makes longer than the time after, partly unused.  A free shape uses it: at
b = 1000 s/mm^2 the plain encoding below has 27.5 ms of gradient before the
pulse and 6.2 ms after.

It runs on the solver of the lobes (`runtime/design/lobe.h`, on
`runtime/common/admm.h`), written from the two papers; no program of either
was used (GrOpt's is GPL and was not read).  Two things are ours.

- **How the b-value is climbed.**  The b-value is a convex function of the
  waveform, so its maximum is not a convex problem.  CODE maximizes the
  integral of F instead (F is the running integral of the waveform), but that
  integral is the first moment, and is zero for every velocity-compensated
  waveform.  Here the solver's least-squares step is pulled along the slope of
  the b-value at the current waveform, renewed at every step, from a first
  pull shaped as the Legendre polynomial that F must resemble (constant,
  linear or quadratic for 0, 1 or 2 nulled moments).
- **When an echo time is accepted.**  Every limit is a box about zero and the
  moments are zero, so an iterate divided by how far it is outside its limits
  is a waveform within all of them.  An echo time is accepted as soon as such
  a waveform reaches the b-value, and the waveform is scaled down to the
  b-value exactly.  What is returned is therefore always within its limits,
  with moments at rounding (1e-10 of what the absolute waveform would give)
  and no sample inside the refocusing pulse.

There is no certificate for a problem that is not convex.  As a reference,
SciPy's SLSQP was run on the largest b-value of a fixed echo time, from six
random waveforms each: the solver here reaches 99.95 % or more of its best
in all three moment cases, and in the tests SLSQP fails to reach the b-value
three raster steps under the echo time returned.
Over 150 random settings (b from 100 to 3000 s/mm^2, 30 to 200 mT/m, 50 to
200 T/m/s, readouts of 2 to 40 ms before the echo, three rasters, with and
without a nulled eddy current) every encoding was within its limits, a larger
b-value never came out shorter, and none was longer than the two trapezoids
(at best equal, where the two sides of the pulse have the same room); 0.06 s
on average, 0.3 s at most.

Measured, one axis at 74 mT/m and 50 T/m/s (the limits of the CODE paper),
0.1 ms raster, refocusing pulse 4.3 ms, with the readouts of the paper's
three protocols.  "Two trapezoids" is the Stejskal-Tanner pair with the first
lobe as early and the second as late as the sequence allows:

| b (s/mm^2), start, time to echo | two trapezoids | free shape | velocity nulled | and acceleration | time per design |
| --- | --- | --- | --- | --- | --- |
| 1000, 5.8 ms, 27.1 ms | 79.1 ms | 70.9 ms | 86.7 ms | 103.7 ms | 0.03 to 0.05 s |
| 500, 5.3 ms, 26.4 ms | 72.9 | 63.7 | 74.5 | 89.5 | 0.03 s |
| 350, 5.4 ms, 25.3 ms | 69.0 | 59.9 | 69.7 | 82.9 | 0.02 to 0.03 s |

The free shape is 10 to 13 % shorter than the two trapezoids; the paper
reports 11 % for the first row and 9 % on average.  **The paper's echo times
themselves are not reproduced** (it gives 75 and 67 ms for the first row, 72
ms for the second with velocity nulled, 76 ms for the third with
acceleration nulled): with the timing as read here, two trapezoids at 75 ms
on one axis reach 570 s/mm^2, not 1000, so its protocols had more gradient
or other timing than this table assumes (it encodes along oblique
directions).  On a 10 us raster the same designs take 0.3 to 0.9 s and come
out 0.1 to 0.2 ms longer.

With a nerve model (`pns_model=`, as for a lobe) the response of the
encoding is held to the limit, by the lobe's cuts.  During the climb of the
b-value the cuts stay as they are (a bound holds for every waveform under
the limit, whatever its b-value), and new ones are added between climbs.
With `pns_hold="slew"` it is the lobe's rule instead, which slows the
millisecond before a sample over the limit; that is a poor match for an
encoding that is over the limit at most of its ramps, so the rule is also
tried under 0.7, 0.5, 0.35 and 0.25 of the slew limit and the shortest
encoding is kept.  At 200 T/m/s, held to 0.8, raster 0.1 ms (without a
model the first row is 68.7 ms and SAFE reads 1.61 on its worst axis):

| Moments nulled | SAFE, cuts | time | SAFE, slew rule | time | Chronaxie, cuts | time | Chronaxie, slew rule | time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 69.7 ms | 0.12 s | 70.9 ms | 0.07 s | 74.5 ms | 1.3 s | 77.5 ms | 0.05 s |
| M0, M1 | 85.7 | 0.09 s | 86.7 | 0.14 s | 90.9 | 3.4 s | 93.6 | 0.09 s |
| M0, M1, M2 | 102.5 | 0.28 s | 103.9 | 0.21 s | 109.7 | 5.7 s | 112.9 | 0.11 s |

With cuts the response ends at 0.795 to 0.800; with the rule between 0.73
and 0.807.  Held on the x axis alone the first SAFE encoding is 68.9 ms
(69.3 with the rule).  The seconds under the chronaxie model are the price
of several hundred bounds on 700 samples; no exact reference was run for
the encodings, so how close to the shortest they are is not known.

With `eddy_nulled=` the eddy currents left where the readout starts are
nulled for up to three time constants, as for a lobe (EN-CODE).  First row
of the table: the plain encoding leaves 6.2 mT/m at a constant of 80 ms;
nulling it costs 8 ms of echo time (78.9 ms, still under the two trapezoids'
79.1 ms, which leave their own); 20 and 80 ms together: 83.9 ms; with
velocity nulled as well: 105.7 ms (80 ms) and 113.1 ms (both).  The paper
reports 78 ms against 80 ms for two trapezoids on its own protocol, whose
timing is not the one of this table.

**Not there:** the moments of the slice selection and the readout are not
counted; an encoding that differs on the two sides of the pulse leaves a
phase from the concomitant field, which CODE corrects on the scanner and
which is not computed here; several refocusing pulses; a b-tensor on three
axes.  Forbidden bands are not a constraint either, and the encodings
above do not need one under the reading of `read_bands`: inside the two
example bands they read 1.4 to 1.8 mT/m at 50 T/m/s and 4.2 to 5.6 mT/m at
200 T/m/s, against 8 mT/m (windows every 1 ms).  Read your own with
`read_bands`; a scanner with tighter thresholds may refuse what passes here.

## Pulses: what they cost, and Shinnar-Le Roux design

Three functions for RF pulses, in tesla on their raster, all copied from
pypulseqpp:

| Here | From pypulseqpp | What it gives |
| --- | --- | --- |
| `rf_power(b1, dt)` | `_calc_rf_power.py` (MATLAB Pulseq's `calcRfPower`) | energy, peak power, RMS B1 over the pulse or a repetition |
| `sar(b1, model, dt, drive_per_tesla=...)` | `src/cpp/pulseq/rf_safety.cpp`, `safety/_sar.py` | SAR at each virtual observation point, the largest, and whole-body SAR, for a shim |
| `slr(flip, duration=...)` | `_slr.py`, `_rf_pulses.py`, `src/cpp/bindings/slr.cpp` | a slice-selective pulse by the Shinnar-Le Roux algorithm |

`rf_power` and `sar` are a few lines of PyTorch and can be differentiated by
the pulse and by the shim, so they can sit in a loss.  The SAR model is the
caller's: matrices `Q` with `SAR = v^H Q v` for the channels' drives `v`.

```python
b1 = mr.design.slr(math.pi, duration=4e-3, dt=4e-6, time_bandwidth=8.0,
                   kind="se", root_flip=True)          # (1000,) complex, tesla
cost = mr.design.rf_power(b1, 4e-6, duration=tr)       # .energy .peak_power .rms
local = mr.design.sar(b1, model, 4e-6, drive_per_tesla=k, shim=w, duration=tr).local
```

**The design.**  pypulseqpp's `_slr.py` follows SigPy's `sigpy.mri.rf.slr`
(BSD 3-Clause, `third_party/SigPy`), which follows Pauly's `rf_tools`: the
slice profile is a filter, the filter's ripples follow from the profile's by
the kind of pulse (small tip, excitation, spin echo, inversion, saturation),
and the inverse SLR transform turns the filter into a pulse that the full
Bloch equation, not the small-tip approximation, takes to that profile.
What changed in the copy:

| | pypulseqpp | Here |
| --- | --- | --- |
| Least-squares filter | `scipy.signal.firls` | the same routine written out in NumPy (`_firls_odd`; `third_party/SciPy`), since mrlang does not depend on SciPy |
| Equiripple filters (`"pm"`, `"min"`, `"max"`) | `scipy.signal.remez` | SciPy's own Parks-McClellan program, copied into the design module (`runtime/design/remez.h` from `scipy/signal/_sigtoolsmodule.cc`): 156 filters and 296 pulses are the same to the last bit |
| Root-flip search | `std::thread`, compares peaks as they are | OpenMP; peaks within 1e-9 of each other are a tie and the lower pattern wins |
| FFT in the search | product on `std::complex` | the product written out on real and imaginary parts: same digits, five times faster with GCC 12 and 13 |
| gSlider, Hadamard and recursive designs | there | copied (next section) |
| B1-selective design | there | copied (below) |

The tie rule matters because a set of flips and its complement give a pulse
and its mirror image in time, whose peaks differ by rounding alone (1e-11
here): which of the two pypulseqpp returns depends on the machine's LAPACK
and its thread count.  With the rule mrlang returns the same pulse at the
three instruction levels; against pypulseqpp the peaks agree to 1e-8 and the
pulses are sometimes the other member of a tie.

Measured (`src/tests/test_design.py`, and a sweep of 390 designs against
pypulseqpp 0.0.111 at 64 to 1000 samples, time-bandwidth 2 to 12, five kinds,
two filters, with and without `cancel_alpha_phase`): the pulses without root
flipping agree to 2e-11 of their peak.  A Bloch simulation (`mr.spinors`) of each
kind gives the profile asked for (4 ms, time-bandwidth 8, ripples 1 %):

| Pulse | In the band | Outside |
| --- | --- | --- |
| small tip, 20 degrees | transverse within 0.007 of sin(20 degrees) | below 0.002 |
| excitation, 90 degrees | transverse 0.997 to 1.000 | below 0.012 |
| spin echo, 180 degrees | refocused fraction above 0.98 | below 0.005 |
| inversion | Mz below -0.97 | Mz above 0.99 |

Root flipping (Sharma, Lustig and Grissom, MRM 75:227, 2016) spreads the
pulse's energy in time by reflecting roots of the filter, which keeps the
magnitude of the profile and gives up its phase.  The same 4 ms pulses on a
4 µs raster, peak B1 without and with it (cloud CPU, 4 threads):

| Time-bandwidth | Spin echo | Inversion | Excitation | Design time with root flip |
| --- | --- | --- | --- | --- |
| 4 | 22.4 to 18.3 µT | 21.8 to 18.7 µT | 6.2 to 6.3 µT | 0.1 s |
| 8 | 46.9 to 19.2 µT | 49.0 to 19.9 µT | 12.7 to 7.6 µT | 0.1 to 0.2 s |
| 12 | 70.2 to 22.8 µT | 74.0 to 24.2 µT | 19.3 to 9.4 µT | 0.3 to 0.65 s |

The RMS B1 changes by 12 % at most, so root flipping answers a peak B1
limit, not a SAR limit.  A design without it takes 25 to 35 ms; designs are cached
by their arguments.

Not here: SAR over the sliding windows of a whole sequence (pypulseqpp's
`check_sar` over 10 s and 6 minutes).  It walks the blocks of a Pulseq
sequence, and mrlang has no sequence of blocks to walk: the check stays in
pypulseqpp, and `sar` gives the same numbers for one pulse or one repetition.
Parallel-transmit pulses and shims are under "Pulses designed against maps"
below.

The equiripple filters and the flip: the pulse is scaled, as in pypulseqpp, so
that the centre of the band gets the flip exactly.  A least-squares filter
ripples least at the centre; an equiripple one ripples there as much as
anywhere, and in this example its gain at the centre is at the top of the
ripple.  The rest of the band then lies below: a 90 degree excitation of
4 ms and 2 kHz has a transverse magnetization of 0.997 to 1 across its band
with `"ls"` and of 0.953 to 1 with `"pm"`, `"min"` or `"max"`.  The minimum-phase
pulse has its peak at 83 % of its duration and a peak B1 of 10.1 uT, against
12.7 uT for `"ls"` and 11.3 uT for `"pm"`.

### The nominal flip is the one at the centre

Matteo (2026-12-23): "for standard pulses the nominal flip angle is the one
in center of slice, not the average over it".  Every pulse of `mr.design`
was played through `mr.spinors` at the centre of what it selects
(`test_the_nominal_flip_is_the_one_at_the_centre_of_the_slice`):

| Pulse | Flip at the centre over the flip asked for | |
| --- | --- | --- |
| `slr`, every kind and filter | 1.00000 | as it was (the rule above) |
| `multiband`, each band | 0.998 to 1.001 | as it was: the single pulse's, plus what the other bands leak |
| `spectral_spatial`, centre of the slice on resonance | 1.0000000 | as it was |
| `slr(root_flip=True)`, 90 degrees (`"ex"`, `"sat"`) | 1.031 to 1.065 and 0.980 to 0.992 before, 1.00000 to 1.00003 now | **changed** |
| `selective_2d`, closed formula | fitted over the pattern before, the centre of the target now | **changed**, see its section |
| `slr(root_flip=True)`, 180 degrees | 0.90 to 0.97 | left: see below |
| `gslider`, `hadamard`, centres of the sub-slices | 0.976 to 0.984, 1.024 to 1.030 | left: see below |
| `b1_selective`, centre of the band of B1 | 0.974 (small tip), 0.964 (90), 0.907 (180) | left: see below |
| `small_tip`, `spokes`, `rf_shim`, `large_tip` | fitted to a pattern of flips | by design |

Root flipping in pypulseqpp 0.0.111 (after SigPy) scales the profile's
*peak* to the top of the ripple band, `sin(flip / 2 + atan(2 d1) / 2)`.
For 90 degree pulses the centre is now given the flip instead, as for the
pulses that are not root-flipped; the search for the flips is unchanged.
The peak B1 of the excitation compared with pypulseqpp falls by 4.3 %.

What is left as it is, and why:

- A root-flipped 180 degree pulse cannot be raised: its profile peaks
  beside the centre and beta cannot pass 1.  In beta the centre is 0.1 to
  1.3 % under 1, which is 3 to 10 % in angle because the angle is steep
  there; of the refocused signal it is at most 2.5 %.
- `gslider` and `hadamard` fit one filter to sub-slices of both signs: the
  centre of the slab can be a change of sign, so no one point carries the
  flip, and the sub-slices lie within the ripple the filter was given.
- `b1_selective` keeps a constant amplitude and selects by its frequency
  sweep; its flip cannot be scaled by the amplitude, which is the axis it
  selects along.  The shortfall is the accuracy of the design itself.

These three are pypulseqpp's designs unchanged (equal to it in the tests).

## Slabs in sub-slices, and trains with one profile

Three more designs from pypulseqpp's `_slr.py` (after SigPy's `dz_gslider_b`,
`dz_hadamard_b` and `dz_recursive_rf`), copied whole:

```python
b1 = mr.design.gslider(math.pi / 2, 5, 2, duration=6e-3, dt=4e-6)    # sub-slice 2 of 5 at pi
b1 = mr.design.hadamard(math.pi / 2, 4, 3, duration=6e-3, dt=4e-6)   # row 3 of a 4 x 4 matrix
train = mr.design.recursive_slr(5, duration=4e-3, dt=4e-6)           # (5, 1000): same signal each
```

| Here | From pypulseqpp | Checked |
| --- | --- | --- |
| `gslider` | `design_gslider`, `make_gslider_pulse` | 168 designs equal to 1.5e-14; the chosen sub-slice comes out opposite in phase to the others, excitation above 0.98 in the slab and below 0.02 outside |
| `hadamard` | `design_hadamard`, `make_hadamard_pulse` | 87 designs equal to 6e-13; the sub-bands carry the signs of the four rows of a 4 x 4 matrix, at most 0.058 outside the slab |
| `recursive_slr` | `design_recursive_slr`, `make_recursive_slr_pulses` | 24 trains equal to 2e-8; five pulses each excite 0.447 (1 / sqrt 5) of the magnetisation within 0.015 across the slice |

SciPy's `hilbert` and `hadamard` are written out in NumPy (`_analytic`,
`_hadamard`).

`multiband(b1, dt, bands, spacing, phases="wong")` is pypulseqpp's
`make_sms_pulse` with its phase schedules (`_band_phases.py`; Wong's and
Malik's tables through SigPy): one pulse modulated into equally spaced
bands, equal to pypulseqpp's to 5e-16.  Eight bands in phase peak at 7.3
times the single band; with the quadratic, Wong's and Malik's phases at 3.9,
3.2 and 4.0 times.

`adiabatic(kind, duration=...)` is pypulseqpp's `make_adiabatic_pulse`
(`_adiabatic.py`): hyperbolic secant and WURST as PyPulseq builds them (MIT,
`third_party/PyPulseq`), BIR-4 and GOIA-WURST after SigPy's
`sigpy.mri.rf.adiabatic`; `half_passages` is its `make_half_passages`.
Written in PyTorch and equal to pypulseqpp to 3e-14 in the seven cases
tried.  In the test helper's simulation the default hyperbolic secant (10 ms,
13.2 µT) inverts below Mz = -0.98 at 1, 1.5 and 2 times its amplitude, and
the BIR-4 turns by 90 degrees (transverse above 0.98) over the same range.
For GOIA-WURST the gradient's shape comes back with the pulse.

`b1_selective(flip, amplitude, center=1.0, width=0.2)` is pypulseqpp's
`make_b1_selective_pulse` (`_b1_pulses.py`, `design_b1_selective`; after
SigPy's `b1sel`): constant amplitude, modulated frequency, no gradient.  A
0.5 rad pulse at 10 µT (94 ms) excites 0.46 to 0.47 at 0.95 to 1.05 of the
nominal B1, where sin(0.5) is 0.48, and under 0.002 at 0.8 and 1.2.
`bloch_siegert(amplitude, duration)` is its `make_bloch_siegert_pulse`: at
0.2 and 0.4 of its amplitude it phases the transverse magnetisation by 0.146
and 0.58 rad, four times for twice the B1, and tips nothing.  Both equal
pypulseqpp's to 4e-14.

`b1_gslider` and `b1_hadamard` are pypulseqpp's `_b1_gslider_pulse` and
`_b1_hadamard_pulse` (the `selection='b1'` forms of its gSlider and Hadamard
makers): the band of B1 is split into sub-bands, one at a phase to the rest
or all signed by a Hadamard row, by playing the filters of `gslider` and
`hadamard` as the sweep of `b1_selective`.  35 pulses equal pypulseqpp's to
1e-14.  Played through the simulation at 10 uT: both halves of the band get
sin(flip) to 0.01, 180 degrees apart to 0.15 rad, and under 0.002 outside
the band; the pulses are long (75 ms for two Hadamard sub-bands over 0.5 to
1.5 of the nominal B1, 113 ms for two gSlider sub-bands over 0.75 to 1.25).

`spectral_spatial(flip, thickness, spectral_bandwidth, max_grad=, max_slew=)`
is pypulseqpp's `make_spsp_pulse`: slice-selective subpulses, one per lobe of
an alternating gradient, weighted by a spectral envelope, so a slice is
excited only within a band around the carrier.  Both are small-tip SLR
designs, and each subpulse is played over its whole lobe, ramps included,
with `verse`.  It returns the pulse, the gradient at the pulse's samples and
as corner points, and the area of the lobe that rephases the slice.  398
pulses equal pypulseqpp's to 2e-14 (pulse, corner points, rephasing area) and
178 are refused by both.  Played through `mr.spinors` (30 degrees, 10 mm,
300 Hz, 12 subpulses, 10.08 ms, 2.5 uT at its peak): the centre of the slice
gets the flip on resonance, half of it at +-150 Hz, under 1 % of full
magnetization from 300 to 700 Hz, and the band again at 1190 Hz, one over the
time between subpulses; the slice is 9.6 mm wide at half height.  At the fat
frequency of 3 T (-440 Hz) up to 6 % is excited off the slice's centre, which
is what opposed lobes without fly-back cost.

`selective_2d(flip, gradient, dt, fov=, matrix=)` is the design of
pypulseqpp's `make_2d_selective_pulse` (with `_selective_target` and
`_small_tip_weights`) on a gradient you give: the pulse is the Fourier
transform of a 2-D pattern (an ellipse, or any `target`) read along the
excitation k-space of the gradient and weighted by the length of each step.
pypulseqpp builds its spiral with its compiled trajectory designer; here the
gradient comes from `traj_to_grad` on any path, followed by its retrace so
that nothing is left to rephase.

Three things in it differ from pypulseqpp 0.0.111, because each was a fault
there; all three are being fixed in pypulseqpp too (its pull request 318).
A centred disc on a gentle gradient, which is what its tests used, hides
all of them.

1. **The sign of the transform.**  An off-centre pattern came out mirrored
   through the centre, in `mr.spinors` and in pypulseqpp's own `sim_bloch`
   alike: a patch asked for at (+60, +20) mm appeared at (-60, -20) mm
   (0.158 there, 0.021 where it was asked for).  Only this one-channel
   formula had it; pypulseqpp's parallel-transmit model has the simulator's
   sign.
2. **The scale.**  The pulse was scaled so that its area is the flip, which
   is the flip at the centre of the field of view.  A pattern that is small
   or zero there got several times the flip asked for.  Here the flip is
   the one at the centre of the target (pypulseqpp's `_flip_reference` and
   `_response_scale`, its pull request 319): the small-tip response of the
   shape there, which is the simulator at a tiny flip, is brought to the
   pattern's value.  The centre is the centre of the disc, or for a
   `target` the points farthest from its half-maximum contour.  (Until
   2026-12-23 the scale was fitted over the whole pattern by least squares,
   which is an average and sat 4 to 8 % higher.)
3. **Half a sample.**  Excitation k-space at a sample was the moment still
   to come from the sample's start.  Pulse and gradient play through the
   sample together, so it is the moment from its middle; the difference
   blurs the pattern where the gradient moves far within one sample.

Measured on a single-shot spiral from the sweep (200 mm, matrix 24, 40 mT/m,
150 T/m/s, 9.94 ms with its retrace), 20 degrees (sin 20 = 0.342), played
through `mr.spinors`; the error is the rms distance to the pattern over the
grid, and the last row is the least-squares design `small_tip`:

| | 60 mm disc at the centre | | | 60 by 50 mm patch at (+50, -30) mm | | |
| --- | --- | --- | --- | --- | --- | --- |
| | peak B1 | inside | error | peak B1 | inside | error |
| as in pypulseqpp 0.0.111 (sign corrected) | 3.2 uT | 0.261 to 0.375 | 0.0148 | 82.5 uT | 0.118 to 1.000 | 0.397 |
| k-space from the middle of the samples | 3.2 | 0.316 to 0.375 | 0.0113 | 95.0 | 0.088 to 1.000 | 0.431 |
| and the scale fitted over the pattern | 3.2 | 0.316 to 0.375 | 0.0113 | 2.8 | 0.241 to 0.366 | 0.0184 |
| and the flip at the centre of the target: `selective_2d` | 3.1 | 0.309 to 0.367 | 0.0115 | 2.7 | 0.231 to 0.352 | 0.0186 |
| `small_tip` | 3.5 | 0.315 to 0.376 | 0.0094 | 4.2 | 0.263 to 0.373 | 0.0116 |

At the centre of each target the last formula reaches 0.342, the flip
asked for; its error over the grid is 1 to 2 % above the fitted scale's,
which minimises exactly that.  With the scale fitted but k-space from the
start of the samples the patch has an error of 0.036.  The closed formula takes 0.03 s and `small_tip`
0.2 to 0.5 s; far from the centre under a fast gradient the formula is the
less exact of the two, because it cannot account for what the gradient
turns within a sample.

### Pulses designed against maps: `small_tip`, `rf_shim`, `spokes`, `large_tip`

`small_tip(target, gradient, dt, positions, maps=, off_resonance=)` is the
spatial-domain design (Grissom et al., 2006) behind pypulseqpp's
`make_2d_selective_pulse(b1_maps=...)`: least squares between a pattern of
flips at given positions and the small-tip response of the pulse, with one
waveform per transmit channel when `maps` say what each channel reaches
where.  It takes pypulseqpp's settings (`ptx.design` in
`src/cpp/bindings/ptx.cpp`: 30 steps of conjugate gradients, a ridge on the
pulse's power, weights per position, and `magnitude_only`, which leaves the
pattern's phase free by handing the target the phase the pulse reached, ten
times).  `selective_2d` calls it when given `maps`, `off_resonance`,
`magnitude_only` or `regularization`.

Two things are mrlang's own instead of copies, after Matteo's rules for the
design tools:

* **The model is the simulator.**  pypulseqpp writes the response out as a
  sum of phasors, `-i sum_c S_c(x) sum_j b_c(j) exp(-2 pi i (x . k_j + f (t_j - T)))`.
  Here the response is `mr.spinors` played on the pulse scaled down to a flip
  of 1e-4 rad at most, where it is linear to two parts in a billion, and its
  adjoint is the simulator's backward pass (`mr.TorchOp` derives it).  The
  design file holds no physics.  It follows whatever the simulator plays, and
  the pattern lands where the simulator shows it.
* **The solver is `mr.cg`** on the normal equations of that operator.

The two models are not the same, and the difference is physical.  The sum of
phasors treats each sample as an instant; the simulator turns the spins about
pulse and gradient together through the sample, so the pulse acts from the
middle of the sample (half a sample of gradient later than in pypulseqpp's
sum) and loses a little where the gradient turns the spins far within one
sample.  On the single-shot spiral used above (40 mT/m, 150 T/m/s, samples of
10 us) the responses to a random pulse differ by 17 %; with the gradient at
4 mT/m by 1.9 %, at 1 mT/m by 0.14 %.  On that slow gradient, with a ridge
and the solves run to convergence, the pulses of the two designs agree to
1e-3 (maps, off-resonance, weights and free phase; tested where pypulseqpp is
installed).  Without a ridge the problem has many near-solutions and the
number of steps decides which one comes out, here as there.

This also settles where pypulseqpp's mirrored 2-D pattern comes from: its
parallel-transmit model has the sign of the simulator; only the closed
formula for one channel (`_small_tip_weights`) has the other.

On the spiral above (200 mm, matrix 24, 497 samples out), a 20 degree patch
of 60 by 50 mm centred at (+30, -20) mm, played through `mr.spinors`
(sin 20 degrees is 0.342):

| Design | Peak B1 | Inside the patch | Most outside | Time |
| --- | --- | --- | --- | --- |
| one channel, uniform field | 2.96 uT | 0.270 to 0.395 | 0.068 | 0.2 to 0.5 s |
| the same pulse on a body 40 Hz/100 mm + 20 Hz off | | 0.262 to 0.384, phase spread 0.36 rad | 0.097 | |
| designed for that off-resonance | 3.77 uT | 0.272 to 0.392, phase spread 0.014 rad | 0.068 | 0.2 s |
| the uniform design through one coil's map | | 0.194 to 0.372 | 0.069 | |
| 4 channels with their maps | 2.81 uT | 0.282 to 0.388 | 0.053 | 0.3 s |
| 4 channels, phase free | 9.73 uT | 0.298 to 0.380 | 0.045 | 3.6 s |
| 4 channels, off-resonance, ridge 30 | 1.47 uT | 0.272 to 0.382 | 0.063 | 0.3 s |

Leaving the
phase free triples the peak here unless a ridge holds it, as in pypulseqpp
(9.9 uT).  A step costs two plays of the pulse over all positions; on four
cores the design takes about twice pypulseqpp's compiled sum (0.2 against
0.1 s at 144 positions, 3 channels, 1415 samples, 30 steps).  It runs in
single precision, the precision of mrlang's solvers on PyTorch operators.

`rf_shim(maps, mask, target=)` gives one complex weight per channel so that
the combined field has the magnitude asked for, its phase left free:
pypulseqpp's `calc_rf_shim` with the magnitude least squares of its
`ptx.cpp`, which follow SigPy's `sigpy.mri.rf.shim`.  One unknown per
channel makes a small dense system, solved directly with `torch.linalg`, as
there.  40 random cases (2 to 8 channels, masks, target maps, ridges, a
channel that reaches nothing) equal pypulseqpp's to 2e-14.

`spokes(flip, maps, fov, thickness, max_grad=, max_slew=, count=)` is
pypulseqpp's `make_spokes_pulse` with the greedy search of its `ptx.spokes`
(Grissom et al., 2012): a slice-selective pulse of a few subpulses, each on
the flat top of a lobe of the alternating slice gradient and each with its
own weight per channel, with in-plane blips between them.  The spokes are
picked one at a time from a grid in excitation k-space (the one whose own
fit to what is left is largest, added alternately before and after the
others), and all weights are refitted by magnitude least squares each time.
It returns the waveforms, the gradient at the pulse's samples and as corner
points, the spokes' places and weights, and the areas that must follow the
pulse.  The trapezoids are PyPulseq's shortest ones.  30 pulses (2 to 8
channels, 1 to 5 spokes, masks, ridges, two sets of limits) equal
pypulseqpp's: waveforms to 3e-12, corner points and rephasing areas to the
last digit.  The search is a few small dense solves, written with
`torch.linalg`; scoring the candidates needs one factorisation for all of
them, since their phasors have size 1.  A design takes 0.01 to 0.3 s
(pypulseqpp's compiled, threaded search is about three times faster).

Played through `mr.spinors` with its rephasers (8 channels around a 220 mm
body, each with its own phase slope, a 5 mm slice, 20 degrees, sin 20 = 0.342):

| Spokes | Length | Peak B1 | In the slice | Spread (std / mean) |
| --- | --- | --- | --- | --- |
| 1 | 1.01 ms | 3.2 uT | 0.307 to 0.376 | 5.9 % |
| 2 | 2.02 ms | 6.2 uT | 0.333 to 0.349 | 0.8 % |
| 3 | 3.03 ms | 6.1 uT | 0.335 to 0.348 | 0.6 % |
| 5 | 5.05 ms | 6.2 uT | 0.340 to 0.344 | 0.2 % |

The slice is 4.5 mm wide at half height and under 0.001 beyond 1.5
thicknesses.  One spoke is a static shim, but a cruder one than `rf_shim`
finds on the same maps (2.7 %): the search starts each fit from one phase
everywhere and stops at 1 % change, as in pypulseqpp, where `rf_shim` starts
from the most efficient drive and stops at 1e-6.

`large_tip(target, gradient, dt, positions, ...)` is for flips beyond the
small-tip range: gradient descent on the pulse against the simulated
magnetization, from the small-tip design.  The formulation is
AutoDiffPulses' (Luo et al., IEEE TMI 2021; MIT; `adpulses/metrics.py`,
`penalties.py`, `optimizers.py`): squared error of the magnetization per
position (`err_l2`; with `magnitude_only` the transverse magnitude,
`err_ml2xy`, with the longitudinal error added so that an inversion is a
target too) plus a penalty on power (`pen_l2`).  From mrlang: the simulator
is `mr.spinors` with its own gradient, the descent is `mr.adam`, and a peak
limit is the projection `mr.priors.Ball` after each step, where
AutoDiffPulses maps the amplitude through a tangent and descends with
L-BFGS (which mrlang's solver module does not have yet) and also moves the
gradient waveform (not done here).  The best pulse seen is returned, so the
result is never worse than its start.

What it gains depends on the case, and on a closed spiral with the phase
fixed it is little: such trajectories keep a small-tip design good to large
flips, which is known (Pauly's linear class of large-tip pulses).  The
90 degree patch of the tests, one channel, power weight 1, 300 steps:

| Pulse | Peak B1 | Error of \|Mxy\|, rms | Error of Mz, rms | Time |
| --- | --- | --- | --- | --- |
| small-tip design | 25.0 uT | 0.047 | 0.048 | |
| `large_tip`, phase fixed | 27.6 uT | 0.046 | 0.044 | 1.2 s |
| `large_tip`, phase free | 24.4 uT | 0.029 | 0.010 | 1.4 s |
| phase free, peak held at 17 uT | 17.0 uT | 0.031 | 0.011 | 1.3 s |
| small-tip, 3 channels | 18.7 uT | 0.039 | 0.033 | |
| `large_tip`, 3 channels, phase fixed | 28.9 uT | 0.034 | 0.029 | 1.6 s |

Without the power weight the error keeps falling slowly (a third lower
after 1000 steps) while the peak grows sixfold: a binary patch on this grid
cannot be reached, and the descent spends B1 on its edges.  A 180 degree
patch stays poor on this trajectory with either design (|Mxy| up to 0.5
left inside).

## VERSE: trading peak B1 against time

A slice-selective pulse and its gradient can be reshaped together without
changing the slice: play a stretch of the pulse slower and lower, with the
gradient lowered by the same factor, and every place in excitation k-space
receives what it received before (Conolly et al., 1988).  Two functions:

```python
onto = mr.design.verse(b1, gradient, dt=2e-6)       # the pulse under a given gradient
pair = mr.design.min_time_verse(                    # the shortest pair within limits
    b1, 9.39e-3, dt=2e-6, max_b1=15e-6, max_grad=40e-3, max_slew=150.0)
pair.b1, pair.gradient                              # 2.38 ms where b1 took 4 ms at 47 uT
pair.shift, pair.mean_shift                         # what it costs off resonance
```

| Here | From |
| --- | --- |
| `verse` | pypulseqpp, `_verse_to_trapezoid` in `_rf_pulses.py`, for any gradient of one sign and not only a trapezoid; equal to it on a trapezoid up to its one scale factor (it scales by the gradient over its maximum and leaves the flip to the event, here the flip is kept) |
| `min_time_verse` | the method of Lee, Lustig, Grissom and Pauly, MRM 61:1471, 2009, from the paper; the sweep is `traj_to_grad`'s |
| a gradient limit per sample of the path (`max_grad` as a tensor) | new in `runtime/design/sweep.h`, 12 lines: the sweep already carried a limit along the path for the forbidden bands |

No code was found to copy for the limit-driven version: pypulseqpp has only
the trapezoid mapping, SigPy's `mri/rf` has no file for it, and the MATLAB tools of the papers
(Hargreaves's minimum-time VERSE of 2004, the time-optimal gradient tool the
2009 paper modified) state no licence.  The 2009 paper's point is that none
is needed beyond a time-optimal sweep: along excitation k-space the ratio
`W` of pulse to gradient is fixed, so a peak B1 is a gradient limit
`max_b1 / |W|` that changes along the path.  That is what the coordinator
suggested and what is done: the path is a straight line, the limit is passed
to the sweep copied in step 1, and the pulse follows by `verse`.  Because the
gradient is limited at the path's samples and on the gradient raster while
the pulse is read on its own raster, the first sweep overshoots the peak by 1
to 2 %; the limit is lowered by that and swept again, a few sweeps in all.

Measured on a 4 ms refocusing pulse for a 5 mm slice (`slr`, time-bandwidth
8, 47.0 µT at its peak, 9.39 mT/m), limits 40 mT/m and 150 T/m/s, RF raster
2 µs, gradient raster 10 µs; 2 to 50 ms per design:

| Peak B1 allowed | Duration | Energy | Mean shift per Hz | Refocused at the slice's best place, 220 Hz off | 440 Hz off |
| --- | --- | --- | --- | --- | --- |
| given pulse, 47.0 µT | 4.00 ms | 1 | 1 | 1.000 | 1.000 |
| 40 µT | 1.56 ms | 1.30 | 0.66 | 1.000 | 0.994 |
| 25 µT | 1.83 ms | 0.90 | 1.00 | 0.997 | 0.957 |
| 15 µT | 2.38 ms | 0.58 | 1.62 | 0.972 | 0.840 |
| 10 µT | 3.13 ms | 0.40 | 2.40 | 0.912 | 0.823 |

On resonance the refocusing profile differs from the given pulse's by 3e-4
at most, the peak is within 0.1 % under its limit, the gradient's area is the
given one to 7e-5 and the slew is 149.9 T/m/s.  So the same slice takes 2.4
ms and 58 % of the energy at a third of the peak.

**Off resonance.**  A spin `f` hertz off resonance is excited as if it lay
`f / (gamma G)` away, and under a constant gradient that moves the slice
without changing it.  Under VERSE the gradient is lowest where the pulse is
strongest, so the middle of the pulse sees the slice further away than its
edges do, and the profile is blurred as well as moved.  `Verse.shift` is that
factor at each sample of the pulse, relative to the given pulse (3.2 in the
middle of the 15 µT pulse), and `Verse.mean_shift` its average weighted by
the pulse's amplitude.  For an excitation the mean predicts the slice's
displacement: a 90 degree pulse of the same kind brought from 12.7 to 5 µT
has a mean of 1.53, and its slice at 220 Hz lies 0.86 mm off where the given
pulse's lies 0.55 mm off, while its width grows from 5.2 to 6.0 mm.  For a
refocusing pulse the loss is the column above.  The profiles in the tests
come from the simulation's RF operator, `mr.spinors` (one exact rotation per
sample, with a gradient that changes sample by sample and an off-resonance);
the design module has no Bloch code of its own.  The table was computed with
a hard-pulse product written for the tests before that operator existed; the
two pairs agree to 1e-5 on a 90 degree pulse of 1000 samples.

The limit-driven pair starts and ends at rest, so the gradient's ramps carry
part of the pulse.  A rephasing lobe after it is `lobe`'s job.

## Tuning a block inside a TR that repeats forever

Matteo (2026-12-22): "a co-simulation where we can optimize individual blocks
within a full TR (assuming it plays infinite times?) to fine tune params
on-the-fly".  `mr.design.tune` is the first version of it:

```python
def score(p):                                  # what to raise, by the numbers of the block
    tr = mr.Train().pulse(p["flip"]).wait(TE).sample().wait(p["tr"] - TE).spoil()
    s = mr.EPGSequence(tr, repetitions="auto")(T1, T2).abs()[0]     # the steady state
    return (s[0] - s[1]) / torch.sqrt(p["tr"])                      # contrast per root time

best = mr.design.tune(
    score,
    {"flip": math.radians(8.0), "tr": 20e-3},                       # where to start
    {"flip": (math.radians(1.0), math.pi / 2), "tr": (5e-3, 50e-3)},  # bounds
    limits={"power": lambda p: p["flip"] ** 2 / p["tr"] / cap},     # at most 1
)
best.values   # {"flip": ..., "tr": ...}
best.score, best.before, best.improved, best.feasible, best.limits
```

Three parts, each owned where it belongs:

| Part | Where it lives |
| --- | --- |
| The simulation: the steady state of a train that repeats forever, differentiable by its angles, phases, times and moments | the simulation, `mr.EPGSequence(train, repetitions="auto")` (`src/mrlang/_sequences.py`); for a sampled pulse `mr.spinors` and `mr.play_pulse` |
| The descent | the solver module, `mr.adam` with `mr.priors.Box` for the bounds |
| What `tune` adds (`src/mrlang/_tune.py`, 300 lines) | the unknowns as fractions of their ranges, so an angle in radians and a time in seconds take steps of one size; the limits as the leaky log barriers of `refine`, weighing less from step to step so that the iterates end against a limit that binds; and the rule of `refine` for the result: the best iterate that holds every limit, never worse than a start that holds them |

The score is the caller's function, so anything the simulation or the design
module computes can enter it: a signal, a contrast, the derivative of a signal
by T1, `rf_power` or `sar` of a designed pulse as a limit, the duration of a
`lobe` as a time.

Checked (`src/tests/test_design.py`; cloud CPU, 200 steps each):

| Problem | Found | Known | Time |
| --- | --- | --- | --- |
| Flip of a spoiled gradient echo, TR 10 ms, T1 1 s | 8.088 degrees | Ernst angle 8.089 | 1.8 s |
| Flip of a balanced SSFP, TR 5 ms, T1 1 s, T2 80 ms | 31.589 degrees | 31.591 (closed form) | 1.3 s |
| Flip and TR for the contrast of two tissues per root time | 0.21013 | 0.21015, the best of a grid of 400,000 by the formula | 1.5 s |
| The same with a limit on the pulse's power | 0.2061, power at 0.997 of the limit | 0.2067 on the grid | 1.3 s |
| 16 refocusing angles for the highest mean echo at 35 % of the power of 180 degree pulses | mean echo 0.4495 (142, 96, 81, 81, 87 ... 121, 122 degrees) | constant 106.5 degree train of the same power: 0.399; 180 degree train: 0.458 | 0.9 s |

What the numbers say:

- The steady state of the compiled extended phase graph agrees with the
  closed forms to 1e-4 or better, and its gradients are good enough for Adam
  to end within 0.002 degrees of a closed-form optimum.
- The train under a power limit takes the known variable-flip shape (a high
  first angle, a dip, a rise to the end) and keeps 98 % of the 180 degree
  train's mean echo at 35 % of its power.
- Where a limit binds along a flat ridge (the contrast case: many pairs of
  flip and TR are within 0.3 % of each other) the result is on the ridge and
  at the limit, not at the grid's exact best.
- A step costs 4 to 9 ms, almost all of it one simulation with its gradient.
  200 steps fit the generation of a sequence, not every edit at the console:
  pulserver's `evaluate` hook asks for a representative design at each edit
  and leaves "a solve, optimization or the complete scan" to `generate`
  (`pulserver/design/_plugin.py`).

What pypulseqpp and pulserver already have of this, and what is not copied:
pypulseqpp tunes refocusing trains against blochsim's train kernels
(`_busse_opt.py`: Busse angle controls by a forward extended phase graph and
SciPy's `minimize`, scored by the point spread function of an echo ordering;
`_pd_target.py`: a train from a target signal by inverse EPG;
`_fse_contrast.py`: the contrast-equivalent echo time).  Those are designs of
one kind of block with their own parametrisation.  `tune` is the general loop
under them, on mrlang's simulation and optimizer; the Busse parametrisation
and the point-spread score would be a `score` on top of it and are not ported.

Several starts: the descent finds the optimum nearest to where it starts,
and `starts=n` runs it again from `n - 1` points spread evenly over the
bounds (a Sobol sequence, the same on every call) and keeps the best;
`patience=` ends each descent once its score has stopped rising.  The phase
increment of RF spoiling is such a score.  A spoiled gradient echo (20
degrees, TR 10 ms, four tissues, 300 repetitions, 32 states, one order of
dephasing per TR, no diffusion), scored by how far its signal is from ideal
spoiling, has a dozen optima between 0 and 180 degrees:

| | Increment | Deviation from ideal spoiling | Steps | Time |
| --- | --- | --- | --- | --- |
| 117 degrees | 117.00 | 5.2 % | | |
| `tune` from 117 degrees | 117.93 | 1.4 % | 150 | 1.2 s |
| `tune`, 8 starts, `patience=30` | 134.52 | 0.37 % | 511 | 3.4 s |

These are numbers of this model, and a real choice of increment also weighs
diffusion, motion and the range of flip angles.

### Whole numbers

How many echoes follow a pulse, how many pulses come before the first one
that is read, which echo is the centre: numbers no descent can move.  They
are named in `whole=`:

```python
def score(p):
    n = int(p["echoes"])                       # an integer tensor
    tr = mr.Train().pulse(p["flip"])
    for _ in range(n):
        tr.wait(gap).sample()
    s = mr.EPGSequence(tr.wait(dead).spoil(), repetitions="auto")(T1, T2).abs()
    return (s[:, 0] - s[:, 1]).pow(2).sum().sqrt() / math.sqrt(dead + n * gap)

best = mr.design.tune(score, {"flip": 0.3, "echoes": 3},
                      {"flip": (0.0, 1.5), "echoes": (1, 40)},
                      whole=["echoes"], tries=12, patience=20)
best.values["echoes"], best.tried
```

The search over them is a general one and so lives with the solvers,
`mr.compass(cost, start, low, high, evaluations=)` (`src/mrlang/_compass.py`,
from the paper: Kolda, Lewis, Torczon, SIAM Review 45:385, 2003).  Where the
bounds hold no more settings than `tries`, every one is tried and the result
is the best of them.  Otherwise it is compass search: each whole number in
turn moves up and down by a step that starts at a quarter of its range and
halves when no move helps, to the point where moving any one of them by one
does not help.  `tune` gives it a cost that is one descent by `mr.adam` over
the other numbers, started from the best ones found so far, so a setting
next to a good one costs few steps with `patience=`.  A setting that holds
no limit counts as infinitely bad.

Checked on the sequence above (T1 contrast of two tissues per root time over
all echoes of a spoiled gradient echo; 10 ms without echoes, 5 ms per echo;
T1 0.8 and 1.3 s, T2 30 ms), against the closed form on a grid of flips:

| | Echoes | Flip | Score | Settings tried | Steps | Time |
| --- | --- | --- | --- | --- | --- | --- |
| Closed form, every count from 1 to 40 | 20 | 44.09 degrees | 0.349521 | | | |
| `tune`, `tries=12` | 20 | 44.09 | 0.349521 | 9 | 2000 | 12 s |
| `tune`, `tries=12`, `patience=20` | 20 | 44.11 | 0.349521 | 9 | 289 | 1.7 s |
| the same with TR held to 62 ms by a limit | 10 | 33.28 (closed form 33.32) | 0.344065 (closed form 0.344065) | 7 | 271 | 1.5 s |

The optimum is flat here, as it tends to be when a count trades signal for
time: 19 and 21 echoes are 3e-5 below 20.

What it does not do: the shapes of the other numbers do not change with a
whole one (a train of angles keeps its length; the score can use the first
n of them); and compass search ends where no single whole number helps,
which is not the best when only two moving together would (the test
`test_the_end_is_a_point_no_neighbour_improves` shows such a case).

### Ready-made scores

Matteo (2026-12-23), asked whether the call should stay as it is: "Add
ready-made scores".  The call to `tune` is unchanged and a score written by
hand works as before; for the common goals the caller now only describes the
sequence (`src/mrlang/_scores.py`):

```python
def gre(p):                                    # the sequence, by the tuned numbers
    return mr.Train().pulse(p["flip"]).wait(TE).sample().wait(p["tr"] - TE).spoil()

score = mr.design.contrast_score(gre, T1=(800.0, 1300.0), T2=(70.0, 100.0), per_time=True)
best = mr.design.tune(score, {"flip": math.radians(8.0), "tr": 20e-3}, bounds)
```

| Score | What it returns |
| --- | --- |
| `signal_score(sequence, T1, T2)` | the magnitude of the signal, over the samples of the train (`combine="mean"`, or `"rss"`, `"min"`), averaged over the tissues given |
| `contrast_score(sequence, T1, T2)` | how far apart the signals of two tissues are, sample by sample, combined by the root of the sum of squares (or `combine=`); between complex signals, or between magnitudes with `magnitude=True` |
| `per_time=True`, on both | divided by the square root of the time one playing of the train takes (`train_duration`, which keeps the gradient by waits that are tuned) |

They hold no simulation of their own: a `mr.Train` returned by `sequence` is
played forever with `mr.EPGSequence(train, repetitions="auto")`, and a
`mr.EPGSequence` is simulated as the caller made it (a single shot, more
states, a slice profile).  Tissue is in ms, as the simulation takes it; `B1`
and `M0` pass through.  Each returns a plain function of the tuned numbers,
so it can be wrapped, or used inside a hand-written score next to a limit.

Checked (`test_ready_made_scores_find_the_known_optima`,
`test_ready_made_scores_are_the_simulation_combined`): the Ernst angle to
0.05 degrees and its signal to 1e-4; flip and TR for the contrast of two
tissues per root time, 0.21013 against 0.21015 from the grid of the formula,
as the hand-written score above; every way of combining equal to the same
sum over the simulated samples; the gradient by a tuned dead time through the
duration; an inversion recovery where the complex contrast is more than
twice the one a magnitude image shows.

Not ready made: a score on the image (point spread, sharpness), and limits
(power, SAR, time).  Those stay functions of the caller.

Several blocks are tuned together by naming their numbers in one `start`:
the score builds the whole repetition.

Not here yet: numbers that are whole (an echo count) and a score on the
reconstructed image.

## Refocusing trains: prescribed echoes, Busse and PD trains, and a fit inside the sequence

A fast spin echo train with low refocusing angles is designed backward: the
echo amplitudes are written down and the angles that give them are solved
for, pulse by pulse.  That inversion is BlochSim's `blochsim.trains`, copied
whole as `mr.trains` (see `src/README.md`): it is simulation, and it keeps
BlochSim's units, degrees and ms, as `mr.FSE` does.  What pypulseqpp builds
on it is design, and is here in the units of `mr.design`, radians and
seconds.

| Here | Copied from (pypulseqpp 0.0.111) | Against it |
| --- | --- | --- |
| `busse_train(length, minimum_flip_angle=, centre_flip_angle=, maximum_flip_angle=, centre_echo=)` | `make_busse_schedule` (`_busse.py`) | equal, 2e-14 rad; also differentiable by the three angles |
| `pd_train(length, echo_spacing, ...)`, `pd_target`, `PD_CENTRE`, `PD_PERIPHERY` | `make_pd_target_schedule`, `_pd_target` (`_pd_target.py`) | equal, exactly |
| `mr.trains.effective_te`, `mr.trains.centre_echo_for_te` | `calc_fse_effective_te`, `select_busse_centre_echo` (`_fse_contrast.py`) are these two with seconds for ms | not repeated in `mr.design` |
| `psf_forms(echo_map, length)` | `psf_weights` (`_busse_opt.py`) | equal on a fully sampled plane (1e-14); see below for an undersampled one |
| `fit_busse(...)` | `fit_busse_schedule`, `_optimize_controls` (`_busse_opt.py`): the cost, the reach of the angles, the limits | another search, see below |

`mr.trains.prescribed_flips`, `effective_te` and `variable_refocusing_flips`
give a gradient to tensors that require one.  The kernels already carry
derivatives along directions (tangents); the way back for PyTorch is formed
from one direction per echo, which for a train of at most a few hundred
echoes is a small matrix.  `gradcheck` passes in double precision.

### Fitting the angles of a Busse train with the sequence simulated

    fitted = mr.design.fit_busse(
        106, echo_map=plane,                    # echo index of every ky, kz
        echo_spacing=4e-3, first_echo_time=4e-3, repetition_time=2.5,
        t1=(1.2, 1.4, 3.6), t2=(0.035, 0.03, 0.25),
        b1_scales=(0.8, 1.0, 1.2), contrast_pair=(2, 0))
    fitted.flip          # the train, rad
    fitted.controls      # its minimum, centre and maximum angle
    fitted.energy, fitted.radius, fitted.contrast

This is the one place where pypulseqpp already tunes a block inside a
repeated TR, which is what `tune` is for.  The cost is the train's RF energy
(the sum of squared angles) plus the mean width of the point-spread function
that the echo ordering gives the tissues' echo amplitudes, each over the
prescribed train's, so the prescription costs 2.  The train is played by
`mr.EPGSequence` with all its dephasing orders, eight repetitions for the
steady state, every tissue at every B1 scale, and differentiated backward.
Held: the contrast-equivalent echo time at the centre echo, the RF energy
within the prescription's, each B1 case's contrast (bright minus dark tissue
at the centre echo) within 4.5 %, the angles within 20 degrees of the
prescription and the maximum never above it.

pypulseqpp hands this to SciPy's SLSQP.  Here it runs on `tune` (`mr.adam`
with barriers), following the rule that design uses the shared optimizers,
with one change that a descent with barriers needs: pypulseqpp lets the echo
time move by a tenth of a millisecond, a band that is 0.08 degrees wide in
the minimum angle, and a barrier method cannot walk inside it.  So the echo
time is held exactly: the centre and the maximum angle are searched, and the
minimum angle is solved for at every step by Newton steps on the exact
derivative (2 to 4 calls of the train kernels).  Its slopes by the two
searched angles follow from the held echo time, so the gradient stays exact.

Measured (cloud CPU, 4 threads; planes ordered so that the centre of k-space
is acquired at the centre echo; cost of the prescription = 2):

| Train | Tissue cases | pypulseqpp (SLSQP) | `fit_busse` (60 steps) |
| --- | ---: | --- | --- |
| 16 pulses, 10 x 8 plane | 3 | 1.6885, angles 26.35, 50.00, 100.00 degrees, 1.4 s | 1.6906, angles 26.63, 50.00, 100.00, 1.7 s |
| 46 pulses, 40 x 32 plane | 9 | gives up: "iteration limit reached" | 1.8084, angles 25.97, 65.30, 100.00, 2.3 s |
| 106 pulses, 64 x 48 plane | 9 | 1.8193, angles 25.53, 66.58, 100.00, 40 s | 1.8206, angles 25.61, 66.58, 100.00, 3.8 s |

The two searches find the same trains.  pypulseqpp's cost is lower by 0.001
to 0.002 because it uses the tenth of a millisecond it allows the echo time
(89.59 ms against 89.69 ms held here).  The time differs because pypulseqpp
differentiates the simulation forward, once per angle, through a double
backward pass; here one backward pass serves the cost and all limits.  With
a step of 0.02 of each angle's range, `tune`'s default, 60 steps stop half
way (cost 1.89 on the 106-pulse train): `fit_busse` uses 0.05.

A plane that is not fully sampled needs the echo amplitude at the points in
between.  pypulseqpp interpolates linearly over a Delaunay triangulation of
the sampled points (SciPy's Qhull); mrlang has no triangulation, and
`psf_forms` gives a point the echo of its nearest sampled neighbour.  On a
40 x 32 plane with half or a quarter of the points kept at random, the
width of a falling signal is 2.33 voxels there and 2.41 here, against 2.38
for the full plane: two approximations of an idealised reconstruction, 1 to
3 % apart.  `forms=` takes the two matrices from any other model.

Not here: a train that does not exist at an iterate ends the fit with an
error, as in pypulseqpp (not met in the cases above); the centre echo is not
searched by `fit_busse` (`mr.trains.centre_echo_for_te` picks the centre for
an echo time by trying every one; `tune(..., whole=)` could, see above).

## Where the time goes, and what a compiler could do

One design of the 16-arm spiral of the benchmark (8.3 ms, 832 samples;
cloud CPU, one thread, x86-64-v3):

| Part | Time |
| --- | --- |
| spline through 20,000 path samples | 1.5 ms |
| one sweep (13,000 steps backwards and forwards) | 1.2 ms |
| nerve response of the waveform, three axis assignments | 0.02 ms |
| reading two bands, with the second reading | 1.9 ms the first time |

A design with a nerve model runs 3 to 8 sweeps, so the sweeps are nearly all
of it, and the nerve filter about 1 %.

The sweep is one recursion in time: the gradient at one step decides where on
the path the next step is.  No compiler can run its steps side by side, and a
waveform is 20 kB, so there are no passes over large arrays to fuse, which is
what the MLIR pipeline does for the operators.  It is therefore hand-written
C++, and measured against pypulseqpp it is about twice as fast with the same
result (`src/tests/bench_gradient_design.py`), from the two changes in the
table above.

Two things would make it faster still; both are open:

- **Fewer sweeps.**  Running the nerve filter inside the forward walk, so that
  the walk slows down as the response approaches the target, would need one
  sweep where the rule needs 3 to 8.  It is another algorithm with another
  result, so it is not part of the copy.
- **Several waveforms at once.**  Paths that are not rotations of one another
  (cones, a rosette per echo) could walk side by side, one per vector lane or
  per thread.  Today each call designs one path.
