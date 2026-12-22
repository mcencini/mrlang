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

Measured (`src/tests/bench_gradient_design.py`; 1000 steps of Adam, cloud
CPU, 4 threads; nerve model and bands are example values):

| Path | Slew limit | Held under | Rules | Refined | Gain | Time |
| --- | --- | --- | --- | --- | --- | --- |
| spiral, 16 arms | 100 T/m/s | nerves | 10.34 ms | 10.34 ms | 0 % | 2.6 s |
| | 150 | nerves | 10.02 | 9.70 | 3.2 % | 1.5 s |
| | 200 | nerves | 10.31 | 9.70 | 5.9 % | 1.6 s |
| | 100 | nerves, bands | 13.14 | 11.38 | 13.4 % | 3.0 s |
| | 150 | nerves, bands | 12.63 | 10.12 | 19.9 % | 2.8 s |
| | 200 | nerves, bands | 12.89 | 10.04 | 22.1 % | 2.7 s |
| spiral, 1 shot | 100 | nerves | 56.03 | 56.03 | 0 % | 3.2 s |
| | 150 | nerves | 52.27 | 51.45 | 1.6 % | 3.2 s |
| | 200 | nerves | 52.12 | 50.80 | 2.5 % | 3.3 s |
| | 200 | nerves, bands | 57.89 | 52.31 | 9.6 % | 6.3 s |
| rosette | 100 | nerves | 12.67 | 12.67 | 0 % | 2.0 s |
| | 150 | nerves | 12.71 | 11.93 | 6.1 % | 1.9 s |
| | 200 | nerves | 12.91 | 11.81 | 8.5 % | 1.7 s |
| | 100 | nerves, bands | 31.27 | 16.01 | 48.8 % | 4.8 s |
| | 150 | nerves, bands | 31.34 | 14.76 | 52.9 % | 4.1 s |
| | 200 | nerves, bands | 31.38 | 13.95 | 55.5 % | 4.6 s |

What the numbers say:

- Under a nerve model alone the rule is close: nothing to gain where the slew
  limit already keeps the response under its target (100 T/m/s), 2 to 9 %
  above.  A waveform that rides the nerve limit for most of its length (the
  single-shot spiral) gains least.  The refined spiral no longer gets slower
  when the slew limit is raised from 150 to 200 T/m/s, as the rule's does.
- Bands are where the rule loses most, and the refinement recovers 10 to
  55 %.  The rosette with bands is within 10 to 25 % of the rosette without.
- The band check of the refinement is stricter than `read_bands`: no window
  may read above the threshold at all (no second reading that forgives
  leakage, no tolerance on the gradient).
- It costs seconds where the rule costs milliseconds: 1.5 to 3 ms per step,
  most of it PyTorch's bookkeeping on arrays of a few thousand numbers.  The
  loop is in Python on purpose for now: the terms are the public measures, so
  a new term (a moment, an acoustic weight, a signal from the simulation) is
  one line.  Moving the loop to C++ is open and would be measured first.
- 1000 steps is not the end for the band cases: 3000 steps take the rosette
  at 150 T/m/s from 14.76 to 13.75 ms.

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
)
readout.gradient                  # the waveform, played slower by readout.stretch
readout.start, readout.dwell, readout.samples   # the ADC
readout.k                         # where each ADC sample is taken, cycles per metre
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
