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
samples when its inputs change.  Refining a waveform by its gradients (the
timing refinement of the audit, step 3) starts from its result.

`event_moments` is the interface agreed with the signal simulation
(`mr.EPGSequence`): per gradient event the zeroth and first moment in rad/m
and rad s/m, the integrals of k and of k k^T for diffusion, and the duration.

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
