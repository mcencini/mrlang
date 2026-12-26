# pypulseqpp

<https://github.com/pulserver/pypulseqpp>, MIT, Copyright 2026 Matteo Cencini;
the text is in `LICENSE`. Adapted from it, at commit 24d8c96:

| Here | From |
| --- | --- |
| `runtime/design/pns.h` | `src/cpp/pulseq/pns.cpp` (`Safe`, `Chronaxie`, `respond_waveform`) |
| `runtime/design/spectrum.h` | `src/cpp/pulseq/resonance.cpp`, `resonance.hpp` (what a window reads, not how a sequence is summed) |
| `runtime/design/sweep.h` | `src/cpp/bindings/shaped_mag.cpp`, `shaped_mag.h` |
| `runtime/design/slr.h` | `src/cpp/bindings/slr.cpp` (the root-flip search) |
| `src/mrlang/_slr.py`, `mr.design.slr` | `src/pypulseqpp/_slr.py`, `make_slr_pulse` in `_rf_pulses.py` |
| `mr.design.rf_power`, `mr.design.sar` | `src/pypulseqpp/_calc_rf_power.py`, `safety/_sar.py`, `src/cpp/pulseq/rf_safety.cpp` |
| `mr.design.gslider`, `hadamard`, `recursive_slr` | `src/pypulseqpp/_slr.py`, `_slice_encoding.py`, `make_recursive_slr_pulses` in `_rf_pulses.py` |
| `mr.design.multiband`, `band_phases` | `make_sms_pulse` in `src/pypulseqpp/_rf_pulses.py`, `_band_phases.py` |
| `mr.design.adiabatic`, `half_passages` | `src/pypulseqpp/_adiabatic.py`, `make_half_passages` in `_rf_pulses.py` |
| `mr.design.b1_selective`, `b1_gslider`, `b1_hadamard`, `bloch_siegert` | `src/pypulseqpp/_b1_pulses.py` (`_b1_selective`, `_b1_gslider_pulse`, `_b1_hadamard_pulse`), `design_b1_selective` in `_slr.py` |
| `mr.design.spectral_spatial` | `make_spsp_pulse`, `_sample_trapezoid`, `_alternating_extended_trapezoid` in `src/pypulseqpp/_rf_pulses.py` |
| `mr.design.selective_2d` | `make_2d_selective_pulse`, `_selective_target`, `_small_tip_weights` in `src/pypulseqpp/_rf_pulses.py`, without the spiral; three faults of version 0.0.111 are not copied: the sign of the transform, the scale (fitted through the simulator instead of the pulse's area) and k-space counted from the middle of each sample (see `docs/design/gradient-design.md`) |
| `mr.design.small_tip`, and `selective_2d` with maps | `_selective_waveforms` in `src/pypulseqpp/_ptx.py` and `design` in `src/cpp/bindings/ptx.cpp`: the settings and the magnitude-least-squares rounds; the model is `mr.spinors` and the solver `mr.cg` instead of its `Model` and `conjugate_gradient` |
| `mr.design.rf_shim` (`src/mrlang/_ptx.py`) | `calc_rf_shim` in `src/pypulseqpp/_ptx.py`; `rf_shim`, `magnitude_fit`, `Columns::fit`, `solve_hermitian` in `src/cpp/bindings/ptx.cpp` |
| `mr.design.spokes` (`src/mrlang/_ptx.py`) | `make_spokes_pulse` in `src/pypulseqpp/_ptx.py`; `spokes`, `spoke_columns`, `magnitude_fit` in `src/cpp/bindings/ptx.cpp` |
| `mr.design.verse` | `_verse_to_trapezoid` in `src/pypulseqpp/_rf_pulses.py` |
| `mr.design.align_adc` | `src/pypulseqpp/sequences/_readout/_trajectories.py` |
| `mr.design.busse_train` (`src/mrlang/_train_design.py`) | `make_busse_schedule` in `src/pypulseqpp/_busse.py`; the train itself is `mrlang.trains`, BlochSim's |
| `mr.design.pd_train`, `pd_target`, `PD_CENTRE`, `PD_PERIPHERY` | `make_pd_target_schedule`, `_pd_target`, `_check_pd_target` and the fitted constants in `src/pypulseqpp/_pd_target.py` |
| `mr.design.psf_forms` | `psf_weights` in `src/pypulseqpp/_busse_opt.py`, with the nearest sampled point in place of the Delaunay interpolation |
| `mr.design.fit_busse` | `fit_busse_schedule`, `_optimize_controls`, `_ForwardSignal`, `_psf_radius` in `src/pypulseqpp/_busse_opt.py`: the cost, the reach of the angles and the limits; the search is `mr.design.tune` instead of SciPy's SLSQP, and the echo time is held exactly |

The SAFE model there follows `safe_pns_prediction` by Szczepankiewicz and
Witzel, BSD 3-Clause: `safe_pns_prediction-BSD-3-Clause.txt`.
