# SigPy

<https://github.com/mikgroup/sigpy>, BSD 3-Clause, Copyright 2016 Frank Ong
and The Regents of the University of California; the text is in `LICENSE`.

No file of it is shipped.  The Shinnar-Le Roux design in
`src/mrlang/_slr.py` and `runtime/design/slr.h` was copied from pypulseqpp
(`src/pypulseqpp/_slr.py`, `src/cpp/bindings/slr.cpp`, commit 24d8c96), which
derives from SigPy, and through SigPy from John Pauly's `rf_tools`:

| Here | In SigPy |
| --- | --- |
| `_dinf`, `_calc_ripples`, `_least_squares`, `_windowed_sinc` | `sigpy.mri.rf.slr` (`dinf`, `calc_ripples`, `dzls`, `dzmsinc`) |
| `_beta_to_alpha`, `_alpha_beta_to_rf`, `_beta_to_rf` | `sigpy.mri.rf.slr` (`b2a`, `ab2rf`, `b2rf`) |
| `_root_flip` and the search in `runtime/design/slr.h` | `sigpy.mri.rf.slr.root_flip` |
| `_leja` | `sigpy.util.leja` |
| `design_gslider`, `design_hadamard`, `design_recursive_slr` | `sigpy.mri.rf.slr` (`dz_gslider_b`, `dz_hadamard_b`, `dz_recursive_rf`) |
| the BIR-4 and GOIA-WURST shapes of `mr.design.adiabatic` | `sigpy.mri.rf.adiabatic` (`bir4`, `goia_wurst`) |
| the Wong and Malik tables of `mr.design.band_phases` | `sigpy.mri.rf.multiband.mb_phs_tab` |
| `mr.design.rf_shim`, and the free phase of `mr.design.small_tip` (through pypulseqpp's `ptx.cpp`) | `sigpy.mri.rf.shim` (`calc_shims`, `init_optimal_spectral`), `sigpy.mri.rf.ptx.stspa` |
