# SciPy

<https://github.com/scipy/scipy>, BSD 3-Clause, Copyright 2001-2002 Enthought,
Inc. and 2003 SciPy Developers; the text is in `LICENSE`.

mrlang does not depend on SciPy.  One routine of it is copied as it is, and
three are written out in NumPy in `src/mrlang/_slr.py`:

| Here | In SciPy |
| --- | --- |
| `_firls_odd` | `scipy.signal.firls` (`scipy/signal/_fir_filter_design.py`), for an odd number of taps and band edges as fractions of the Nyquist frequency |
| `_analytic` | `scipy.signal.hilbert` |
| `_hadamard` | `scipy.linalg.hadamard` |
| `runtime/design/remez.h`, called by `_remez` | `scipy.signal.remez`: the routines `lagrange_interp`, `freq_eval`, `remez`, `eff`, `wate` and `pre_remez` of `scipy/signal/_sigtoolsmodule.cc` (SciPy 1.18.1), which SciPy took from `remez.c` by Egil Kvaleberg, a conversion to C of the FORTRAN program of McClellan, Parks and Rabiner. Changed: the work pointers of `remez` are no longer `static` |
