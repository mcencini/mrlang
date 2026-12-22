# SciPy

<https://github.com/scipy/scipy>, BSD 3-Clause, Copyright 2001-2002 Enthought,
Inc. and 2003 SciPy Developers; the text is in `LICENSE`.

mrlang does not depend on SciPy.  One routine of it is written out in NumPy
in `src/mrlang/_slr.py`:

| Here | In SciPy |
| --- | --- |
| `_firls_odd` | `scipy.signal.firls` (`scipy/signal/_fir_filter_design.py`), for an odd number of taps and band edges as fractions of the Nyquist frequency |
