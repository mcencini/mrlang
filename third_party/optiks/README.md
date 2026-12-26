# OPTIKS

M. A. McCready, X. Cao, K. Setsompop, J. M. Pauly and A. B. Kerr, "OPTIKS:
Optimized Gradient Properties Through Timing in K-Space", IEEE Transactions
on Medical Imaging, 2025, doi:10.1109/TMI.2025.3639398.
<https://github.com/mamccready/optiks>, MIT; the text is in `LICENSE`.

No file of it is shipped.  `mr.design.refine` in `src/mrlang/design.py`
follows it, at commit a1790d8:

| Here | From |
| --- | --- |
| the speed along the path as the unknown, bounded by a sigmoid; time as its integral; the waveform by interpolation to the raster | `src/optiks/optiks.py` |
| the leaky log barrier and the duration, slew and nerve terms | `src/optiks/loss_functions.py` |
| `_interp` | `tensorInterp` in `src/optiks/utils.py` |
