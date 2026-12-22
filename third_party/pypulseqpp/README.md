# pypulseqpp

<https://github.com/pulserver/pypulseqpp>, MIT, Copyright 2026 Matteo Cencini;
the text is in `LICENSE`. Adapted from it, at commit 24d8c96:

| Here | From |
| --- | --- |
| `runtime/design/pns.h` | `src/cpp/pulseq/pns.cpp` (`Safe`, `Chronaxie`, `respond_waveform`) |
| `runtime/design/spectrum.h` | `src/cpp/pulseq/resonance.cpp`, `resonance.hpp` (what a window reads, not how a sequence is summed) |
| `runtime/design/sweep.h` | `src/cpp/bindings/shaped_mag.cpp`, `shaped_mag.h` |

The SAFE model there follows `safe_pns_prediction` by Szczepankiewicz and
Witzel, BSD 3-Clause: `safe_pns_prediction-BSD-3-Clause.txt`.
