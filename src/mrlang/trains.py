"""Refocusing trains whose echoes follow a prescription.

Part of the simulation: an ideal CPMG train of instantaneous pulses, forward
(the echoes of flip angles) and inverted (the flip angles of echoes), in
double precision on the host.  Angles are in degrees and times in ms, as for
:class:`mrlang.FSE`, which plays the trains with everything else a
simulation has.  The designs in :mod:`mrlang.design` call this.
"""

from ._trains import (
    centre_echo_for_te,
    effective_te,
    prescribed_flips,
    variable_refocusing_flips,
)

__all__ = [
    "centre_echo_for_te",
    "variable_refocusing_flips",
    "effective_te",
    "prescribed_flips",
]
